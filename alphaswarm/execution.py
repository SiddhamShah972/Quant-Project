"""Execution feedback: fills in, reconciliation, transaction-cost analysis, a cost model that learns.

Orders go out as files (``outbox/``). This module closes the loop from the other
side, so the system knows what actually happened in the market:

* **Fills.** Your OMS (or broker bridge) drops one CSV per batch of executions
  into ``<state>/fills/``: ``ticker, shares, price`` (``shares`` signed: + buy,
  - sell; or ``side`` + ``quantity``), optionally ``commission``, ``as_of`` (the
  ``as_of`` of the order manifest being filled) and ``seq``. Files are validated
  like inbox bars: bad rows are dropped and counted, unreadable files quarantined
  in ``fills/rejected/``. Every fill is appended to ``fills.csv`` and each file's
  hash goes into the audit log.
* **Reconciliation.** Actual positions (summed fills) are compared with the target
  shares of the latest orders once the OMS has reported on them. A gap larger
  than ``execution.recon_tolerance`` of capital for ``recon_patience`` checks in a
  row raises ``reconciliation_break``; orders left unanswered that long raise
  ``fills_overdue``. Both alert.
* **Transaction-cost analysis.** Each fill's slippage against the decision price
  (the close the orders were computed on), signed so that a positive number is a
  cost, plus commission: the real one-way cost of trading, next to what the
  backtests assume.
* **A cost model that learns.** With ``execution.learn_costs`` the measured cost,
  blended with the configured one (``prior_fills`` of pseudo-evidence) and kept
  within ``max_cost_multiple`` of it, replaces ``backtest.cost_bps`` for research
  and the paper book. If trading is dearer than assumed, research turns toward
  factors that survive the real cost.
* **Simulated broker.** ``execution.simulate_fills_bps`` fills every order batch at
  the given slippage (with noise), to demonstrate and test the loop without a
  broker.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from . import fsutil
from .config import ExecutionConfig
from .data.loaders import safe_ticker
from .memory import atomic_write_json

log = logging.getLogger("alphaswarm.execution")

__all__ = ["execution_section", "ExecutionTracker", "SimulatedBroker", "read_fills", "read_targets", "history_ref_price", "FILL_FIELDS"]

FILL_FIELDS = ["file", "ticker", "shares", "price", "notional", "commission", "as_of", "seq", "ref_price",
               "slippage_bps"]


def history_ref_price(dates: np.ndarray, close: np.ndarray, index: dict) -> Callable[[str | None, str], float | None]:
    """Decision price lookup: the close of ``ticker`` on the bar ``as_of`` (None if unknown)."""
    rows: dict = {}  # as_of -> bar index (or None): one date parse per batch, not per fill

    def row(as_of):
        if as_of not in rows:
            try:
                ts = np.datetime64(str(as_of).replace(" ", "T")).astype(dates.dtype)
            except ValueError:
                rows[as_of] = None
                return None
            i = int(np.searchsorted(dates, ts, side="right")) - 1
            rows[as_of] = i if i >= 0 and dates[i] == ts else None
        return rows[as_of]

    def ref(as_of, ticker):
        j = index.get(ticker)
        if j is None or not as_of:
            return None
        i = row(as_of)
        if i is None:
            return None
        px = float(close[i, j])
        return px if np.isfinite(px) and px > 0 else None

    return ref


class FillFileError(ValueError):
    pass


_SIDES = {"buy": 1.0, "b": 1.0, "sell": -1.0, "s": -1.0, "short": -1.0, "cover": 1.0}


def _num(text) -> float:
    """A number from a CSV cell; NaN if empty or not a number (like ``pd.to_numeric(errors="coerce")``)."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def read_fills(path: Path) -> tuple[list[dict], int]:
    """Parse one fill file. Returns (fills, rows dropped). Raises FillFileError if the file is unusable.

    The csv module, not pandas: a fill file arrives every bar and pandas costs ~10 ms per file.
    """
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise FillFileError(f"not a readable CSV: {type(exc).__name__}") from None
    if not rows:
        raise FillFileError("not a readable CSV: empty file")
    cols = {str(c).strip().lower(): k for k, c in enumerate(rows[0])}
    if "ticker" not in cols or "price" not in cols:
        raise FillFileError("needs ticker and price columns")
    if "shares" not in cols and not {"side", "quantity"} <= set(cols):
        raise FillFileError("needs a signed shares column, or side and quantity")
    width = len(rows[0])

    def cell(r, name):
        k = cols.get(name)
        return r[k].strip() if k is not None and k < len(r) else ""

    out, dropped = [], 0
    for r in rows[1:]:
        if not r or all(not c.strip() for c in r):
            continue  # blank line (pandas skips these too)
        if len(r) > width:
            raise FillFileError("not a readable CSV: a row has more fields than the header")
        ticker = cell(r, "ticker")
        if "shares" in cols:
            shares = _num(cell(r, "shares"))
        else:
            shares = _SIDES.get(cell(r, "side").lower(), float("nan")) * abs(_num(cell(r, "quantity")))
        price = _num(cell(r, "price"))
        comm = _num(cell(r, "commission")) if "commission" in cols else 0.0
        if comm != comm:  # NaN: no commission reported
            comm = 0.0
        if not (safe_ticker(ticker) and np.isfinite(shares) and shares != 0 and np.isfinite(price) and price > 0
                and np.isfinite(comm) and comm >= 0):
            dropped += 1
            continue
        seq = _num(cell(r, "seq"))
        out.append({"ticker": ticker, "shares": shares, "price": price, "commission": comm,
                    "as_of": cell(r, "as_of") or None, "seq": int(seq) if np.isfinite(seq) else None})
    return out, dropped


_TARGETS_CACHE: dict = {}


def read_targets(outbox: Path) -> tuple[dict | None, dict[str, float], dict[str, float]]:
    """(manifest, target shares, decision prices) of the latest orders.

    Cached on the two files' identity, size and modification time: the broker, the fill
    ingester and the reconciler all read the same orders in one bar.
    """
    try:
        sig = tuple((st.st_ino, st.st_mtime_ns, st.st_size) for st in  # a replace makes a new file (new ino)
                    ((outbox / "latest_orders.json").stat(), (outbox / "latest_targets.csv").stat()))
    except OSError:
        sig = None
    key = str(outbox)
    hit = _TARGETS_CACHE.get(key)
    if sig is not None and hit is not None and hit[0] == sig:
        m, sh, px = hit[1]
        return dict(m), dict(sh), dict(px)
    res = _read_targets(outbox)
    if sig is not None and res[0] is not None:
        _TARGETS_CACHE.clear()  # one outbox per process in practice: keep only the latest
        _TARGETS_CACHE[key] = (sig, res)
        return dict(res[0]), dict(res[1]), dict(res[2])
    return res


def _read_targets(outbox: Path) -> tuple[dict | None, dict[str, float], dict[str, float]]:
    try:
        manifest = json.loads((outbox / "latest_orders.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, {}, {}
    shares, prices = {}, {}
    try:
        with open(outbox / "latest_targets.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    shares[r["ticker"]] = float(r.get("target_shares") or 0.0)
                    px = float(r.get("last_close") or "nan")
                except ValueError:
                    continue
                if np.isfinite(px) and px > 0:
                    prices[r["ticker"]] = px
    except OSError:
        return manifest, {}, {}
    return manifest, shares, prices


class ExecutionTracker:
    """Ingests fills, keeps actual positions, measures costs and reconciles against the latest orders."""

    def __init__(self, state_dir, cfg: ExecutionConfig, capital: float, configured_cost_bps: float,
                 audit=None, on_event: Callable[..., None] | None = None):
        self.sd = Path(state_dir)
        self.cfg = cfg
        self.capital = float(capital)
        self.configured = float(configured_cost_bps)
        self.audit = audit
        self.on_event = on_event
        self.dir = Path(cfg.fills_dir) if cfg.fills_dir else self.sd / "fills"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.sd / "execution_state.json"
        self._sync = fsutil.SyncThrottle(2.0)
        self.st = {"positions": {}, "fills": 0, "files": 0, "rejected_rows": 0, "notional": 0.0,
                   "slippage_x_notional": 0.0, "commission": 0.0, "last_as_of": None,
                   "recon": {"status": "no_fills", "streak": 0, "waiting": 0, "gross_diff": None, "names_off": 0},
                   "learned_cost_bps": None}
        if self.path.exists():
            try:
                self.st.update(json.loads(self.path.read_text(encoding="utf-8")))
            except ValueError:
                log.error("execution_state.json is unreadable: starting execution statistics afresh")

    # ---- events ---------------------------------------------------------------
    def _event(self, kind: str, **kw) -> None:
        if self.on_event is not None:
            self.on_event(kind, **kw)

    # ---- fills ---------------------------------------------------------------------
    def pending(self) -> list[Path]:
        try:
            return sorted(p for p in self.dir.iterdir()
                          if p.suffix.lower() == ".csv" and p.is_file() and not p.is_symlink())
        except OSError:
            return []

    def _move(self, f: Path, sub: str) -> None:
        (self.dir / sub).mkdir(exist_ok=True)
        fsutil.move(f, self.dir / sub / f.name)

    def ingest(self, ref_price: Callable[[str | None, str], float | None] | None = None,
               default_as_of: str | None = None) -> list[dict]:
        """Process new fill files. ``ref_price(as_of, ticker)``: decision price for slippage (None if unknown)."""
        from .security import file_sha256

        new: list[dict] = []
        for f in self.pending():
            if f.stat().st_size > 64 * 2**20:
                self._move(f, "rejected")
                self._event("fills_rejected", file=f.name, error="over 64 MB")
                continue
            try:
                fills, dropped = read_fills(f)
            except FillFileError as exc:
                self._move(f, "rejected")
                self._event("fills_rejected", file=f.name, error=str(exc))
                continue
            digest = file_sha256(f)
            rows = []
            for x in fills:
                as_of = x["as_of"] or default_as_of
                ref = ref_price(as_of, x["ticker"]) if ref_price else None
                notional = abs(x["shares"]) * x["price"]
                slip = (np.sign(x["shares"]) * (x["price"] - ref) / ref * 1e4) if ref else float("nan")
                rows.append({"file": f.name, "ticker": x["ticker"], "shares": x["shares"], "price": x["price"],
                             "notional": notional, "commission": x["commission"], "as_of": as_of, "seq": x["seq"],
                             "ref_price": ref, "slippage_bps": slip})
                pos = self.st["positions"]
                pos[x["ticker"]] = pos.get(x["ticker"], 0.0) + x["shares"]
                if abs(pos[x["ticker"]]) < 1e-9:
                    del pos[x["ticker"]]
                self.st["fills"] += 1
                self.st["notional"] += notional
                self.st["commission"] += x["commission"]
                if np.isfinite(slip):
                    self.st["slippage_x_notional"] += slip * notional
                    self.st["slip_notional"] = self.st.get("slip_notional", 0.0) + notional
                if as_of and (self.st["last_as_of"] is None or as_of > self.st["last_as_of"]):
                    self.st["last_as_of"] = as_of
            self._append(rows)
            self.st["files"] += 1
            self.st["rejected_rows"] += dropped
            if dropped:
                self._event("fills_rows_dropped", file=f.name, rows=dropped)
            if self.audit is not None:
                self.audit.append("fills", {"file": f.name, "sha256": digest, "fills": len(rows),
                                            "notional": round(sum(r["notional"] for r in rows), 2)})
            self._move(f, "processed")
            new += rows
        if new:
            self._update_cost_model()
            self.save()
        return new

    def _append(self, rows: list[dict]) -> None:
        if not rows:
            return
        path = self.sd / "fills.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FILL_FIELDS)
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r[k] is None else (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]))
                            for k in FILL_FIELDS})

    # ---- costs ---------------------------------------------------------------------
    def costs(self) -> dict:
        n = self.st.get("slip_notional", 0.0)
        tot = self.st["notional"]
        slip = self.st["slippage_x_notional"] / n if n > 0 else float("nan")
        comm = self.st["commission"] / tot * 1e4 if tot > 0 else float("nan")
        eff = (slip if np.isfinite(slip) else 0.0) + (comm if np.isfinite(comm) else 0.0) if tot > 0 else float("nan")
        return {"fills": self.st["fills"], "notional": tot, "slippage_bps": slip, "commission_bps": comm,
                "effective_bps": eff, "assumed_bps": self.configured, "learned_cost_bps": self.st["learned_cost_bps"]}

    def _update_cost_model(self) -> None:
        c = self.costs()
        if c["fills"] < self.cfg.min_fills or not np.isfinite(c["effective_bps"]):
            return
        w = c["fills"] / (c["fills"] + self.cfg.prior_fills)
        est = w * max(c["effective_bps"], 0.0) + (1 - w) * self.configured
        if self.configured > 0:
            est = float(np.clip(est, self.configured / self.cfg.max_cost_multiple,
                                self.configured * self.cfg.max_cost_multiple))
        old = self.st["learned_cost_bps"]
        self.st["learned_cost_bps"] = round(est, 4)
        if old is None or abs(est - old) > 0.1 * max(old, 1e-9):
            self._event("cost_model_updated", measured_bps=round(float(c["effective_bps"]), 3),
                        learned_bps=round(float(est), 3), assumed_bps=float(self.configured), fills=int(c["fills"]))

    def cost_bps(self) -> float:
        """Cost per unit traded to use: the learned one when enabled and available, else the configured one."""
        if self.cfg.learn_costs and self.st["learned_cost_bps"] is not None:
            return float(self.st["learned_cost_bps"])
        return self.configured

    # ---- reconciliation --------------------------------------------------------------
    def reconcile(self, outbox: Path) -> dict:
        """Compare actual positions with the latest orders, once the OMS has reported on them."""
        r = self.st["recon"]
        if self.st["fills"] == 0:  # no OMS feedback connected: nothing to reconcile
            r["status"] = "no_fills"
            return r
        manifest, targets, prices = read_targets(outbox)
        if manifest is None:
            return r
        latest = str(manifest.get("as_of"))
        if self.st["last_as_of"] is None or self.st["last_as_of"] < latest:
            r["waiting"] += 1
            r["status"] = "waiting"
            if r["waiting"] == self.cfg.recon_patience:
                self._event("fills_overdue", orders_as_of=latest, last_fill_as_of=self.st["last_as_of"],
                            checks=r["waiting"])
            return r
        r["waiting"] = 0
        pos = self.st["positions"]
        names = set(pos) | {k for k, v in targets.items() if v}
        diff, off = 0.0, 0
        worst = (None, 0.0)
        for t in names:
            d = pos.get(t, 0.0) - targets.get(t, 0.0)
            if abs(d) < 0.5:  # share rounding
                continue
            px = prices.get(t)
            value = abs(d) * px if px else 0.0
            diff += value
            off += 1
            if value > worst[1]:
                worst = (t, value)
        gross = diff / self.capital if self.capital > 0 else float("nan")
        r.update(gross_diff=round(gross, 6), names_off=off, worst=worst[0], checked_as_of=latest)
        if gross > self.cfg.recon_tolerance:
            r["streak"] += 1
            if r["streak"] == self.cfg.recon_patience:
                r["status"] = "break"
                self._event("reconciliation_break", gross_diff=round(gross, 4), names_off=off, worst=worst[0],
                            orders_as_of=latest)
        else:
            if r["status"] == "break":
                self._event("reconciliation_ok", gross_diff=round(gross, 4))
            r["streak"] = 0
            r["status"] = "ok"
        self.save()
        return r

    def summary(self) -> dict:
        return {**self.costs(), "recon": dict(self.st["recon"]), "positions": len(self.st["positions"]),
                "files": self.st["files"], "rejected_rows": self.st["rejected_rows"],
                "learning": bool(self.cfg.learn_costs)}

    def save(self, durable: bool | None = None) -> None:
        """Save the statistics; flushed to disk at most every couple of seconds unless ``durable``."""
        atomic_write_json(self.path, self.st, compact=True,
                          durable=self._sync.due() if durable is None else durable)


def execution_section(ex: "ExecutionTracker | None", simulated: bool = False) -> list[str]:
    """Markdown lines for the engines' reports."""
    if ex is None or (ex.st["fills"] == 0 and not ex.st["files"]):
        return []
    s = ex.summary()

    def bps(x):
        return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f} bps"

    r = s["recon"]
    recon = {"ok": "positions match the latest orders", "break": "**BREAK**: positions differ from the orders",
             "waiting": "waiting for fills of the latest orders", "no_fills": "no fills yet"}.get(r["status"], r["status"])
    gd = r.get("gross_diff")
    out = ["", "## Execution (fills from the OMS)" + (" - simulated broker" if simulated else ""), "",
           "| Fills | Notional | Slippage vs decision price | Commission | Effective cost | Assumed | Learned |",
           "|---|---|---|---|---|---|---|",
           f"| {s['fills']} | {s['notional']:,.0f} | {bps(s['slippage_bps'])} | {bps(s['commission_bps'])} | "
           f"{bps(s['effective_bps'])} | {bps(s['assumed_bps'])} | {bps(s['learned_cost_bps'])}"
           f"{' (in use)' if s['learning'] and s['learned_cost_bps'] is not None else ''} |", "",
           f"Reconciliation: {recon}" + (f" (gap {gd:.2%} of capital, {r.get('names_off', 0)} names)"
                                         if gd is not None else "") + "."]
    if s["rejected_rows"]:
        out.append(f"{s['rejected_rows']} fill row(s) were dropped as invalid.")
    return out


class SimulatedBroker:
    """Fills every new order batch completely at the decision price plus slippage (demo and tests).

    It keeps its own positions, trades the difference to the target shares, and
    writes one fill file per batch into the fills directory, as an OMS would.
    """

    def __init__(self, state_dir, fills_dir: Path, slippage_bps: float, commission_bps: float = 0.0,
                 seed: int = 0):
        self.sd = Path(state_dir)
        self.dir = Path(fills_dir)
        self.slip = float(slippage_bps)
        self.comm = float(commission_bps)
        self.rng = np.random.default_rng(seed)
        self.path = self.sd / "simulated_broker.json"
        self.st = {"positions": {}, "last_seq": 0}
        if self.path.exists():
            self.st.update(json.loads(self.path.read_text(encoding="utf-8")))

    def on_orders(self) -> int:
        manifest, targets, prices = read_targets(self.sd / "outbox")
        if not manifest or int(manifest.get("seq", 0)) <= self.st["last_seq"]:
            return 0
        pos = self.st["positions"]
        rows = []
        for t in sorted(set(pos) | set(targets)):
            trade = round(targets.get(t, 0.0) - pos.get(t, 0.0))
            px = prices.get(t)
            if trade == 0 or not px:
                continue
            noise = self.rng.normal(0.0, max(self.slip, 1.0) * 0.5)
            fill_px = px * (1 + np.sign(trade) * (self.slip + noise) / 1e4)
            rows.append({"ticker": t, "shares": trade, "price": round(fill_px, 6),
                         "commission": round(abs(trade) * fill_px * self.comm / 1e4, 6),
                         "as_of": manifest.get("as_of"), "seq": manifest.get("seq")})
            pos[t] = pos.get(t, 0.0) + trade
            if pos[t] == 0:
                del pos[t]
        self.st["last_seq"] = int(manifest.get("seq", 0))
        if rows:
            self.dir.mkdir(parents=True, exist_ok=True)
            name = f"fills_{int(manifest.get('seq', 0)):09d}.csv"
            tmp = self.dir / f".{name}.tmp"
            with open(tmp, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["ticker", "shares", "price", "commission", "as_of", "seq"])
                w.writeheader()
                w.writerows(rows)
            fsutil.replace(tmp, self.dir / name)
        atomic_write_json(self.path, self.st, compact=True, durable=False)  # a demo broker: no flush needed
        return len(rows)

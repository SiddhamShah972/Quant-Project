"""Real-time engine: score and trade every bar in milliseconds, research in the background.

Per bar (the *decision path*, timed and reported as latency):

    bar -> validate -> append to history -> book P&L of the position it closes
        -> score the deployed portfolio on a trailing window -> orders (outbox)

Every few bars (housekeeping, timed separately): factor-health monitoring,
risk control, research scheduling. Research runs in a separate process on a
snapshot of the data; when it finishes, its findings are merged into the
knowledge base and the champion/challenger rule decides whether the new
portfolio is hot-swapped in at the next bar. Trading never waits for research.

Scoring cost is O(lookback x assets) per bar, independent of how much history
has accumulated, because every factor only depends on a bounded trailing
window (see :func:`alphaswarm.expr.nodes.lookback`). The streaming result is
identical to recomputing the whole history (tested).
"""

from __future__ import annotations

import csv
import logging
import math
import os
import shutil
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import fsutil
from .alerts import Alerter
from .agents.operations import _AUDITED_ORDER_KEYS, TRACK_FIELDS, decide_deployment, format_track_row, live_stats, prune_or_keep, read_track_record
from .analytics.backtest import BacktestConfig, borrow_cost, drift_step, is_rebalance_bar, long_only_weights
from .analytics.metrics import set_periods_per_year
from .analytics.portfolio import PortfolioSpec
from .analytics.risk import estimate_model, overlay_row, risk_enabled
from .autopilot import _Lock, _f, _spark
from .config import RunConfig
from .data.panel import MarketPanel, UniverseConfig, universe_mask
from .execution import ExecutionTracker, SimulatedBroker, execution_section, history_ref_price, read_targets
from .expr.nodes import canonical, lookback, parse, rows_needed, strip_neg
from .expr.ops import OPS, EvalContext, cs_rank, cs_zscore, grp_demean
from .live import build_stack, health_table, spec_weights
from .memory import FactorRecord, KnowledgeBase, atomic_write_json
from .pretrade import apply_limits, kill_status, limits_enabled, trailing_adv
from .security import load_key, open_audit, seal_manifest, secure_state_dir, spec_digest

log = logging.getLogger("alphaswarm.realtime")

__all__ = ["GrowingPanel", "StreamingScorer", "RealtimeEngine", "research_job", "merge_research"]


# =============================================================================
# history that grows bar by bar
# =============================================================================


class GrowingPanel:
    """Append-only market history with amortised O(1) appends and zero-copy windows."""

    def __init__(self, panel: MarketPanel, max_bars: int = 0, max_abs_return: float = 0.8):
        self.assets = panel.assets.copy()
        self.index = {a: i for i, a in enumerate(self.assets)}
        self.groups = panel.groups
        self.field_units = dict(panel.field_units)
        self.max_bars = int(max_bars)
        self.max_abs_return = max_abs_return
        T = panel.T
        cap = max(2 * T, 1024)
        self._dates = np.empty(cap, dtype=panel.dates.dtype)
        self._dates[:T] = panel.dates
        self.fields = {}
        for k, v in panel.fields.items():
            a = np.full((cap, panel.N), np.nan)
            a[:T] = v
            self.fields[k] = a
        if "returns" not in self.fields:
            self.fields["returns"] = np.full((cap, panel.N), np.nan)
        self.T = T
        self.total_counts = np.isfinite(panel.close).sum(axis=0).astype(np.int64)  # since inception
        self.bars_seen = T

    @property
    def dates(self) -> np.ndarray:
        return self._dates[: self.T]

    @property
    def last_ts(self):
        return self._dates[self.T - 1]

    def _grow(self) -> None:
        if self.max_bars and self.T >= self.max_bars:  # drop the oldest rows in place, in chunks
            drop = max(self.T - self.max_bars + 1, self.max_bars // 4)
            for a in self.fields.values():
                a[: self.T - drop] = a[drop : self.T]
            self._dates[: self.T - drop] = self._dates[drop : self.T]
            self.T -= drop
            return
        cap = 2 * self._dates.shape[0]
        d = np.empty(cap, dtype=self._dates.dtype)
        d[: self.T] = self._dates[: self.T]
        self._dates = d
        for k, a in self.fields.items():
            b = np.full((cap, a.shape[1]), np.nan)
            b[: self.T] = a[: self.T]
            self.fields[k] = b

    def append(self, ts, values: dict[str, np.ndarray]) -> None:
        if self.T >= self._dates.shape[0] or (self.max_bars and self.T >= self.max_bars):
            self._grow()
        t = self.T
        self._dates[t] = np.datetime64(ts).astype(self._dates.dtype)
        for k, a in self.fields.items():
            if k == "returns":
                continue
            a[t] = values.get(k, np.full(a.shape[1], np.nan))
        close, prev = self.fields["close"][t], self.fields["close"][t - 1] if t > 0 else np.full(len(self.assets), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = close / prev - 1.0
        r[~np.isfinite(r) | (np.abs(r) > self.max_abs_return)] = np.nan
        self.fields["returns"][t] = r
        self.total_counts += np.isfinite(close)
        self.T += 1
        self.bars_seen += 1

    def window(self, n: int) -> dict[str, np.ndarray]:
        lo = max(0, self.T - n)
        return {k: a[lo : self.T] for k, a in self.fields.items()}

    def to_panel(self, last: int = 0) -> MarketPanel:
        lo = max(0, self.T - last) if last else 0
        return MarketPanel(
            dates=self._dates[lo : self.T].copy(), assets=self.assets.copy(),
            fields={k: a[lo : self.T].copy() for k, a in self.fields.items()},
            groups=self.groups, field_units=dict(self.field_units),
        )


# =============================================================================
# streaming scorer
# =============================================================================


def _row_weights(sig_row, uni_row, groups, sector: bool, min_assets: int) -> np.ndarray:
    """Dollar-neutral, gross-1 weights for one cross-section (same rule as the backtester)."""
    ctx = EvalContext(universe=uni_row[None, :], groups=groups, min_assets=min_assets)
    r = cs_rank(ctx, sig_row[None, :])
    x = grp_demean(ctx, r) if sector and groups is not None else r
    x = x[0]
    valid = np.isfinite(x)
    w = np.zeros_like(x)
    if valid.sum() < min_assets:
        return w
    x0 = x[valid] - x[valid].mean()
    gross = np.abs(x0).sum()
    if gross > 1e-12:
        w[valid] = x0 / gross
    return w


class TailEvaluator:
    """Evaluates expressions only on the trailing rows their latest value depends on.

    A cross-sectional operator at the top of a factor needs one row, a 20-bar
    mean under it 20 rows, and so on (:func:`rows_needed`). Same values as a
    full-window evaluation, a fraction of the work.
    """

    def __init__(self, fields: dict, universe: np.ndarray, groups, min_assets: int, need: dict):
        self.fields, self.uni, self.groups, self.min_assets, self.need = fields, universe, groups, min_assets, need
        self._cache: dict = {}
        self._ctx: dict = {}

    def ctx(self, rows: int) -> EvalContext:
        c = self._ctx.get(rows)
        if c is None:
            c = self._ctx[rows] = EvalContext(universe=self.uni[-rows:], groups=self.groups, min_assets=self.min_assets)
        return c

    def evaluate(self, node) -> np.ndarray:
        key = str(node)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        rows = self.need[key]
        if node.is_leaf:
            out = np.asarray(self.fields[node.op][-rows:], dtype=np.float64)
        else:
            spec = OPS[node.op]
            extra = node.window if node.op in ("ts_delay", "ts_delta") else ((node.window - 1) if spec.has_window else 0)
            n_in = rows + extra
            args = [self.evaluate(c)[-n_in:] for c in node.children]
            ctx = self.ctx(args[0].shape[0])
            res = spec.fn(ctx, *args, node.window) if spec.has_window else spec.fn(ctx, *args)
            out = np.asarray(res, dtype=np.float64)[-rows:]
        self._cache[key] = out
        return out


class StreamingScorer:
    """Scores a deployed portfolio on the latest bar using only a trailing window."""

    def __init__(self, spec_d: dict, history: GrowingPanel):
        self.spec_d = spec_d
        self.spec = PortfolioSpec.from_dict(spec_d)
        self.ucfg = UniverseConfig(**spec_d.get("universe", {}))
        self.bcfg = BacktestConfig(**spec_d.get("backtest", {}))
        fields = set(history.fields)
        nodes = [canonical(parse(e, fields)) for e in self.spec.factors]
        self.lookback = max(lookback(n) for n in nodes)
        self.cores = [(strip_neg(n), -1.0 if n.op == "neg" else 1.0) for n in nodes]
        self.need: dict = {}
        for core, _ in self.cores:
            rows_needed(core, 1, self.need)
        # the universe's traded-value average needs adv_window rows of its own history, so the
        # window reaches that far beyond the oldest row any operator reads: every row it touches
        # gets exactly the batch universe (top-N and liquidity filters included)
        self.window = max(self.lookback + 2, 3) + self.ucfg.adv_window
        self.sector = self.bcfg.neutralize == "sector" and history.groups is not None
        self.rebalance = self.bcfg.rebalance
        self.alpha = 1.0 - 0.5 ** (1.0 / self.spec.halflife) if self.spec.halflife > 0 else None
        self.cur: np.ndarray | None = None
        self.last_target: np.ndarray | None = None
        self.groups = history.groups
        self.risk = self.spec.risk_config()
        self.model = None
        self.model_at = None  # the risk model reads returns from history directly: no wider factor window

    def is_rebalance(self, history: GrowingPanel) -> bool:
        """Whether the latest bar in ``history`` opens a new rebalance period (date-only)."""
        if self.rebalance == "daily" or history.T <= 1:
            return True
        return is_rebalance_bar(history.dates[history.T - 2], history.dates[history.T - 1], self.rebalance)

    @property
    def bars_needed(self) -> int:
        """Trailing bars of history this scorer reads: factor window, plus the risk model's when it is on."""
        need = self.window
        if risk_enabled(self.risk):
            need = max(need, self.risk.model_window + self.risk.model_refresh)
        return need

    def warm(self, history: GrowingPanel) -> None:
        """Initialise the turnover-smoothing and rebalance state exactly as a full-history backtest would."""
        if self.alpha is None and self.rebalance == "daily":
            return
        panel = history.to_panel()
        spec, _, _, ev, bt = build_stack(self.spec_d, panel)
        if self.alpha is not None:
            _, w = spec_weights(spec, ev, bt, overlay=False, drift=False)  # smoothing state is pre-overlay
            self.cur = w[-1].copy()
        if self.rebalance != "daily":
            _, w_tgt = spec_weights(spec, ev, bt, overlay=True, drift=False)
            self.last_target = w_tgt[-1].copy()

    def prime(self, history: GrowingPanel) -> None:
        """Dry-run one score so the first live bar pays no first-call costs (kernels, caches); state is restored."""
        cur = None if self.cur is None else self.cur.copy()
        last_target = None if self.last_target is None else self.last_target.copy()
        model, model_at = self.model, self.model_at
        try:
            self.score(history)
        except Exception:  # priming is an optimisation only; a real error shows up on the live bar
            log.debug("scorer priming failed", exc_info=True)
        self.cur, self.last_target, self.model, self.model_at = cur, last_target, model, model_at

    def _combine_last(self, ev: TailEvaluator, uni_last: np.ndarray) -> np.ndarray:
        """Same as :func:`combine` for the latest bar: weighted mean of clipped cross-sectional z-scores."""
        ctx1 = EvalContext(universe=uni_last, groups=self.groups, min_assets=self.bcfg.min_assets)
        total = wsum = None
        for (core, sign), w in zip(self.cores, self.spec.weights):
            if w == 0:
                continue
            z = np.clip(cs_zscore(ctx1, sign * ev.evaluate(core)[-1:]), -3.0, 3.0)[0]
            valid = np.isfinite(z)
            part, cover = np.where(valid, z * w, 0.0), valid * abs(w)
            total = part if total is None else total + part
            wsum = cover if wsum is None else wsum + cover
        with np.errstate(invalid="ignore", divide="ignore"):
            out = total / wsum
        out[wsum == 0] = np.nan
        return out

    def _overlay(self, w: np.ndarray, history: GrowingPanel) -> np.ndarray:
        rc = self.risk
        if not risk_enabled(rc):
            return w
        a = history.bars_seen - 1  # absolute bar index: same refresh bars as the batch backtest
        r = a - a % rc.model_refresh
        if r >= rc.model_window - 1 and self.model_at != r:
            end = history.T - 1 - (a - r)
            lo = end - rc.model_window + 1
            if lo >= 0:
                self.model = estimate_model(history.fields["returns"][lo : end + 1], rc.model_factors)
                self.model_at = r
        return overlay_row(w, self.model, rc, long_only=self.spec.long_only)

    def score(self, history: GrowingPanel) -> tuple[np.ndarray, np.ndarray]:
        if self.rebalance != "daily" and not self.is_rebalance(history):
            n = len(history.assets)
            w = self.last_target.copy() if self.last_target is not None else np.zeros(n)
            return w, np.full(n, np.nan)
        win = history.window(self.window)
        close = win["close"]
        prior = history.total_counts - np.isfinite(close).sum(axis=0)
        uni = universe_mask(close, win.get("volume"), self.ucfg, prior_counts=prior)
        ev = TailEvaluator(win, uni, self.groups, self.bcfg.min_assets, self.need)
        sig = self._combine_last(ev, uni[-1:])
        target = _row_weights(sig, uni[-1], self.groups, self.sector, self.bcfg.min_assets)
        if self.spec.long_only:
            target = long_only_weights(target, self.spec.top_fraction)
        if self.alpha is None:
            out = self._overlay(target, history)
            self.last_target = out.copy()
            return out, sig
        if self.cur is None:
            self.cur = np.zeros_like(target)
        if np.abs(target).sum() == 0:
            self.cur = np.zeros_like(target)
        else:
            cur = (1 - self.alpha) * self.cur + self.alpha * target
            g = np.abs(cur).sum()
            self.cur = cur / g if g > 0 else cur
        out = self._overlay(self.cur.copy(), history)
        self.last_target = out.copy()
        return out, sig


# =============================================================================
# background research (separate process)
# =============================================================================


def _set_threads(n: int) -> None:
    try:
        import numba

        numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))
    except ImportError:  # pragma: no cover
        pass


def research_job(cfg_dict: dict, panel: MarketPanel, state_dir: str, tag: str, champion: dict | None,
                 rounds: int) -> dict:
    """Run one research campaign on a snapshot; return what changed (merged by the engine).

    Runs in a child process: it reads the knowledge base from disk, works in a
    private scratch directory and never writes the live state, so the trading
    process stays the single writer.
    """
    from .orchestrator import Swarm
    from .report import write_report

    _set_threads(max(1, (os.cpu_count() or 2) - 1))  # leave a core for the live decision path
    t0 = time.perf_counter()
    cfg = RunConfig.from_dict(cfg_dict)
    kb = KnowledgeBase(state_dir)
    before = {k: (r.status, r.retired_reason) for k, r in kb.library.items()}
    n_val, views = len(kb.validation_trials), int(kb.meta.get("holdout_views", 0))
    tmp = Path(tempfile.mkdtemp(prefix="alphaswarm_research_"))
    try:
        kb.dir = tmp
        cfg.state_dir = str(tmp)
        swarm = Swarm(cfg, panel=panel, kb=kb, deploy=False)
        hist = swarm.run(rounds=rounds)
        compare = {}
        if champion:
            first = int(np.searchsorted(panel.dates, np.datetime64(champion["deployed_at"]).astype(panel.dates.dtype),
                                        side="right"))
            compare["champion"] = (PortfolioSpec.from_dict(champion["spec"]), first)
        holdout = swarm.evaluate_holdout(compare)
        out_dir = Path(state_dir) / "research" / tag
        write_report(swarm, holdout, out_dir)
        if (tmp / "messages.jsonl").exists():
            shutil.copy(tmp / "messages.jsonl", out_dir / "messages.jsonl")
        challenger = None
        if swarm.final_spec is not None and holdout.get("portfolio"):
            challenger = {"spec": swarm.spec_record(swarm.final_spec), "test": holdout["portfolio"]["test"]}
        trials = []
        if (tmp / "ledger.jsonl").exists():
            import json

            with open(tmp / "ledger.jsonl", encoding="utf-8") as fh:
                trials = [json.loads(line) for line in fh if line.strip()]
        changed = [r.to_dict() for k, r in kb.library.items() if before.get(k) != (r.status, r.retired_reason)]
        swarm.release()
        return {
            "tag": tag,
            "seconds": round(time.perf_counter() - t0, 1),
            "accepted": int(sum(h["accepted"] for h in hist)),
            "hypotheses": int(sum(h["evaluated"] for h in hist)),
            "trials": trials,
            "validation_trials": kb.validation_trials[n_val:],
            "avg_corr": kb.validation_avg_corr,
            "library": changed,
            "agent_state": kb.agent_state,
            "rounds": len(hist),
            "holdout_views": int(kb.meta.get("holdout_views", 0)) - views,
            "challenger": challenger,
            "champion_test": holdout["compare"].get("champion"),
            "report": str(out_dir / "report.md"),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def merge_research(kb: KnowledgeBase, delta: dict) -> None:
    """Fold a research result into the live knowledge base (live retirements win)."""
    for rec in delta["trials"]:
        kb.record_trial(rec)
    kb.validation_trials.extend(delta["validation_trials"])
    kb.validation_avg_corr = delta["avg_corr"]
    for d in delta["library"]:
        rec = FactorRecord.from_dict(d)
        cur = kb.library.get(rec.key)
        if cur is None:
            kb.add_factor(rec)
        elif cur.status == "active":
            if rec.status == "retired":
                kb.retire(rec.key, rec.retired_reason)
            else:
                cur.train, cur.validation = rec.train, rec.validation
    kb.agent_state.update(delta["agent_state"])
    kb.meta["rounds_total"] = int(kb.meta.get("rounds_total", 0)) + delta["rounds"]
    kb.meta["holdout_views"] = int(kb.meta.get("holdout_views", 0)) + delta["holdout_views"]
    kb.meta.setdefault("runs", []).append({"run_id": delta["tag"], "rounds": delta["rounds"],
                                           "library": len(kb.active_factors())})
    kb.save()


# =============================================================================
# engine
# =============================================================================


def _default_state(cfg: RunConfig) -> dict:
    return {
        "bars": 0,
        "last_ts": None,
        "champions": [],
        "risk": {"scale": 1.0},
        "research": {"runs": 0, "last_bar": None, "every": cfg.realtime.research_every_bars, "submitted": None},
        "paper": {"pending": {}, "last_weights": None, "last_orders": None},
        "equity": {"value": 1.0, "peak": 1.0},
        "pretrade": {"kill": None, "binding": [], "binding_bars": 0, "halted_bars": 0},
        "decay_streak": {},
        "events": [],
        "latency_ms": {},
    }


class RealtimeEngine:
    def __init__(self, cfg: RunConfig, history: MarketPanel, llm_client=None):
        self.cfg = cfg.validate()
        set_periods_per_year(cfg.backtest.bars_per_year)
        _set_threads(cfg.realtime.live_threads)  # small per-bar work: threads only add overhead and contention
        self.state_dir = secure_state_dir(cfg.state_dir, cfg.security.private_state)
        self._lock = _Lock(self.state_dir / ".autopilot.lock")  # one trading process per book
        self._lock.acquire()
        self.alerts = Alerter(cfg.alerts, self.state_dir, "realtime")
        self._started = False
        self._checkpoint_failures = 0
        self._sync = fsutil.SyncThrottle(cfg.realtime.sync_seconds)  # flushes of the per-bar state
        self._flusher = fsutil.BackgroundSync()  # order files reach the disk without the engine waiting
        self.audit = None
        try:
            self.key = load_key(cfg.security)
            if cfg.security.audit_log:
                self.audit = open_audit(self.state_dir, self.key)
            cfg.save(self.state_dir / "config.json")
            self.kb = KnowledgeBase(self.state_dir)
            path = self.state_dir / "realtime_state.json"
            self.state = _default_state(cfg)
            if path.exists():
                import json

                self.state.update(json.loads(path.read_text()))
            self.hist = GrowingPanel(history, max_bars=cfg.realtime.max_history_bars,
                                     max_abs_return=cfg.data.max_abs_return)
            self.delay = cfg.backtest.delay
            self.llm_client = llm_client
            self.scorer: StreamingScorer | None = None
            champ = self.champion()
            if champ:
                self._install(champ["spec"])
            self._pool: ProcessPoolExecutor | None = None
            self._future: Future | None = None
            self.latency: deque = deque(maxlen=20_000)
            self.housekeeping: deque = deque(maxlen=20_000)
            self._track_fh = None
            self._kb_dirty = False
            self.bar_log: deque = deque(maxlen=200)
            self.last_realized_weights: np.ndarray | None = None
            # execution feedback: fills from the OMS (or the simulated broker), reconciliation, measured costs
            self.execution = ExecutionTracker(self.state_dir, cfg.execution, cfg.autopilot.capital,
                                              cfg.backtest.cost_bps, audit=self.audit, on_event=self._event)
            self.broker = (SimulatedBroker(self.state_dir, self.execution.dir, cfg.execution.simulate_fills_bps,
                                           seed=cfg.search.seed) if cfg.execution.simulate_fills_bps >= 0 else None)
            cfg.backtest.cost_bps = self.execution.cost_bps()  # the measured cost, when learning is on
        except Exception:
            self._lock.release()
            raise

    # ---- champion ---------------------------------------------------------
    def champion(self) -> dict | None:
        ch = self.state["champions"]
        return ch[-1] if ch and ch[-1].get("spec") else None

    def version(self) -> int:
        ch = self.state["champions"]
        return ch[-1]["version"] if ch else 0

    def _install(self, spec: dict | None) -> None:
        if spec is None:
            self.scorer = None
            return
        self.scorer = StreamingScorer(spec, self.hist)
        cap = self.hist.max_bars
        # trimming keeps at least 3/4 of the cap, which must still cover what the scorer reads
        need = -(-4 * self.scorer.bars_needed // 3) + 1
        if cap and cap < need:
            log.warning("realtime.max_history_bars=%d is too small for the deployed portfolio; keeping %d bars",
                        cap, need)
            self.hist.max_bars = need
        self.scorer.warm(self.hist)
        self.scorer.prime(self.hist)

    def _deploy(self, action: str, spec: dict | None, reason: str, **extra) -> None:
        version = self.version() + 1
        ts = str(self.hist.last_ts)
        self.state["champions"].append({"version": version, "deployed_at": ts, "spec": spec, "reason": reason, **extra})
        if self.audit is not None:
            self.audit.append("deploy", {"version": version, "action": action, "deployed_at": ts,
                                         "spec_sha256": spec_digest(spec), "spec": spec})
        self.kb.portfolio_spec = spec
        self._kb_dirty = True
        self._event(action, version=version, reason=reason, **extra)
        self._install(spec)

    def _event(self, kind: str, **kw) -> None:
        ev = {"bar": self.state["bars"], "ts": str(self.hist.last_ts), "kind": kind, **kw}
        self.state["events"] = (self.state["events"] + [ev])[-500:]
        log.info("%s %s", kind, kw)
        if self.audit is not None:
            self.audit.append("event", ev)
        self.alerts.notify(kind, ev)

    # ---- bars -------------------------------------------------------------
    def _align(self, bar) -> dict[str, np.ndarray]:
        if isinstance(bar, dict):
            return {k: np.asarray(v, dtype=np.float64) for k, v in bar.items()}
        import pandas as pd

        df = bar  # DataFrame with a ticker column
        idx = df["ticker"].astype(str).str.strip().map(self.hist.index)
        known = idx.notna().to_numpy()
        pos = idx[known].astype(int).to_numpy()
        out = {}
        for k in self.hist.fields:
            if k == "returns" or k not in df.columns:
                continue
            a = np.full(len(self.hist.assets), np.nan)
            # untrusted input: text in a numeric column becomes missing, never an exception
            a[pos] = pd.to_numeric(df.loc[known, k], errors="coerce").to_numpy(dtype=np.float64)
            out[k] = a
        return out

    def on_bar(self, ts, bar) -> dict:
        t0 = time.perf_counter()
        ts = np.datetime64(ts)
        info = {"ts": str(ts), "status": "ok"}
        if self.hist.T and ts.astype(self.hist.dates.dtype) <= self.hist.last_ts:
            info["status"] = "stale"
            return info
        values = self._align(bar)
        close = values.get("close")
        if close is None:
            info["status"] = "rejected: no close"
            return info
        recent = np.isfinite(self.hist.fields["close"][max(0, self.hist.T - 20) : self.hist.T]).sum(axis=1)
        if recent.size and np.isfinite(close).sum() < 0.5 * np.median(recent):
            info["status"] = "rejected: incomplete bar"
            self._event("incomplete_bar", names=int(np.isfinite(close).sum()), typical=float(np.median(recent)))
            return info
        self.hist.append(ts, values)
        self.state["bars"] += 1
        self.state["last_ts"] = str(ts)

        realized = self._realize()
        rebal_due = True if self.scorer is None else self.scorer.is_rebalance(self.hist)
        cur_scale = float(self.state["risk"]["scale"])
        last_scale = self.state["paper"].get("last_scale")
        scale_changed = last_scale is not None and abs(cur_scale - float(last_scale)) > 1e-12
        kill = kill_status(self.state_dir)
        pt_kill = (self.state.get("pretrade") or {}).get("kill")
        if rebal_due or kill is not None or pt_kill is not None or scale_changed:
            target = self._decide()
            w, pre = self._pretrade(target)
            try:
                orders = self._orders(w, pre)
            except OSError as exc:  # e.g. the OMS holding the order file open on Windows: retried next bar
                log.error("could not write orders: %s", exc)
                self._event("orders_failed", error=f"{type(exc).__name__}: {exc}")
                orders = None
        else:
            pre = {"status": "ok", "binding": []}
            orders = None
        self._book_sent(rebalanced=orders is not None)
        decision_ms = 1000 * (time.perf_counter() - t0)
        self.latency.append(decision_ms)

        # housekeeping: after the orders are out, so it never delays a decision
        t1 = time.perf_counter()
        self._collect_research()  # a finished background run may hot-swap the portfolio for the next bar
        bars = self.state["bars"]
        if bars % max(1, self.cfg.realtime.monitor_every_bars) == 0:
            self._monitor()
        self._schedule_research()
        if self.broker is not None and orders:
            self.broker.on_orders()
        self._execution_feedback(bars)
        if bars % max(1, self.cfg.realtime.checkpoint_every_bars) == 0:
            self.checkpoint()
        self.housekeeping.append(1000 * (time.perf_counter() - t1))
        info.update({"decision_ms": round(decision_ms, 2), "orders": orders, "realized": realized,
                     "version": self.version(), "research_running": self._future is not None})
        if pre["status"] != "ok" or pre["binding"]:
            info["pretrade"] = {"status": pre["status"], "binding": pre["binding"]}
        self.bar_log.append(info)
        return info

    # ---- decision path ------------------------------------------------------
    def _decide(self) -> np.ndarray:
        """The model's target weights for this bar (after the risk overlay and drawdown de-risking)."""
        if self.scorer is None:
            return np.zeros(len(self.hist.assets))
        w, _ = self.scorer.score(self.hist)
        return w * float(self.state["risk"]["scale"])

    def _held(self) -> np.ndarray:
        """Weights last sent to the OMS: what the book holds once they are executed."""
        lo = self.state["paper"]["last_orders"]
        return np.asarray(lo, dtype=np.float64) if lo is not None else np.zeros(len(self.hist.assets))

    def _pretrade(self, target: np.ndarray) -> tuple[np.ndarray, dict]:
        """Kill switch and hard limits: turn the model's target into the weights actually sent."""
        kill = kill_status(self.state_dir)
        pt = self.state.setdefault("pretrade", {"kill": None, "binding": [], "binding_bars": 0, "halted_bars": 0})
        if bool(kill) != bool(pt.get("kill")):
            if kill:
                self._event("kill_switch", action=kill["action"], reason=kill["reason"])
                log.warning("kill switch: %s (%s)", kill["action"], kill["reason"] or "no reason given")
            else:
                self._event("kill_switch_released")
                log.warning("kill switch released: trading resumes")
            pt["kill"] = kill
        lim = self.cfg.limits
        adv = None
        if kill is None and lim.max_participation > 0:
            win = self.hist.window(lim.adv_window)
            adv = trailing_adv(win["close"], win.get("volume"), lim.adv_window)
        w, rep = apply_limits(target, self._held(), lim, self.cfg.autopilot.capital, adv, kill)
        names = sorted({b.split(":")[0] for b in rep["binding"]})
        if names != pt.get("binding", []):
            self._event("limits_binding" if names else "limits_clear", limits=rep["binding"])
            pt["binding"] = names
        pt["binding_bars"] = pt.get("binding_bars", 0) + bool(names)
        pt["halted_bars"] = pt.get("halted_bars", 0) + bool(kill)
        return w, rep

    def _active_rebalance(self) -> str:
        return self.scorer.rebalance if self.scorer is not None else self.cfg.backtest.rebalance

    def _book_sent(self, rebalanced: bool = True) -> None:
        """Record the bar's trade decision for later P&L booking (hold bars drift shares with zero trades)."""
        paper = self.state["paper"]
        cur_scale = float(self.state["risk"]["scale"])
        if rebalanced:
            paper["last_scale"] = cur_scale
        paper["pending"][str(self.hist.last_ts)] = {
            "w": self._held().tolist(),
            "rebalanced": bool(rebalanced),
            "version": self.version(),
            "scale": cur_scale,
        }

    def _execution_feedback(self, bars: int) -> None:
        """Fills in, reconciliation, measured costs (housekeeping: after the orders are out)."""
        ex = self.execution
        pending = ex.pending()
        if not pending and ex.st["fills"] == 0:
            return  # no OMS feedback connected
        if pending:
            manifest = read_targets(self.state_dir / "outbox")[0] or {}
            ex.ingest(history_ref_price(self.hist.dates, self.hist.fields["close"], self.hist.index),
                      default_as_of=manifest.get("as_of"))
        if pending or bars % max(1, self.cfg.realtime.monitor_every_bars) == 0:
            ex.reconcile(self.state_dir / "outbox")
        self.cfg.backtest.cost_bps = ex.cost_bps()

    def _realize(self) -> int:
        """Book this bar's return for the position decided ``1 + delay`` bars earlier."""
        paper = self.state["paper"]
        lag = 1 + self.delay
        if self.hist.T <= lag:
            return 0
        key = str(self.hist.dates[self.hist.T - 1 - lag])
        stale = [k for k in paper["pending"] if k < key]  # cannot be valued any more (gap in the stream)
        for k in stale:
            paper["pending"].pop(k)
        entry = paper["pending"].pop(key, None)
        if entry is None:
            return 0
        rebalanced = bool(entry.get("rebalanced", True))
        prev = (np.asarray(paper["last_weights"], dtype=np.float64)
                if paper["last_weights"] is not None else np.zeros(len(self.hist.assets)))
        if rebalanced:
            w = np.asarray(entry["w"], dtype=np.float64)
            turnover = float(np.abs(w - prev).sum())
        else:
            w = prev
            turnover = 0.0
        if not w.any() and not prev.any():
            return 0
        r = self.hist.fields["returns"][self.hist.T - 1]
        gross = float(np.nansum(w * np.where(np.isfinite(r), r, 0.0)))
        # trading costs on the change, borrow on the short side held over the bar
        cost = turnover * self.cfg.backtest.cost_bps / 1e4 + float(borrow_cost(w, self.cfg.backtest)[0])
        net = gross - cost
        self.last_realized_weights = w.copy()
        self._write_track({"signal_date": key, "realized_date": str(self.hist.last_ts), "gross": gross, "cost": cost,
                           "net": net, "turnover": turnover, "exposure": float(np.abs(w).sum()),
                           "n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()),
                           "version": entry["version"], "scale": entry["scale"]})
        if self._active_rebalance() != "daily" or not rebalanced:
            paper["last_weights"] = drift_step(w, r).tolist()
        else:
            paper["last_weights"] = w.tolist()
        eq = self.state.setdefault("equity", {"value": 1.0, "peak": 1.0})
        eq["value"] *= 1.0 + net
        eq["peak"] = max(eq["peak"], eq["value"])
        return 1

    def _write_track(self, row: dict) -> None:
        path = self.state_dir / "track_record.csv"
        if self._track_fh is None:
            new = not path.exists()
            self._track_fh = open(path, "a", newline="", encoding="utf-8")
            self._track_writer = csv.DictWriter(self._track_fh, fieldnames=TRACK_FIELDS)
            if new:
                self._track_writer.writeheader()
        text = format_track_row(row)
        self._track_writer.writerow(text)
        self._track_fh.flush()
        if self.audit is not None:
            self.audit.append("pnl", text)

    def _orders(self, w: np.ndarray, pre: dict | None = None) -> dict | None:
        paper = self.state["paper"]
        last = np.asarray(paper["last_orders"]) if paper["last_orders"] is not None else None
        ref = last
        if self._active_rebalance() != "daily" and paper.get("last_weights") is not None:
            ref = np.asarray(paper["last_weights"], dtype=np.float64)
        turnover = float(np.abs(w - ref).sum()) if ref is not None else float(np.abs(w).sum())
        if last is not None and turnover <= self.cfg.realtime.rebalance_threshold:
            return None
        if not w.any() and (last is None or not last.any()):
            return None
        out = self.state_dir / "outbox"
        out.mkdir(exist_ok=True)
        close = self.hist.fields["close"][self.hist.T - 1]
        cap = self.cfg.autopilot.capital
        nz = (w != 0) | ((last if last is not None else np.zeros_like(w)) != 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            shares = np.where(np.isfinite(close) & (close > 0), np.round(cap * w / close), 0.0)
        tmp = out / ".latest_targets.csv.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["ticker", "weight", "target_value", "target_shares", "last_close"])
            for j in np.flatnonzero(nz):
                wr.writerow([self.hist.assets[j], f"{w[j]:.8f}", f"{cap * w[j]:.2f}", int(shares[j]), f"{close[j]:.6g}"])
        fsutil.replace(tmp, out / "latest_targets.csv")
        manifest = {"as_of": str(self.hist.last_ts), "portfolio_version": self.version(),
                    "execute": f"after {self.delay} bar(s)" if self.delay else "now",
                    "gross": float(np.abs(w).sum()), "net": float(w.sum()), "n_long": int((w > 0).sum()),
                    "n_short": int((w < 0).sum()), "turnover_vs_last_orders": turnover,
                    "risk_scale": float(self.state["risk"]["scale"])}
        if pre is not None:
            manifest["pretrade"] = {"status": pre["status"], "binding": pre["binding"]}
        seq = int(self.state.get("orders_seq", 0)) + 1
        manifest = seal_manifest(manifest, out / "latest_targets.csv", self.key, seq)
        atomic_write_json(out / "latest_orders.json", manifest, compact=True, durable=False)
        self._flusher.submit(out / "latest_targets.csv", out / "latest_orders.json")  # flushed off the hot path
        self.state["orders_seq"] = seq
        if self.audit is not None:
            self.audit.append("orders", {k: manifest.get(k) for k in _AUDITED_ORDER_KEYS})
        paper["last_orders"] = w.tolist()
        return {k: manifest[k] for k in ("n_long", "n_short", "gross", "turnover_vs_last_orders")}

    # ---- housekeeping -------------------------------------------------------
    def _monitor(self) -> None:
        ap = self.cfg.autopilot
        lib = self.kb.active_factors()
        champ = self.champion()
        retired = []
        if lib and champ:
            fields = set(self.hist.fields)
            need = max(lookback(canonical(parse(r.expr, fields))) for r in lib)
            panel = self.hist.to_panel(last=ap.health_window + need + 2 * self.delay + 10)
            spec, _, _, ev, bt = build_stack(champ["spec"], panel)
            df = health_table(lib, panel, ev, bt, window=ap.health_window, broken_sharpe=ap.broken_sharpe)
            streak = self.state["decay_streak"]
            for row in df.to_dict("records"):
                key, status = row["key"], row["status"]
                streak[key] = streak.get(key, 0) + 1 if status == "decaying" else 0
                reason = None
                if status == "broken":
                    reason = f"live broken: recent Sharpe {row['sharpe_recent']:.2f}"
                elif streak[key] >= ap.decay_patience:
                    reason = f"live decay: significantly below expectation for {streak[key]} checks"
                if reason:
                    self.kb.retire(key, reason)
                    self._kb_dirty = True
                    streak.pop(key, None)
                    retired.append(row["expr"])
                    self._event("retired", expr=row["expr"], reason=reason)
            if retired:
                action, spec, why, extra = prune_or_keep(champ, {r.expr for r in self.kb.active_factors()}, "retirement")
                if action in ("pruned", "halted"):
                    self._deploy(action, spec, why)
                self._trigger("factor_retired")
        eq = self.state.get("equity")
        risk = self.state["risk"]
        dd = eq["value"] / eq["peak"] - 1.0 if eq else 0.0
        if eq and dd < -ap.max_drawdown and risk["scale"] >= 1.0:
            risk["scale"] = ap.derisk_scale
            self._event("derisk", drawdown=dd)
            self._trigger("risk_breach")
        elif risk["scale"] < 1.0 and dd > -ap.max_drawdown / 2:
            risk["scale"] = 1.0
            self._event("rerisk", drawdown=dd)

    def _trigger(self, why: str) -> None:
        self.state["research"].setdefault("pending_triggers", [])
        if why not in self.state["research"]["pending_triggers"]:
            self.state["research"]["pending_triggers"].append(why)

    def _schedule_research(self) -> None:
        if self._future is not None:
            return
        r, rt, ap = self.state["research"], self.cfg.realtime, self.cfg.autopilot
        triggers = list(r.get("pending_triggers", []))
        since = math.inf if r["last_bar"] is None else self.state["bars"] - r["last_bar"]
        if self.champion() is None and r["runs"] == 0 and "bootstrap" not in triggers:
            triggers.append("bootstrap")
        elif len(self.kb.active_factors()) < ap.target_library and since >= max(1, r["every"] // 2):
            triggers.append("library_thin")
        if since >= r["every"]:
            triggers.append("scheduled")
        if not triggers:
            return
        rounds = ap.bootstrap_rounds if "bootstrap" in triggers else ap.research_rounds
        window = rt.research_window_bars or ap.lookback_days
        panel = self.hist.to_panel(last=window)
        tag = f"rt_{self.state['bars']:07d}"
        r["pending_triggers"] = []
        r["submitted"] = {"bar": self.state["bars"], "triggers": triggers, "tag": tag, "rounds": rounds}
        self.kb.save()  # the child reads the knowledge base from disk
        args = (self.cfg.to_dict(), panel, str(self.state_dir), tag, self.champion(), rounds)
        self._event("research_submitted", triggers=triggers, rounds=rounds, bars=panel.T)
        if rt.async_research:
            if self._pool is None:
                import multiprocessing as mp

                self._pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            self._future = self._pool.submit(research_job, *args)
        else:
            f: Future = Future()
            try:
                f.set_result(research_job(*args))
            except Exception as exc:
                f.set_exception(exc)
            self._future = f

    def _collect_research(self) -> None:
        if self._future is None or not self._future.done():
            return
        fut, self._future = self._future, None
        r, ap, rt = self.state["research"], self.cfg.autopilot, self.cfg.realtime
        sub = r.get("submitted") or {}
        r["last_bar"], r["runs"] = sub.get("bar", self.state["bars"]), r["runs"] + 1
        try:
            delta = fut.result()
        except Exception as exc:  # research must never stop trading
            log.exception("background research failed")
            self._event("research_failed", error=f"{type(exc).__name__}: {exc}")
            if self._pool is not None:  # a crashed worker breaks the pool: start a fresh one next time
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = None
            return
        merge_research(self.kb, delta)  # (saves the knowledge base)
        urgent = {"bootstrap", "factor_retired", "risk_breach"}
        if delta["accepted"] == 0 and not set(sub.get("triggers", [])) & urgent:
            r["every"] = min(rt.max_research_every_bars, r["every"] * 2)
        else:
            r["every"] = rt.research_every_bars
        active = {x.expr for x in self.kb.active_factors()}
        action, spec, why, extra = decide_deployment(self.champion(), delta["challenger"], delta["champion_test"],
                                                     active, ap)
        self._event("research", triggers=sub.get("triggers"), accepted=delta["accepted"],
                    hypotheses=delta["hypotheses"], seconds=delta["seconds"], decision=action,
                    challenger_test_sharpe=(delta["challenger"] or {}).get("test", {}).get("sharpe"),
                    champion_test_sharpe=(delta["champion_test"] or {}).get("sharpe"))
        if action in ("promoted", "pruned", "halted"):
            self._deploy(action, spec, why, **extra)

    # ---- lifecycle ----------------------------------------------------------
    def latency_stats(self) -> dict:
        def pct(d, q):
            return float(np.percentile(np.fromiter(d, float), q)) if d else float("nan")

        return {"bars": len(self.latency), "p50": pct(self.latency, 50), "p95": pct(self.latency, 95),
                "p99": pct(self.latency, 99), "max": max(self.latency) if self.latency else float("nan"),
                "housekeeping_p50": pct(self.housekeeping, 50), "housekeeping_p99": pct(self.housekeeping, 99)}

    def checkpoint(self, durable: bool | None = None) -> None:
        """Save the state. Flushed to disk every ``sync_seconds`` (and on close), not every bar."""
        self.state["latency_ms"] = self.latency_stats()
        if durable is None:
            durable = self._sync.due()
        try:
            atomic_write_json(self.state_dir / "realtime_state.json", self.state, compact=True, durable=durable)
        except OSError as exc:
            # a save that fails (e.g. a file held open on Windows) must not stop trading: the next bar
            # saves again. Only a problem that persists stops the engine, rather than run without state.
            self._checkpoint_failures += 1
            log.warning("checkpoint failed (%d in a row): %s", self._checkpoint_failures, exc)
            if self._checkpoint_failures == 1:
                self._event("checkpoint_failed", error=f"{type(exc).__name__}: {exc}")
            if self._checkpoint_failures >= 100:
                raise
            return
        if self._checkpoint_failures:
            self._event("checkpoint_recovered", failed=self._checkpoint_failures)
            self._checkpoint_failures = 0
        if self._kb_dirty:
            self.kb.save()
            self._kb_dirty = False

    def run(self, source: Iterable, max_bars: int | None = None, progress: Callable[[dict], None] | None = None,
            wait_for_research: bool = False) -> list[dict]:
        out = []
        if getattr(source, "on_status", False) is None:  # feed problems (stale feed, rejected files) become events
            source.on_status = self._event
        self._started = True
        self._event("engine_started", bars=self.state["bars"], portfolio_version=self.version())
        try:
            for ts, bar in source:
                info = self.on_bar(ts, bar)
                out.append(info)
                if progress:
                    progress(info)
                if max_bars and len(out) >= max_bars:
                    break
            if wait_for_research and self._future is not None:
                from concurrent.futures import wait

                wait([self._future])
                self._collect_research()
        except Exception as exc:
            self._event("engine_error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.close()
        return out

    def close(self) -> None:
        try:
            if self._started:
                self._event("engine_stopped", bars=self.state["bars"])
            self._kb_dirty = True
            self.checkpoint(durable=True)
            if self.execution is not None:
                self.execution.save(durable=True)
            write_realtime_report(self)
        finally:
            self.alerts.close()
            self._flusher.close()
            if self._pool is not None:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = None
            if self._track_fh:
                self._track_fh.close()
                self._track_fh = None
            if self.audit is not None:
                self.audit.close()
            self._lock.release()


def write_realtime_report(eng: RealtimeEngine) -> Path:
    st = eng.state
    lat = eng.latency_stats()
    rows = read_track_record(eng.state_dir)
    live = live_stats(rows)
    champ = eng.champion()
    L = ["# AlphaSwarm real-time engine", "",
         f"State `{eng.state_dir}` · bars processed {st['bars']} · last bar {st.get('last_ts')} · "
         f"{len(eng.hist.assets)} assets", "",
         "## Latency", "",
         "Decision path = bar arrival to orders written (validation, history update, P&L booking, scoring, orders). "
         "Housekeeping (monitoring, research scheduling, checkpoint) runs after the orders are out.", "",
         "| Bars | Decision p50 | p95 | p99 | max | Housekeeping p50 | p99 |", "|---|---|---|---|---|---|---|",
         f"| {lat['bars']} | {_f(lat['p50'])} ms | {_f(lat['p95'])} ms | {_f(lat['p99'])} ms | {_f(lat['max'])} ms | "
         f"{_f(lat['housekeeping_p50'])} ms | {_f(lat['housekeeping_p99'])} ms |", "",
         "## Live paper track record", ""]
    if live.get("days"):
        eq = np.cumprod(1 + np.nan_to_num([r["net"] for r in rows]))
        L += [f"`{_spark(eq)}`", "", "| Bars | Net Sharpe | Total return | Max DD | Hit rate | Costs |",
              "|---|---|---|---|---|---|",
              f"| {live['days']} | {_f(live['sharpe'])} | {_f(live['total_return'], 1, True)} | "
              f"{_f(live['max_drawdown'], 1, True)} | {_f(live['hit_rate'], 0, True)} | {_f(live['total_cost'], 2, True)} |"]
    else:
        L.append("No realised bars yet.")
    pt = st.get("pretrade") or {}
    kill = kill_status(eng.state_dir)
    if kill or limits_enabled(eng.cfg.limits) or pt.get("halted_bars"):
        lim = eng.cfg.limits
        L += ["", "## Pre-trade controls", ""]
        if kill:
            L.append(f"**KILL SWITCH ON** ({kill['action']}): {kill['reason'] or 'no reason given'}. "
                     f"Remove it with `alphaswarm resume --state {eng.state_dir}`.")
        on = [f"{k} {v:g}" for k, v in (("max_weight", lim.max_weight), ("max_gross", lim.max_gross),
                                         ("max_participation", lim.max_participation),
                                         ("max_turnover", lim.max_turnover)) if v > 0]
        L.append(f"Limits: {', '.join(on) if on else 'none'} · a limit bound on {pt.get('binding_bars', 0)} bar(s) · "
                 f"halted on {pt.get('halted_bars', 0)} bar(s).")
    L += execution_section(getattr(eng, "execution", None), getattr(eng, "broker", None) is not None)
    L += ["", "## Portfolio in force", ""]
    if champ:
        L.append(f"Version **{champ['version']}** since {champ['deployed_at']} ({champ['reason']}).")
        L += ["", "| Factor | Weight |", "|---|---|"]
        L += [f"| `{f}` | {w:.3f} |" for f, w in zip(champ["spec"]["factors"], champ["spec"]["weights"])]
    else:
        L.append("None yet: flat until background research deploys a portfolio.")
    ev = [e for e in st["events"] if e["kind"] in ("research", "research_failed", "promoted", "pruned", "halted",
                                                   "retired", "derisk", "rerisk", "kill_switch",
                                                   "kill_switch_released", "limits_binding", "limits_clear",
                                                   "reconciliation_break", "reconciliation_ok", "fills_overdue",
                                                   "fills_rejected", "cost_model_updated")]
    if ev:
        L += ["", "## Events", ""]
        for e in ev[-40:]:
            detail = {k: v for k, v in e.items() if k not in ("bar", "ts", "kind")}
            L.append(f"- bar {e['bar']} ({e['ts']}): **{e['kind']}** {detail}")
    path = eng.state_dir / "realtime_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path

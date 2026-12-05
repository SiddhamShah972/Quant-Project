"""Autopilot: the fully automated, closed research-to-trading loop.

Each cycle runs the chain of operational agents (see
:mod:`alphaswarm.agents.operations`) over a pipeline message bus:

    ingest -> monitor -> (research) -> deploy -> orders + paper P&L -> learn

Everything needed to resume (feed position, champion history, paper
positions, risk state, research cadence, learned agent state) is persisted
after every cycle, so the process can be stopped and restarted at any time,
e.g. once a day from cron (``alphaswarm autopilot --once``) or as a
long-running service (``--interval``).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .alerts import Alerter
from .execution import ExecutionTracker, SimulatedBroker, execution_section
from .security import load_key, open_audit, secure_state_dir
from .agents.operations import (
    DataAgent,
    DeploymentAgent,
    ExecutionAgent,
    MonitorAgent,
    PipelineContext,
    PTopics,
    ResearchDirector,
    default_state,
    live_stats,
    read_track_record,
)
from .analytics.metrics import set_periods_per_year
from .bus import MessageBus
from .config import RunConfig
from .data.panel import MarketPanel
from .feeds import make_feed
from .memory import KnowledgeBase, atomic_write_json

log = logging.getLogger("alphaswarm.autopilot")

__all__ = ["Autopilot", "AutopilotLocked"]

_SPARK = "▁▂▃▄▅▆▇█"


class AutopilotLocked(RuntimeError):
    pass


class _Lock:
    """Exclusive per-state-directory lock: two autopilots must never trade one book."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    _WIN_OFFSET = 1 << 20  # msvcrt locks a byte range: lock one byte past the PID text

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        try:
            try:
                import fcntl
            except ImportError:  # Windows
                import msvcrt

                self.fh.seek(self._WIN_OFFSET)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            self.fh = None
            raise AutopilotLocked(f"another autopilot is running on {self.path.parent}") from None
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(str(os.getpid()))
        self.fh.flush()

    def release(self) -> None:
        if self.fh:
            try:
                try:
                    import fcntl
                except ImportError:  # Windows
                    import msvcrt

                    self.fh.seek(self._WIN_OFFSET)
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass  # closing the file drops the lock anyway
            self.fh.close()
            self.fh = None


class Autopilot:
    def __init__(self, cfg: RunConfig, history: MarketPanel | None = None, llm_client=None, loader=None):
        self.cfg = cfg.validate()
        set_periods_per_year(cfg.backtest.bars_per_year)
        self.state_dir = secure_state_dir(cfg.state_dir, cfg.security.private_state)
        self._lock = _Lock(self.state_dir / ".autopilot.lock")
        self._lock.acquire()
        try:
            cfg.save(self.state_dir / "config.json")
            self.kb = KnowledgeBase(self.state_dir)
            self.state = self._load_state()
            self.feed = make_feed(cfg, history=history, loader=loader)
            self.feed.load_state(self.state.get("feed", {}))
            self.bus = MessageBus(self.state_dir / "pipeline.jsonl")
            key = load_key(cfg.security)
            self.p = PipelineContext(cfg=cfg, kb=self.kb, feed=self.feed, state=self.state,
                                     state_dir=self.state_dir, llm_client=llm_client,
                                     alerts=Alerter(cfg.alerts, self.state_dir, "autopilot"),
                                     audit=open_audit(self.state_dir, key) if cfg.security.audit_log else None,
                                     signing_key=key)
            self.p.execution = ExecutionTracker(self.state_dir, cfg.execution, cfg.autopilot.capital,
                                                cfg.backtest.cost_bps, audit=self.p.audit, on_event=self.p.event)
            if cfg.execution.simulate_fills_bps >= 0:
                self.p.broker = SimulatedBroker(self.state_dir, self.p.execution.dir, cfg.execution.simulate_fills_bps,
                                                seed=cfg.search.seed)
            cfg.backtest.cost_bps = self.p.execution.cost_bps()  # the measured cost, when learning is on
            self.agents = [cls(self.bus, self.p) for cls in
                           (DataAgent, MonitorAgent, ResearchDirector, DeploymentAgent, ExecutionAgent)]
            self.cycle_log: list[dict] = []
        except Exception:
            self._lock.release()
            raise

    # ------------------------------------------------------------------
    @property
    def _state_path(self) -> Path:
        return self.state_dir / "autopilot_state.json"

    def _load_state(self) -> dict:
        st = default_state(self.cfg)
        if self._state_path.exists():
            saved = json.loads(self._state_path.read_text())
            st.update(saved)
        return st

    def _save(self) -> None:
        self.state["feed"] = self.feed.state()
        atomic_write_json(self._state_path, self.state)
        self.kb.save()

    # ------------------------------------------------------------------
    def run_cycle(self) -> dict:
        p = self.p
        p.cycle = int(self.state["cycle"])
        p.info = {"cycle": p.cycle, "status": "ok"}
        t0 = time.perf_counter()
        errors_before = len(self.bus.errors)
        self.bus.round = p.cycle
        self.bus.publish(PTopics.CYCLE_START, "autopilot", {"cycle": p.cycle})
        info = dict(p.info)
        info["seconds"] = round(time.perf_counter() - t0, 2)
        info["errors"] = len(self.bus.errors) - errors_before
        info["version"] = p.version()
        if info["errors"]:  # an agent failed (the bus isolated it): someone should look
            err = self.bus.errors[-1]
            p.event("agent_error", count=info["errors"], handler=err["handler"], topic=err["topic"],
                    error=err["error"])
        self.bus.publish(PTopics.CYCLE_COMPLETED, "autopilot", info)
        if info["status"] != "exhausted":
            self.feed.advance()
            self.state["cycle"] = p.cycle + 1
        self._save()
        self.cycle_log.append(info)
        self.state.setdefault("cycle_log", [])
        self.state["cycle_log"] = (self.state["cycle_log"] + [_compact(info)])[-1000:]
        atomic_write_json(self._state_path, self.state)
        write_autopilot_report(self)
        return info

    def run(self, cycles: int | None = None, progress: Callable[[dict], None] | None = None) -> list[dict]:
        ap = self.cfg.autopilot
        n = ap.cycles if cycles is None else cycles
        if n == 0 and not ap.replay and ap.interval_minutes <= 0:
            n = 1  # live, no schedule: run once (cron mode)
        done = []
        service = n == 0  # runs until stopped: worth announcing starts and stops
        if service:
            self.p.event("engine_started", cycle=self.state["cycle"])
        try:
            while n == 0 or len(done) < n:
                if self.feed.exhausted:
                    break
                info = self.run_cycle()
                done.append(info)
                if progress:
                    progress(info)
                if info["status"] == "exhausted":
                    break
                if ap.interval_minutes > 0 and not ap.replay and (n == 0 or len(done) < n):
                    time.sleep(ap.interval_minutes * 60)
        except Exception as exc:
            self.p.event("engine_error", error=f"{type(exc).__name__}: {exc}")
            self._save()
            raise
        finally:
            if service:
                self.p.event("engine_stopped", cycle=self.state["cycle"])
                atomic_write_json(self._state_path, self.state)
            self.close()
        return done

    def close(self) -> None:
        if getattr(self.p, "execution", None) is not None:
            self.p.execution.save(durable=True)
        self.bus.close()
        if self.p.alerts is not None:
            self.p.alerts.close()
        if self.p.audit is not None:
            self.p.audit.close()
        self._lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _compact(info: dict) -> dict:
    out = {k: info.get(k) for k in ("cycle", "status", "data_date", "new_days", "retired", "deployment", "version",
                                     "realized_days", "live_sharpe", "drawdown", "scale", "seconds", "errors")}
    r = info.get("research")
    out["research"] = None if not r else {k: r.get(k) for k in ("triggers", "accepted", "challenger_test_sharpe", "error")}
    o = info.get("orders")
    out["orders"] = None if not o else {k: o.get(k) for k in ("n_long", "n_short", "gross", "turnover_vs_held")}
    return out


# =============================================================================
# reporting
# =============================================================================


def _f(x, nd=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _spark(values, width: int = 60) -> str:
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        return ""
    idx = np.linspace(0, v.size - 1, min(width, v.size)).astype(int)
    v = v[idx]
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-12:
        return _SPARK[0] * len(v)
    return "".join(_SPARK[int((x - lo) / (hi - lo) * (len(_SPARK) - 1))] for x in v)


def write_autopilot_report(ap: Autopilot) -> Path:
    st, cfg = ap.state, ap.cfg
    rows = read_track_record(ap.state_dir)
    live = live_stats(rows)
    champ = ap.p.champion()
    L: list[str] = []
    w = L.append
    w("# AlphaSwarm autopilot")
    w("")
    w(f"State `{ap.state_dir}` · cycles completed {st['cycle']} · data through {st.get('last_data_date') or '–'} · "
      f"mode {'replay (walk-forward simulation)' if cfg.autopilot.replay else 'live'}")
    w("")
    w("## Live paper track record")
    w("")
    w("Positions are decided at each close by the portfolio in force at that time and valued on later data only, "
      "so this record is fully out-of-sample: it is the honest measure of the whole autonomous process.")
    w("")
    if live.get("days"):
        eq = np.cumprod(1 + np.nan_to_num([r["net"] for r in rows]))
        w(f"`{_spark(eq)}`")
        w("")
        w("| Days | Net Sharpe | Sharpe 63d | Total return | Ann. return | Ann. vol | Max DD | Current DD | Hit rate | Costs paid |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        w(f"| {live['days']} | {_f(live['sharpe'])} | {_f(live['sharpe_63d'])} | {_f(live['total_return'], 1, True)} | "
          f"{_f(live['ann_return'], 1, True)} | {_f(live['ann_vol'], 1, True)} | {_f(live['max_drawdown'], 1, True)} | "
          f"{_f(live['current_drawdown'], 1, True)} | {_f(live['hit_rate'], 0, True)} | {_f(live['total_cost'], 2, True)} |")
        w("")
        w(f"From {rows[0]['signal_date']} to {rows[-1]['signal_date']}. Daily detail: `track_record.csv`.")
    else:
        w("No realised days yet (the first positions are valued once the next prices arrive).")
    for line in execution_section(ap.p.execution, ap.p.broker is not None):
        w(line)
    w("")
    w("## Portfolio in force")
    w("")
    if champ:
        s = champ["spec"]
        w(f"Version **{champ['version']}**, deployed {champ['deployed_at']} ({champ['reason']}). "
          f"Method `{s['method']}`, half-life {s['halflife']}, risk scale {st['risk']['scale']}.")
        w("")
        w("| Factor | Weight |")
        w("|---|---|")
        for f, wt in zip(s["factors"], s["weights"]):
            w(f"| `{f}` | {wt:.3f} |")
    else:
        w("None: the book is flat (no factor has passed validation yet, or all were retired).")
    w("")
    nxt = st["research"]
    since = "–" if nxt["last_cycle"] is None else st["cycle"] - nxt["last_cycle"]
    w(f"Research: {nxt['runs']} runs, cadence every {nxt['every']} cycles (adaptive), last run {since} cycles ago. "
      f"Library: {len(ap.kb.active_factors())} active, "
      f"{sum(r.status == 'retired' for r in ap.kb.library.values())} retired. "
      f"Hypotheses ever tested: {ap.kb.n_trials}; validation trials: {ap.kb.n_validation_trials}.")
    w("")
    events = st.get("events", [])
    dep = [e for e in events if e["kind"] in ("promoted", "pruned", "halted")]
    if dep:
        w("## Deployments")
        w("")
        w("| Cycle | Date | Action | Version | Reason |")
        w("|---|---|---|---|---|")
        for e in dep[-25:]:
            w(f"| {e['cycle']} | {e['date']} | {e['kind']} | {e.get('version')} | {e.get('reason', '')} |")
        w("")
    res = [e for e in events if e["kind"] in ("research", "research_failed")]
    if res:
        w("## Research runs")
        w("")
        w("| Cycle | Date | Triggers | Accepted | Library | Challenger holdout SR | Champion holdout SR |")
        w("|---|---|---|---|---|---|---|")
        for e in res[-25:]:
            if e["kind"] == "research_failed":
                w(f"| {e['cycle']} | {e['date']} | failed: {e.get('error')} | | | | |")
                continue
            w(f"| {e['cycle']} | {e['date']} | {', '.join(e['triggers'])} | {e['accepted']} | {e['library']} | "
              f"{_f(e.get('challenger_test_sharpe'))} | {_f(e.get('champion_test_sharpe'))} |")
        w("")
    ret = [e for e in events if e["kind"] in ("retired", "derisk", "rerisk", "execution_error")]
    if ret:
        w("## Monitoring events")
        w("")
        for e in ret[-30:]:
            detail = e.get("expr") or ""
            w(f"- cycle {e['cycle']} ({e['date']}): **{e['kind']}** {('`' + detail + '`') if detail else ''} "
              f"{e.get('reason', '')}{' drawdown ' + _f(e.get('drawdown'), 1, True) if 'drawdown' in e else ''}")
        w("")
    log_rows = st.get("cycle_log", [])[-15:]
    if log_rows:
        w("## Recent cycles")
        w("")
        w("| Cycle | Data date | New days | Research | Deployment | Orders (L/S) | Realised days | Live SR | Scale | Secs |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for c in log_rows:
            r = c.get("research")
            rtxt = "–" if not r else ("failed" if r.get("error") else f"{'+'.join(r['triggers'])}: {r['accepted']} new")
            o = c.get("orders")
            otxt = "–" if not o else f"{o['n_long']}/{o['n_short']}"
            w(f"| {c['cycle']} | {c.get('data_date') or c['status']} | {c.get('new_days') or 0} | {rtxt} | "
              f"{c.get('deployment') or '–'} | {otxt} | {c.get('realized_days') or 0} | {_f(c.get('live_sharpe'))} | "
              f"{_f(c.get('scale'))} | {_f(c.get('seconds'), 1)} |")
        w("")
    w("Latest orders: `outbox/latest_targets.csv` (manifest `outbox/latest_orders.json`). "
      "Per-run research reports: `research/cycle_*/report.md`. Audit trails: `pipeline.jsonl`, `messages.jsonl`.")
    path = ap.state_dir / "autopilot_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path

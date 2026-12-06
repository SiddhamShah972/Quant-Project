"""Operational agents that close the loop from research to trading and back.

One autopilot *cycle* is a chain of messages on the pipeline bus::

    cycle.start
      -> DataAgent          data.updated   (or data.stale / data.exhausted)
      -> MonitorAgent       factor.retired*, risk.update?, monitor.report
      -> ResearchDirector   research.completed / research.skipped / research.failed
      -> DeploymentAgent    portfolio.promoted / kept / pruned / halted, deployment.ready
      -> ExecutionAgent     orders.generated, pnl.updated
    cycle.completed

Feedback paths:
  * live paper P&L -> MonitorAgent risk checks -> de-risking + research triggers
  * live factor decay -> retirement -> research trigger, and the research agent
    down-weights the retired factor's building blocks in its next run
  * research outcomes -> adaptive research cadence (back off when nothing is found)
"""

from __future__ import annotations

import csv
import gc
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..analytics.backtest import BacktestConfig, Backtester, borrow_per_bar, drift_step, is_rebalance_bar
from ..analytics.metrics import sharpe, summarize_returns
from ..analytics.portfolio import PortfolioSpec
from ..bus import Message, MessageBus
from ..config import RunConfig
from ..data.panel import MarketPanel, UniverseConfig, build_universe
from ..expr.evaluator import Evaluator
from ..expr.ops import EvalContext
from ..feeds import Feed, FeedExhausted
from ..live import build_stack, health_table, spec_weights
from ..memory import KnowledgeBase, atomic_write_json
from ..pretrade import apply_limits, kill_status, trailing_adv
from .. import fsutil
from ..execution import history_ref_price, read_targets
from ..security import seal_manifest, spec_digest

_AUDITED_ORDER_KEYS = ("seq", "as_of", "portfolio_version", "targets_file", "targets_sha256", "gross", "net",
                       "n_long", "n_short", "signed", "signature")

__all__ = [
    "PTopics",
    "PipelineContext",
    "DataAgent",
    "MonitorAgent",
    "ResearchDirector",
    "DeploymentAgent",
    "ExecutionAgent",
    "read_track_record",
    "live_stats",
    "decide_deployment",
    "prune_or_keep",
]

log = logging.getLogger("alphaswarm.pipeline")

TRACK_FIELDS = ["signal_date", "realized_date", "gross", "cost", "net", "turnover", "exposure", "n_long",
                "n_short", "version", "scale"]


def format_track_row(row: dict) -> dict:
    """A track-record row exactly as it is written to (and read back from) track_record.csv."""
    def fmt(v):
        if v is None:
            return ""
        return f"{v:.10f}" if isinstance(v, float) else str(v)

    return {k: fmt(row.get(k)) for k in TRACK_FIELDS}


class PTopics:
    CYCLE_START = "cycle.start"
    CYCLE_COMPLETED = "cycle.completed"
    DATA_UPDATED = "data.updated"
    DATA_STALE = "data.stale"
    DATA_EXHAUSTED = "data.exhausted"
    FACTOR_RETIRED = "factor.retired"
    RISK_UPDATE = "risk.update"
    MONITOR_REPORT = "monitor.report"
    RESEARCH_COMPLETED = "research.completed"
    RESEARCH_SKIPPED = "research.skipped"
    RESEARCH_FAILED = "research.failed"
    PORTFOLIO_PROMOTED = "portfolio.promoted"
    PORTFOLIO_KEPT = "portfolio.kept"
    PORTFOLIO_PRUNED = "portfolio.pruned"
    PORTFOLIO_HALTED = "portfolio.halted"
    DEPLOYMENT_READY = "deployment.ready"
    ORDERS_GENERATED = "orders.generated"
    PNL_UPDATED = "pnl.updated"


def default_state(cfg: RunConfig) -> dict:
    return {
        "cycle": 0,
        "feed": {},
        "last_data_date": None,
        "research": {"last_cycle": None, "every": cfg.autopilot.research_every, "empty_streak": 0, "runs": 0},
        "decay_streak": {},
        "risk": {"scale": 1.0},
        "risk_history": [],
        "champions": [],
        "paper": {"last_signal_date": None, "pending": {}, "last_weights": {}},
        "events": [],
    }


@dataclass
class PipelineContext:
    cfg: RunConfig
    kb: KnowledgeBase
    feed: Feed
    state: dict
    state_dir: Path
    llm_client: Any = None
    panel: MarketPanel | None = None
    cycle: int = 0
    info: dict = field(default_factory=dict)  # per-cycle scratchpad for the summary
    alerts: Any = None  # Alerter: notifies a person of important events
    audit: Any = None  # AuditLog: tamper-evident record of orders, P&L, deployments and events
    execution: Any = None  # ExecutionTracker: fills from the OMS, reconciliation, measured costs
    broker: Any = None  # SimulatedBroker (demo and tests only)
    signing_key: Any = None  # bytes: signs order manifests and the audit log

    # ---- champion helpers -------------------------------------------------
    def champion(self) -> dict | None:
        ch = self.state["champions"]
        return ch[-1] if ch and ch[-1].get("spec") else None

    def version(self) -> int:
        ch = self.state["champions"]
        return ch[-1]["version"] if ch else 0

    def champion_at(self, date: str) -> dict | None:
        best = None
        for c in self.state["champions"]:
            if c["deployed_at"] <= date:
                best = c
        return best if best and best.get("spec") else None

    def scale_at(self, date: str) -> float:
        s = 1.0
        for d, v in self.state["risk_history"]:
            if d <= date:
                s = float(v)
        return s

    @property
    def last_date(self) -> str:
        return str(self.panel.dates[-1])

    def event(self, kind: str, **kw) -> None:
        ev = {"cycle": self.cycle, "date": self.last_date if self.panel is not None else None, "kind": kind, **kw}
        self.state["events"] = (self.state["events"] + [ev])[-500:]
        if self.audit is not None:
            self.audit.append("event", ev)
        if self.alerts is not None:
            self.alerts.notify(kind, ev)


class PipelineAgent:
    name = "pipeline_agent"

    def __init__(self, bus: MessageBus, pctx: PipelineContext):
        self.bus = bus
        self.p = pctx
        self.log = logging.getLogger(f"alphaswarm.{self.name}")

    def subscribe(self, topic: str, fn) -> None:
        self.bus.subscribe(topic, fn, name=f"{self.name}.{fn.__name__}")

    def publish(self, topic: str, payload: dict | None = None) -> Message:
        return self.bus.publish(topic, self.name, payload or {})


def _generic_stack(cfg: RunConfig, panel: MarketPanel, spec_d: dict | None):
    """Universe / evaluator / backtester using a spec's settings, else the config's."""
    ucfg = UniverseConfig(**spec_d["universe"]) if spec_d and spec_d.get("universe") else cfg.universe
    bcfg = BacktestConfig(**spec_d["backtest"]) if spec_d and spec_d.get("backtest") else cfg.backtest
    uni = build_universe(panel, ucfg)
    ectx = EvalContext(universe=uni, groups=panel.groups, min_assets=bcfg.min_assets)
    return uni, Evaluator(panel.fields, ectx), Backtester(panel.forward_returns(bcfg.delay), uni, ectx, bcfg,
                                                        dates=panel.dates)


def read_track_record(state_dir: Path) -> list[dict]:
    path = Path(state_dir) / "track_record.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("gross", "cost", "net", "turnover", "exposure", "scale"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
        for k in ("n_long", "n_short", "version"):
            r[k] = int(float(r[k])) if r.get(k) not in (None, "") else 0
    return rows


def live_stats(rows: list[dict]) -> dict:
    net = np.array([r["net"] for r in rows], dtype=float)
    if not net.size:
        return {"days": 0}
    st = summarize_returns(net)
    eq = np.cumprod(1.0 + np.nan_to_num(net))
    st["current_drawdown"] = float(eq[-1] / np.max(np.concatenate([[1.0], eq])) - 1.0)
    st["total_return"] = float(eq[-1] - 1.0)
    st["total_cost"] = float(np.nansum([r["cost"] for r in rows]))
    st["days"] = int(net.size)
    st["sharpe_63d"] = sharpe(net[-63:]) if net.size >= 20 else float("nan")
    return st


# =============================================================================
# 1. Data
# =============================================================================


class DataAgent(PipelineAgent):
    name = "data"

    def __init__(self, bus, pctx):
        super().__init__(bus, pctx)
        self.subscribe(PTopics.CYCLE_START, self.on_cycle_start)

    def on_cycle_start(self, msg) -> None:
        p = self.p
        try:
            panel = p.feed.latest()
        except FeedExhausted:
            p.info["status"] = "exhausted"
            self.publish(PTopics.DATA_EXHAUSTED, {})
            return
        panel, dropped = self._drop_incomplete_bar(panel)
        last = str(panel.dates[-1])
        prev = p.state.get("last_data_date")
        if prev is not None and last <= prev:
            p.info["status"] = "stale"
            self.publish(PTopics.DATA_STALE, {"last_date": last, "previous": prev})
            return
        new_days = int((panel.dates > np.datetime64(prev).astype(panel.dates.dtype)).sum()) if prev else panel.T
        p.panel = panel
        p.state["last_data_date"] = last
        p.info.update({"status": "ok", "data_date": last, "new_days": new_days})
        self.publish(
            PTopics.DATA_UPDATED,
            {"last_date": last, "first_date": str(panel.dates[0]), "n_dates": panel.T, "n_assets": panel.N,
             "new_days": new_days, "dropped_incomplete_bar": dropped,
             "quality": {k: v for k, v in panel.quality.items() if k != "synthetic"}},
        )

    @staticmethod
    def _drop_incomplete_bar(panel: MarketPanel) -> tuple[MarketPanel, bool]:
        """Never trade on a half-delivered latest bar (vendor still publishing)."""
        if panel.T < 25:
            return panel, False
        cover = np.isfinite(panel.close).sum(axis=1)
        typical = float(np.median(cover[-21:-1]))
        if typical > 0 and cover[-1] < 0.5 * typical:
            log.warning("latest bar %s covers %d of ~%d names: treating it as incomplete",
                        panel.dates[-1], cover[-1], typical)
            return panel.slice(0, panel.T - 1), True
        return panel, False


# =============================================================================
# 2. Monitoring (factor health + live risk)
# =============================================================================


class MonitorAgent(PipelineAgent):
    name = "monitor"

    def __init__(self, bus, pctx):
        super().__init__(bus, pctx)
        self.subscribe(PTopics.DATA_UPDATED, self.on_data)

    def on_data(self, msg) -> None:
        p, ap = self.p, self.p.cfg.autopilot
        triggers: list[str] = []
        retired: list[dict] = []
        health = []
        lib = p.kb.active_factors()
        champ = p.champion()
        if lib:
            _, ev, bt = _generic_stack(p.cfg, p.panel, champ["spec"] if champ else None)
            df = health_table(lib, p.panel, ev, bt, window=ap.health_window, broken_sharpe=ap.broken_sharpe)
            streak = p.state["decay_streak"]
            for row in df.to_dict("records"):
                key, status = row["key"], row["status"]
                health.append({k: row.get(k) for k in ("expr", "sharpe_recent", "sharpe_full", "status")})
                if status == "decaying":
                    streak[key] = streak.get(key, 0) + 1
                else:
                    streak.pop(key, None)
                reason = None
                if status == "broken":
                    reason = f"live broken: recent Sharpe {row['sharpe_recent']:.2f} over {ap.health_window}d"
                elif streak.get(key, 0) >= ap.decay_patience:
                    reason = (f"live decay: recent Sharpe significantly below expectation for "
                              f"{streak[key]} consecutive cycles")
                elif status == "error":
                    reason = f"live error: {row.get('error')}"
                if reason:
                    p.kb.retire(key, reason)
                    streak.pop(key, None)
                    retired.append({"key": key, "expr": row["expr"], "reason": reason})
                    p.event("retired", expr=row["expr"], reason=reason)
                    self.publish(PTopics.FACTOR_RETIRED, retired[-1])
        if retired:
            triggers.append("factor_retired")

        # live risk on the paper book
        rows = read_track_record(p.state_dir)
        stats = live_stats(rows)
        risk = p.state["risk"]
        dd = stats.get("current_drawdown", 0.0) if rows else 0.0
        if rows and dd < -ap.max_drawdown and risk["scale"] >= 1.0:
            risk["scale"] = ap.derisk_scale
            p.state["risk_history"].append([p.last_date, ap.derisk_scale])
            triggers.append("risk_breach")
            p.event("derisk", drawdown=dd, scale=ap.derisk_scale)
            self.publish(PTopics.RISK_UPDATE, {"scale": ap.derisk_scale, "drawdown": dd, "action": "de-risk"})
        elif risk["scale"] < 1.0 and dd > -ap.max_drawdown / 2:
            risk["scale"] = 1.0
            p.state["risk_history"].append([p.last_date, 1.0])
            p.event("rerisk", drawdown=dd, scale=1.0)
            self.publish(PTopics.RISK_UPDATE, {"scale": 1.0, "drawdown": dd, "action": "restore"})

        p.info.update({"retired": len(retired), "drawdown": dd, "scale": risk["scale"]})
        self.publish(
            PTopics.MONITOR_REPORT,
            {"health": health, "retired": retired, "triggers": triggers, "drawdown": dd, "scale": risk["scale"],
             "live_sharpe": stats.get("sharpe"), "live_days": stats.get("days", 0)},
        )


# =============================================================================
# 3. Research direction
# =============================================================================


class ResearchDirector(PipelineAgent):
    name = "research_director"

    def __init__(self, bus, pctx):
        super().__init__(bus, pctx)
        self.subscribe(PTopics.MONITOR_REPORT, self.on_monitor)

    def due(self) -> tuple[list[str], int]:
        p, ap = self.p, self.p.cfg.autopilot
        r = p.state["research"]
        since = math.inf if r["last_cycle"] is None else p.cycle - r["last_cycle"]
        triggers = []
        n_lib = len(p.kb.active_factors())
        if p.champion() is None and n_lib == 0 and r["runs"] == 0:
            triggers.append("bootstrap")
        elif p.champion() is None and since >= max(1, r["every"] // 2):
            triggers.append("no_portfolio")
        if n_lib < ap.target_library and since >= max(1, r["every"] // 2) and "bootstrap" not in triggers:
            triggers.append("library_thin")
        if since >= r["every"]:
            triggers.append("scheduled")
        next_due = 0 if since == math.inf else max(0, int(r["every"] - since))
        return triggers, next_due

    def on_monitor(self, msg) -> None:
        p, ap = self.p, self.p.cfg.autopilot
        triggers, next_due = self.due()
        triggers = list(dict.fromkeys(msg.payload.get("triggers", []) + triggers))
        if not triggers:
            p.info["research"] = None
            self.publish(PTopics.RESEARCH_SKIPPED, {"next_due_in_cycles": next_due})
            return
        rounds = ap.bootstrap_rounds if "bootstrap" in triggers else ap.research_rounds
        try:
            result = self.research(rounds)
        except Exception as exc:  # research must never take down trading
            log.exception("research failed")
            p.info["research"] = {"triggers": triggers, "error": str(exc)}
            p.event("research_failed", error=str(exc))
            self.publish(PTopics.RESEARCH_FAILED, {"triggers": triggers, "error": f"{type(exc).__name__}: {exc}"})
            return
        r = p.state["research"]
        r["last_cycle"], r["runs"] = p.cycle, r["runs"] + 1
        urgent = {"bootstrap", "factor_retired", "risk_breach"}
        if result["accepted"] == 0 and not set(triggers) & urgent:
            r["empty_streak"] += 1
            r["every"] = min(ap.max_research_every, r["every"] * 2)  # nothing new: back off
        else:
            r["empty_streak"] = 0
            r["every"] = ap.research_every
        p.info["research"] = {"triggers": triggers, "rounds": rounds, "accepted": result["accepted"],
                              "challenger_test_sharpe": (result["challenger"] or {}).get("test", {}).get("sharpe")}
        p.event("research", triggers=triggers, rounds=rounds, accepted=result["accepted"],
                library=result["library_size"], challenger_test_sharpe=p.info["research"]["challenger_test_sharpe"],
                champion_test_sharpe=(result["champion_test"] or {}).get("sharpe"))
        self.publish(PTopics.RESEARCH_COMPLETED, {"triggers": triggers, "rounds": rounds, **result})

    def research(self, rounds: int) -> dict:
        from ..orchestrator import Swarm
        from ..report import write_report

        p = self.p
        swarm = Swarm(p.cfg, panel=p.panel, kb=p.kb, deploy=False, llm_client=p.llm_client)
        try:
            hist = swarm.run(rounds=rounds)
            compare = {}
            champ = p.champion()
            if champ:
                first = int(np.searchsorted(p.panel.dates, np.datetime64(champ["deployed_at"]).astype(p.panel.dates.dtype),
                                            side="right"))
                compare["champion"] = (PortfolioSpec.from_dict(champ["spec"]), first)
            holdout = swarm.evaluate_holdout(compare)
            out_dir = p.state_dir / "research" / f"cycle_{p.cycle:04d}"
            write_report(swarm, holdout, out_dir)
            challenger = None
            if swarm.final_spec is not None and holdout.get("portfolio"):
                challenger = {"spec": swarm.spec_record(swarm.final_spec),
                              "test": holdout["portfolio"]["test"], "validation": holdout["portfolio"]["validation"]}
        finally:
            swarm.release()  # long-running process: free the research swarm's memory right away
            del swarm
            gc.collect()
        return {
            "accepted": int(sum(h["accepted"] for h in hist)),
            "library_size": len(p.kb.active_factors()),
            "challenger": challenger,
            "champion_test": holdout["compare"].get("champion"),
            "report": str(out_dir / "report.md"),
        }


# =============================================================================
# 4. Deployment (champion / challenger)
# =============================================================================


def decide_deployment(champ: dict | None, challenger: dict | None, champion_test: dict | None,
                      active_exprs: set[str], ap) -> tuple[str, dict | None, str, dict]:
    """Champion/challenger rule shared by the autopilot and the real-time engine.

    Returns ``(action, spec, reason, extra)`` with action one of ``promoted``,
    ``kept``, ``pruned``, ``halted`` or ``none``.
    """
    chal_sr = (challenger or {}).get("test", {}).get("sharpe")
    chal_ok = challenger is not None and chal_sr is not None and np.isfinite(chal_sr) and chal_sr >= ap.min_deploy_sharpe
    champ_sr = (champion_test or {}).get("sharpe")
    stale = [f for f in champ["spec"]["factors"] if f not in active_exprs] if champ else []
    if chal_ok and (champ is None or stale):
        why = "first portfolio" if champ is None else f"champion has retired factors {stale}"
        return "promoted", challenger["spec"], why, {"test_sharpe": chal_sr}
    if chal_ok and (champ_sr is None or not np.isfinite(champ_sr) or chal_sr >= champ_sr - ap.switch_tolerance):
        same = champ is not None and sorted(champ["spec"]["factors"]) == sorted(challenger["spec"]["factors"])
        why = (f"{'refit on newer data' if same else 'new factor set'}: challenger holdout Sharpe {chal_sr:.2f} vs "
               f"champion {'n/a' if champ_sr is None else f'{champ_sr:.2f}'}")
        return "promoted", challenger["spec"], why, {"test_sharpe": chal_sr}
    why = ("challenger below deployment bar" if not chal_ok
           else f"challenger {chal_sr:.2f} trails champion {champ_sr:.2f} by more than tolerance")
    return prune_or_keep(champ, active_exprs, why)


def prune_or_keep(champ: dict | None, active_exprs: set[str], why: str) -> tuple[str, dict | None, str, dict]:
    if not champ:
        return "none", None, why, {}
    stale = [f for f in champ["spec"]["factors"] if f not in active_exprs]
    if not stale:
        return "kept", champ["spec"], why, {}
    spec = dict(champ["spec"])
    keep = [(f, w) for f, w in zip(spec["factors"], spec["weights"]) if f not in stale]
    if not keep:
        return "halted", None, "all factors retired: flat until research finds replacements", {}
    tot = sum(w for _, w in keep) or 1.0
    spec["factors"] = [f for f, _ in keep]
    spec["weights"] = [w / tot for _, w in keep]
    return "pruned", spec, f"removed retired factor(s): {stale}", {}


class DeploymentAgent(PipelineAgent):
    name = "deployment"
    _TOPIC = {"promoted": PTopics.PORTFOLIO_PROMOTED, "pruned": PTopics.PORTFOLIO_PRUNED,
              "halted": PTopics.PORTFOLIO_HALTED}

    def __init__(self, bus, pctx):
        super().__init__(bus, pctx)
        self.subscribe(PTopics.RESEARCH_COMPLETED, self.on_research)
        self.subscribe(PTopics.RESEARCH_SKIPPED, self.on_no_research)
        self.subscribe(PTopics.RESEARCH_FAILED, self.on_no_research)

    def _active(self) -> set[str]:
        return {r.expr for r in self.p.kb.active_factors()}

    def _apply(self, action: str, spec: dict | None, reason: str, extra: dict) -> str:
        p = self.p
        if action in self._TOPIC:
            version = p.version() + 1
            p.state["champions"].append({"version": version, "deployed_at": p.last_date, "spec": spec,
                                         "reason": reason, **extra})
            if p.audit is not None:
                p.audit.append("deploy", {"version": version, "action": action, "deployed_at": p.last_date,
                                          "spec_sha256": spec_digest(spec), "spec": spec})
            p.kb.portfolio_spec = spec
            p.event(action, version=version, reason=reason, **extra)
            self.publish(self._TOPIC[action], {"version": version, "reason": reason,
                                               "factors": spec["factors"] if spec else [], **extra})
        elif action == "kept":
            self.publish(PTopics.PORTFOLIO_KEPT, {"version": p.version(), "reason": reason})
        return action

    def on_no_research(self, msg) -> None:
        decision = self._apply(*prune_or_keep(self.p.champion(), self._active(), "no research this cycle"))
        self.p.info["deployment"] = decision
        self.publish(PTopics.DEPLOYMENT_READY, {"decision": decision, "version": self.p.version()})

    def on_research(self, msg) -> None:
        decision = self._apply(*decide_deployment(self.p.champion(), msg.payload.get("challenger"),
                                                  msg.payload.get("champion_test"), self._active(),
                                                  self.p.cfg.autopilot))
        self.p.info["deployment"] = decision
        self.publish(PTopics.DEPLOYMENT_READY, {"decision": decision, "version": self.p.version()})


# =============================================================================
# 5. Execution (orders + paper trading)
# =============================================================================


class ExecutionAgent(PipelineAgent):
    name = "execution"

    def __init__(self, bus, pctx):
        super().__init__(bus, pctx)
        self.subscribe(PTopics.DEPLOYMENT_READY, self.on_ready)

    def on_ready(self, msg) -> None:
        p = self.p
        panel = p.panel
        paper = p.state["paper"]
        dates = [str(d) for d in panel.dates]
        last_sig = paper["last_signal_date"]
        new_idx = [i for i, d in enumerate(dates) if last_sig is None or d > last_sig]
        if last_sig is None:
            new_idx = new_idx[-1:]  # start trading from today; never backfill
        # targets for every new signal date, each with the champion in force on that date
        by_version: dict[int, list[int]] = {}
        for i in new_idx:
            ch = p.champion_at(dates[i])
            if ch is not None:
                by_version.setdefault(ch["version"], []).append(i)
        targets: dict[int, tuple] = {}  # date index -> (version, target row, signal, universe, scale)
        failed: set[int] = set()
        for version, idxs in by_version.items():
            ch = next(c for c in p.state["champions"] if c["version"] == version)
            try:
                spec, bcfg, uni, ev, bt = build_stack(ch["spec"], panel)
                sig, w = spec_weights(spec, ev, bt, drift=False)
            except Exception as exc:
                log.error("cannot compute targets for version %s: %s", version, exc)
                p.event("execution_error", version=version, error=str(exc))
                failed.update(idxs)
                continue
            for i in idxs:
                scale = p.scale_at(dates[i])
                rebal_i = (
                    bcfg.rebalance == "daily"
                    or is_rebalance_bar(panel.dates[i - 1] if i > 0 else None, panel.dates[i], bcfg.rebalance)
                )
                targets[i] = (version, w[i] * scale, sig[i], uni[i], scale, rebal_i, bcfg.rebalance)
        # execution feedback first: fills for the previous orders, then reconcile against them
        ex = p.execution
        if ex is not None and (ex.pending() or ex.st["fills"]):
            if ex.pending():
                prev = read_targets(p.state_dir / "outbox")[0] or {}
                ex.ingest(history_ref_price(panel.dates, panel.close, {a: j for j, a in enumerate(panel.assets)}),
                          default_as_of=prev.get("as_of"))
            ex.reconcile(p.state_dir / "outbox")
            p.cfg.backtest.cost_bps = ex.cost_bps()  # measured cost for research and the paper book, if learning
        # pre-trade controls, date by date: each day's trades start from the previous day's sent book
        kill = kill_status(p.state_dir)
        lim = p.cfg.limits
        vol = panel.fields.get("volume")
        held = self._last_sent(panel)
        last_ver = paper.get("last_version")
        last_scale = paper.get("last_scale")
        latest = None
        for i in new_idx:
            if i in failed:  # targets unknown: hold the book rather than guess
                version, row, sig_i, uni_i, scale = p.version(), held.copy(), None, None, p.scale_at(dates[i])
                rebal_i, rebal_mode = False, p.cfg.backtest.rebalance
            else:  # flat if no champion was in force
                version, row, sig_i, uni_i, scale, rebal_i, rebal_mode = targets.get(
                    i, (p.version(), np.zeros(panel.N), None, None, p.scale_at(dates[i]), True, p.cfg.backtest.rebalance)
                )
            forced = kill is not None or (last_ver is not None and version != last_ver) or (
                last_scale is not None and abs(scale - float(last_scale)) > 1e-12
            )
            do_trade = rebal_i or forced
            if do_trade:
                adv = None
                if kill is None and lim.max_participation > 0 and vol is not None:
                    adv = trailing_adv(panel.close[: i + 1], vol[: i + 1], lim.adv_window)
                sent, pre = apply_limits(row, held, lim, p.cfg.autopilot.capital, adv, kill)
            else:
                sent, pre = held.copy(), {"status": "ok", "binding": []}
            if rebal_mode == "daily":
                paper["pending"][dates[i]] = {a: float(x) for a, x in zip(panel.assets, sent) if x != 0}
            else:
                paper["pending"][dates[i]] = {
                    "w": {a: float(x) for a, x in zip(panel.assets, sent) if x != 0},
                    "rebalanced": bool(do_trade),
                    "rebalance": rebal_mode,
                }
            if i == panel.T - 1:
                latest = (version, sent, sig_i, uni_i, scale, held.copy(), pre, do_trade)
            held = sent
            if do_trade:
                last_ver, last_scale = version, scale
        if new_idx:
            paper["last_signal_date"] = dates[new_idx[-1]]
            paper["last_sent"] = {a: float(x) for a, x in zip(panel.assets, held) if x != 0}
            paper["last_version"] = last_ver
            paper["last_scale"] = last_scale
        if kill and not p.state.get("kill"):
            p.event("kill_switch", action=kill["action"], reason=kill["reason"])
        elif not kill and p.state.get("kill"):
            p.event("kill_switch_released")
        p.state["kill"] = kill
        realized = self._realize(panel, dates)
        orders = None
        # write orders whenever we traded and there is something to hold, or the OMS still holds the last orders
        # (catching up several days, the paper book can be flat already while the OMS is not)
        if latest is not None and latest[7] and (latest[1].any() or latest[5].any() or self._oms_gross() > 0):
            orders = self._write_orders(panel, latest[:7])
            if p.broker is not None:
                p.broker.on_orders()  # simulated OMS: fills arrive for the next cycle
        rows = read_track_record(p.state_dir)
        stats = live_stats(rows)
        p.info.update({"orders": orders, "realized_days": len(realized), "live_sharpe": stats.get("sharpe"),
                       "live_days": stats.get("days", 0)})
        if orders:
            self.publish(PTopics.ORDERS_GENERATED, orders)
        self.publish(PTopics.PNL_UPDATED, {"new_days": len(realized), "live": stats})

    def _realize(self, panel: MarketPanel, dates: list[str]) -> list[dict]:
        """Book P&L for signal dates whose execution and holding day are now known."""
        p = self.p
        paper = p.state["paper"]
        delay = p.cfg.backtest.delay
        cost_bps = p.cfg.backtest.cost_bps
        pos = {d: i for i, d in enumerate(dates)}
        ret = panel.returns()
        asset_idx = {a: j for j, a in enumerate(panel.assets)}
        out = []
        for d in sorted(paper["pending"]):
            i = pos.get(d)
            if i is None:  # fell out of the look-back window: cannot be valued any more
                del paper["pending"][d]
                continue
            k = i + 1 + delay
            if k > panel.T - 1:
                break
            entry = paper["pending"].pop(d)
            if isinstance(entry, dict) and "rebalanced" in entry and "w" in entry:
                w_target = entry["w"]
                rebalanced = bool(entry["rebalanced"])
                rebal_mode = entry.get("rebalance", p.cfg.backtest.rebalance)
            else:
                w_target = entry
                rebalanced = True
                rebal_mode = "daily"
            prev = paper["last_weights"]
            if rebalanced:
                w = w_target
                names = set(w) | set(prev)
                turnover = sum(abs(w.get(a, 0.0) - prev.get(a, 0.0)) for a in names)
            else:
                w = prev
                turnover = 0.0
            if not w and not prev:
                continue  # not invested and nothing to unwind: not a trading day for the book
            r = ret[k]
            gross = sum(x * (r[asset_idx[a]] if a in asset_idx and np.isfinite(r[asset_idx[a]]) else 0.0)
                        for a, x in w.items())
            short = sum(-x for x in w.values() if x < 0)
            cost = turnover * cost_bps / 1e4 + short * borrow_per_bar(p.cfg.backtest)
            ch = p.champion_at(d)
            out.append({
                "signal_date": d, "realized_date": dates[k], "gross": gross, "cost": cost, "net": gross - cost,
                "turnover": turnover, "exposure": sum(abs(x) for x in w.values()),
                "n_long": sum(x > 0 for x in w.values()), "n_short": sum(x < 0 for x in w.values()),
                "version": ch["version"] if ch else 0, "scale": p.scale_at(d),
            })
            if rebal_mode != "daily" or not rebalanced:
                w_vec = np.array([float(w.get(a, 0.0)) for a in panel.assets], dtype=np.float64)
                drifted = drift_step(w_vec, r)
                paper["last_weights"] = {a: float(x) for a, x in zip(panel.assets, drifted) if x != 0.0}
            else:
                paper["last_weights"] = w
        if out:
            path = p.state_dir / "track_record.csv"
            new = not path.exists()
            with open(path, "a", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=TRACK_FIELDS)
                if new:
                    wr.writeheader()
                for row in out:
                    text = format_track_row(row)
                    wr.writerow(text)
                    if p.audit is not None:
                        p.audit.append("pnl", text)
        return out

    def _oms_gross(self) -> float:
        """Gross of the last orders written to the outbox (what the OMS was last told to hold)."""
        g = self.p.state["paper"].get("orders_gross")
        if g is None:  # older state: read the manifest
            try:
                g = json.loads((self.p.state_dir / "outbox" / "latest_orders.json").read_text()).get("gross", 0.0)
            except (OSError, ValueError):
                g = 0.0
        return float(g or 0.0)

    def _last_sent(self, panel: MarketPanel) -> np.ndarray:
        """Weights last sent to the OMS (older state: the latest pending or realised book)."""
        paper = self.p.state["paper"]
        last = paper.get("last_sent")
        if last is None:
            pend = paper["pending"]
            if pend:
                top = pend[max(pend)]
                last = top["w"] if isinstance(top, dict) and "rebalanced" in top and "w" in top else top
            else:
                last = paper["last_weights"] or {}
        return np.array([float(last.get(a, 0.0)) for a in panel.assets])

    def _write_orders(self, panel: MarketPanel, latest) -> dict:
        import pandas as pd

        p = self.p
        version, row, sig, uni, scale, prev_row, pre = latest
        cap = p.cfg.autopilot.capital
        if sig is None:
            sig = np.full(panel.N, np.nan)
        if uni is None:
            uni = np.zeros(panel.N, dtype=bool)
        close = panel.close[-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            shares = np.where(np.isfinite(close) & (close > 0), np.round(cap * row / close), 0.0)
        df = pd.DataFrame({"ticker": panel.assets, "weight": row, "target_value": cap * row, "last_close": close,
                           "target_shares": shares, "trade_weight": row - prev_row, "score": sig, "tradable": uni})
        df = df[(df["weight"] != 0) | (df["trade_weight"] != 0)].sort_values("weight", ascending=False)
        out = p.state_dir / "outbox"
        out.mkdir(parents=True, exist_ok=True)
        date = p.last_date
        dated = f"targets_{fsutil.safe_filename(date)}.csv"  # intraday timestamps contain ':'
        df.to_csv(out / dated, index=False)
        tmp = out / ".latest_targets.csv.tmp"
        df.to_csv(tmp, index=False)
        fsutil.replace(tmp, out / "latest_targets.csv")  # an OMS never reads a half-written file
        manifest = {
            "as_of": date,
            "execute": "next close" if p.cfg.backtest.delay >= 1 else "this close",
            "portfolio_version": version,
            "risk_scale": scale,
            "capital": cap,
            "gross": float(np.abs(row).sum()),
            "net": float(row.sum()),
            "n_long": int((row > 0).sum()),
            "n_short": int((row < 0).sum()),
            "turnover_vs_held": float(np.abs(row - prev_row).sum()),
            "file": dated,
            "pretrade": {"status": pre["status"], "binding": pre["binding"]},
        }
        seq = int(p.state.get("orders_seq", 0)) + 1
        manifest = seal_manifest(manifest, out / "latest_targets.csv", p.signing_key, seq)
        atomic_write_json(out / "latest_orders.json", manifest)
        p.state["orders_seq"] = seq
        p.state["paper"]["orders_gross"] = manifest["gross"]
        if p.audit is not None:
            p.audit.append("orders", {k: manifest.get(k) for k in _AUDITED_ORDER_KEYS})
        return manifest


def _json_safe(o):
    return json.loads(json.dumps(o, default=str))

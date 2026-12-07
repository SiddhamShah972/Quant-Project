"""Wires data, shared memory and agents together and runs research rounds.

Information barrier
-------------------
The search loop only ever receives the *search panel* (train + validation
rows). The final test segment is physically cut off and evaluated once, at
the end, by :meth:`Swarm.evaluate_holdout`. Each holdout evaluation is
counted in the knowledge base so repeated peeking is visible in reports.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .agents.base import Policy, SwarmContext
from .agents.critic import CriticAgent
from .agents.evaluator import EvaluatorAgent
from .agents.llm_researcher import LLMResearchAgent
from .agents.meta import MetaAgent
from .agents.portfolio import PortfolioAgent
from .agents.researcher import ResearchAgent
from .analytics.attribution import attribute, capacity_curve, ic_decay, style_returns
from .analytics.backtest import (
    Backtester,
    FactorRun,
    benchmark_run,
    borrow_cost,
    drift_weights,
    long_only_factor_run,
    make_segments,
)
from .analytics.metrics import rowwise_corr, set_periods_per_year
from .analytics.portfolio import PortfolioSpec, book_weights, factor_signal, portfolio_run
from .bus import MessageBus, Topics
from .config import DataConfig, RunConfig
from .data.loaders import load_table, load_yfinance
from .data.panel import MarketPanel, build_universe
from .data.synthetic import generate_market
from .expr.evaluator import Evaluator
from .expr.nodes import parse
from .expr.ops import EvalContext, cs_rank, get_backend, set_backend
from .memory import KnowledgeBase, ResultStore

log = logging.getLogger("alphaswarm")

__all__ = ["Swarm", "load_panel"]


def _select_cpu_backend(choice: str) -> None:
    from .expr import kernels

    if choice == "numpy" or (choice == "auto" and not kernels.HAVE_NUMBA):
        set_backend("numpy")
    else:
        set_backend("numba")  # raises with a clear message if numba is missing and was requested


def load_panel(dcfg: DataConfig) -> MarketPanel:
    src = dcfg.source.lower()
    if src == "synthetic":
        return generate_market(dcfg.synthetic)
    if src in ("csv", "parquet", "table", "file"):
        if not dcfg.path:
            raise ValueError("data.path is required for file sources")
        return load_table(dcfg.path, sector_map_path=dcfg.sector_map, max_abs_return=dcfg.max_abs_return)
    if src == "yfinance":
        if not dcfg.tickers or not dcfg.start:
            raise ValueError("data.tickers and data.start are required for yfinance")
        return load_yfinance(dcfg.tickers, dcfg.start, dcfg.end)
    raise ValueError(f"unknown data source {dcfg.source!r}")


def _eval_stack(panel: MarketPanel, cfg: RunConfig, cache_bytes: int):
    uni = build_universe(panel, cfg.universe)
    ectx = EvalContext(universe=uni, groups=panel.groups, min_assets=cfg.backtest.min_assets)
    ev = Evaluator(panel.fields, ectx, cache_bytes=cache_bytes)
    bt = Backtester(panel.forward_returns(cfg.backtest.delay), uni, ectx, cfg.backtest, dates=panel.dates)
    return uni, ectx, ev, bt


class Swarm:
    def __init__(
        self,
        cfg: RunConfig,
        panel: MarketPanel | None = None,
        llm_client=None,
        kb: KnowledgeBase | None = None,
        deploy: bool = True,
    ):
        """``deploy=False`` leaves the saved (champion) portfolio untouched; the
        autopilot's deployment agent decides whether the new one replaces it."""
        self.cfg = cfg.validate()
        self.deploy = deploy
        set_periods_per_year(cfg.backtest.bars_per_year)
        _select_cpu_backend(cfg.compute.cpu)
        self.full_panel = panel if panel is not None else load_panel(cfg.data)
        self.state_dir = Path(cfg.state_dir)
        self.kb = kb if kb is not None else KnowledgeBase(self.state_dir)
        fp = self.full_panel.fingerprint()
        prev = self.kb.meta.get("fingerprint")
        self.data_changed = prev is not None and prev != fp
        if self.data_changed:
            log.info("data differs from the previous run in %s: library will be re-validated", self.state_dir)
        self.kb.meta["fingerprint"] = fp

        self.segments = make_segments(self.full_panel.T, cfg.split, cfg.backtest.delay, cfg.backtest.rebalance)
        search = self.full_panel.slice(0, self.segments.search_end)
        cache = cfg.cache_mb * 2**20
        uni, ectx, ev, bt = _eval_stack(search, cfg, cache // 4)
        # screening stack: training rows + the 1 + delay rows their forward returns need
        screen_end = min(self.segments.train.stop + 1 + cfg.backtest.delay, search.T)
        screen = search.slice(0, screen_end)
        s_ctx = EvalContext(universe=uni[:screen_end], groups=search.groups, min_assets=cfg.backtest.min_assets)
        s_ev = Evaluator(screen.fields, s_ctx, cache_bytes=cache - cache // 4)
        s_bt = Backtester(screen.forward_returns(cfg.backtest.delay), uni[:screen_end], s_ctx, cfg.backtest,
                          dates=screen.dates)
        if uni[self.segments.train].sum(axis=1).mean() < cfg.backtest.min_assets:
            raise ValueError(
                "fewer tradable names per day than backtest.min_assets: relax the universe filters or add assets"
            )
        scfg = cfg.search
        policy = Policy(
            batch_size=scfg.batch_size,
            complexity_penalty=scfg.complexity_penalty,
            novelty_penalty=scfg.novelty_penalty,
            submit_threshold=scfg.submit_threshold,
            max_submissions=scfg.max_submissions_per_round,
            max_depth=scfg.max_depth,
            llm_share=0.25 if cfg.llm.enabled else 0.0,
        )
        self.compute = {"cpu": get_backend(), "gpu": False, "gpu_reason": "not requested"}
        s_ev, s_bt = self._maybe_gpu(screen, uni[:screen_end], s_ctx, s_ev, s_bt)
        self.run_id = time.strftime("%Y%m%d-%H%M%S")
        self.bus = MessageBus(self.state_dir / "messages.jsonl")
        self.ctx = SwarmContext(
            cfg=cfg, panel=search, segments=self.segments, universe=uni, evaluator=ev, backtester=bt,
            store=ResultStore(self.segments, materializer=self._materialize), kb=self.kb, policy=policy,
            run_id=self.run_id, rng=np.random.default_rng(scfg.seed + len(self.kb.meta.get("runs", []))),
            screen_evaluator=s_ev, screen_backtester=s_bt,
        )
        c = self.ctx
        self.researcher = ResearchAgent(self.bus, c)
        self.evaluator = EvaluatorAgent(self.bus, c)
        self.critic = CriticAgent(self.bus, c)
        self.portfolio = PortfolioAgent(self.bus, c)
        self.meta = MetaAgent(self.bus, c)
        self.llm = LLMResearchAgent(self.bus, c, client=llm_client) if cfg.llm.enabled else None
        self.agents = [a for a in (self.researcher, self.evaluator, self.critic, self.portfolio, self.meta, self.llm) if a]
        for a in self.agents:
            if a.name in self.kb.agent_state:
                try:
                    a.load_state(self.kb.agent_state[a.name])
                except Exception as exc:  # corrupt or outdated state must not block a run
                    log.warning("could not restore state for %s: %s", a.name, exc)
        self.researcher.grammar.limits.max_depth = policy.max_depth
        self.researcher.learn_from_retirements(self.kb)
        self.round_offset = int(self.kb.meta.get("rounds_total", 0))
        self.history: list[dict] = []
        self.final_spec: PortfolioSpec | None = None

        self.bus.publish(
            Topics.DATA_REPORT,
            "orchestrator",
            {
                "quality": {k: v for k, v in self.full_panel.quality.items() if k != "synthetic"},
                "segments": self.segments.as_dict(self.full_panel.dates),
                "avg_tradable_names": float(uni.sum(axis=1).mean()),
                "fields": sorted(search.fields),
                "fingerprint": fp,
                "data_changed": self.data_changed,
            },
        )
        self.retired_on_start = self.critic.revalidate_library() if self.kb.active_factors() else []
        if self.kb.active_factors():
            self.bus.publish(Topics.LIBRARY_UPDATED, "orchestrator", {"reason": "startup"})

    # ------------------------------------------------------------------
    def run(self, rounds: int | None = None, progress: Callable[[dict], None] | None = None) -> list[dict]:
        rounds = self.cfg.search.rounds if rounds is None else rounds
        try:
            for i in range(rounds):
                r = self.round_offset + i
                self.ctx.round = self.bus.round = r
                t0 = time.perf_counter()
                self.bus.publish(Topics.ROUND_START, "orchestrator", {"round": r})
                snap = self._snapshot(r, time.perf_counter() - t0)
                self.bus.publish(Topics.ROUND_COMPLETED, "orchestrator", snap)
                snap["policy"] = self.ctx.policy.as_dict()
                self.history.append(snap)
                self._checkpoint(rounds_done=i + 1)
                if progress:
                    progress(snap)
        finally:
            self.final_spec = self.portfolio.finalize()
            if self.final_spec is not None and self.deploy:
                self.kb.portfolio_spec = self.spec_record(self.final_spec)
            self.kb.meta.setdefault("runs", []).append(
                {"run_id": self.run_id, "rounds": len(self.history), "library": len(self.kb.active_factors())}
            )
            self._checkpoint(rounds_done=len(self.history), final=True)
            self.evaluator.close()
            self.bus.close()
        return self.history

    def _maybe_gpu(self, screen, uni, s_ctx, s_ev, s_bt):
        """Move hypothesis screening to the GPU only if it is available, correct and faster."""
        cc = self.cfg.compute
        if cc.gpu == "off":
            return s_ev, s_bt
        if self.cfg.backtest.rebalance != "daily":
            self.compute["gpu_reason"] = f"CPU kernels used for {self.cfg.backtest.rebalance} rebalancing"
            return s_ev, s_bt
        from .expr import gpu

        if not gpu.cuda_available():
            self.compute["gpu_reason"] = "no CUDA GPU detected"
            return s_ev, s_bt
        cells = screen.T * screen.N
        if cc.gpu == "auto" and cells < cc.gpu_min_cells:
            self.compute["gpu_reason"] = f"panel too small for the GPU to pay off ({cells:,} < {cc.gpu_min_cells:,} cells)"
            return s_ev, s_bt
        cached = self.kb.meta.get("gpu_calibration")
        dtype = np.float32 if cc.gpu_dtype == "float32" else np.float64
        try:
            g_ev = gpu.GpuEvaluator(screen.fields, s_ctx, cache_bytes=cc.gpu_cache_mb * 2**20, dtype=dtype)
            g_bt = gpu.GpuBacktester(screen.forward_returns(self.cfg.backtest.delay), uni, s_ctx, self.cfg.backtest,
                                     dtype=dtype)
        except Exception as exc:
            self.compute["gpu_reason"] = f"GPU initialisation failed: {exc}"
            return s_ev, s_bt
        if cached and cached.get("dtype") == cc.gpu_dtype and 0.5 <= cells / max(cached["cells"], 1) <= 2:
            res = cached  # reuse the calibration for similar-sized panels
        else:
            from .expr.grammar import Grammar, GrammarLimits

            g = Grammar(field_units=dict(screen.field_units), limits=GrammarLimits(), has_groups=screen.groups is not None)
            rng = np.random.default_rng(12345)
            nodes = [g.random_tree(rng) for _ in range(max(1, cc.gpu_calibration_hypotheses))]
            res = gpu.calibrate(s_ev, s_bt, g_ev, g_bt, nodes, cc.gpu_min_speedup, cc.gpu_min_agreement,
                                log=log.info)
            res.update({"cells": cells, "dtype": cc.gpu_dtype})
            self.kb.meta["gpu_calibration"] = res
        use = res["use_gpu"] or (cc.gpu == "on" and res.get("agrees", False))
        self.compute.update({"gpu": bool(use), "gpu_reason": res["reason"], "gpu_speedup": res.get("speedup")})
        return (g_ev, g_bt) if use else (s_ev, s_bt)

    def _materialize(self, key: str, expr: str):
        """Full train + validation series for a hypothesis screened on training rows only."""
        return self.ctx.backtester.run(factor_signal(self.ctx.evaluator, expr))

    def release(self) -> None:
        """Free memory now: drop caches and break agent <-> bus reference cycles.

        A long-running autopilot creates a swarm per research run. Without this,
        each discarded swarm (with its sub-expression cache) waits for Python's
        cyclic garbage collector, which may not run for a long time, so memory
        grows by hundreds of MB per research run.
        """
        self.ctx.evaluator.clear()
        if self.ctx.screen_evaluator is not None:
            self.ctx.screen_evaluator.clear()
        self.ctx.store.materializer = None
        self.ctx.store._runs.clear()
        self.ctx.store._protected.clear()
        self.bus.close()
        self.bus._subs.clear()
        self.bus._queue.clear()
        for a in self.agents:
            a.bus = None
        self.agents = []
        self.researcher = self.evaluator = self.critic = self.portfolio = self.meta = self.llm = None

    def spec_record(self, spec: PortfolioSpec) -> dict:
        """Everything needed to trade a portfolio later, independent of this run."""
        return {
            **spec.to_dict(),
            "fitted_through": str(self.full_panel.dates[self.segments.validation.stop - 1]),
            "backtest": dict(vars(self.cfg.backtest)),
            "universe": dict(vars(self.cfg.universe)),
        }

    def _snapshot(self, r: int, seconds: float) -> dict:
        cur = self.meta.cur
        pf = self.portfolio.current
        return {
            "round": r,
            "seconds": round(seconds, 2),
            "evaluated": cur["evaluated"],
            "invalid": cur["invalid"],
            "duplicates": cur["duplicates"],
            "best_fitness": max(cur["fitness"]) if cur["fitness"] else None,
            "median_fitness": float(np.median(cur["fitness"])) if cur["fitness"] else None,
            "submitted": cur["submitted"],
            "accepted": cur["accepted"],
            "rejections": dict(cur["reasons"]),
            "errors": cur["errors"],
            "library_size": len(self.kb.active_factors()),
            "portfolio_val_sharpe": pf["validation"]["sharpe"] if pf else None,
            "operator_success": self.researcher.operator_summary(),
            "trials_total": self.kb.n_trials,
            "validation_trials": self.kb.n_validation_trials,
        }

    def _checkpoint(self, rounds_done: int, final: bool = False) -> None:
        for a in self.agents:
            self.kb.agent_state[a.name] = a.state()
        if final:
            self.kb.meta["rounds_total"] = self.round_offset + rounds_done
        self.kb.save()

    # ------------------------------------------------------------------
    def evaluate_holdout(self, compare: dict[str, tuple[PortfolioSpec, int]] | None = None) -> dict:
        """One-time evaluation on the untouched test segment (counted).

        ``compare`` maps a name to ``(spec, first_row)``: other portfolios (e.g.
        the live champion) scored on the test rows from ``first_row`` onward, so
        a champion is only judged on data it had not seen when it was fitted.
        """
        full = self.full_panel
        _, ectx, ev, bt = _eval_stack(full, self.cfg, self.cfg.cache_mb * 2**20)
        seg = self.segments
        keys = ("sharpe", "sharpe_gross", "ann_return", "ann_vol", "max_drawdown", "ic", "turnover", "n_days")
        out: dict = {"factors": [], "portfolio": None, "segments": seg.as_dict(full.dates), "compare": {}}
        for name, (spec, first) in (compare or {}).items():
            try:
                run, _ = portfolio_run(ev, bt, spec)
            except Exception as exc:  # e.g. a field disappeared from the data
                out["compare"][name] = {"error": str(exc)}
                continue
            start = max(seg.test.start, int(first))
            if seg.test.stop - start < 60:
                start = seg.test.start
            out["compare"][name] = {k: run.stats(slice(start, seg.test.stop))[k] for k in keys}
        styles = style_returns(ev, bt)
        insample = slice(seg.train.start, seg.validation.stop)
        bench_all = benchmark_run(bt) if self.cfg.portfolio.long_only or self.final_spec is not None else None
        for rec in self.kb.active_factors():
            sig = factor_signal(ev, rec.expr)
            run = bt.run(sig)
            fac = {
                "expr": rec.expr,
                "origin": rec.origin,
                "dsr": rec.dsr,
                **{f"{name}": {k: run.stats(getattr(seg, name))[k] for k in keys}
                   for name in ("train", "validation", "test")},
                "styles": attribute(run.pnl_net, styles, insample),
                "decay": ic_decay(ectx, sig, np.asarray(ev.fields["returns"]), self.cfg.backtest.delay,
                                  seg.validation),
            }
            if self.cfg.portfolio.long_only:
                _, lo_active = long_only_factor_run(
                    bt, sig, top_fraction=self.cfg.portfolio.top_fraction, bench=bench_all
                )
                fac["long_only"] = {
                    **{name: {k: lo_active.stats(getattr(seg, name))[k] for k in keys}
                       for name in ("train", "validation", "test")},
                    "val_dsr": (rec.long_only or {}).get("val_active_dsr"),
                }
            out["factors"].append(fac)
        if self.final_spec is not None:
            run, w = portfolio_run(ev, bt, self.final_spec)
            b = self.cfg.backtest
            trades = None
            if bt.rebal_mask is not None:
                _, w_tgt = book_weights(ev, bt, self.final_spec, drift=False)
                _, trades, _ = drift_weights(w_tgt, bt._raw_fwd, bt.rebal_mask)
            out["portfolio"] = {
                "spec": self.final_spec.to_dict(),
                **{name: {k: run.stats(getattr(seg, name))[k] for k in keys} for name in ("train", "validation", "test")},
                "styles_test": attribute(run.pnl_net, styles, seg.test),
                "styles_insample": attribute(run.pnl_net, styles, insample),
                "capacity": capacity_curve(ev, w, run.pnl_gross, seg.test, b.cost_bps, b.impact_coef,
                                           borrow=borrow_cost(w, b), trades=trades),
                "equity": {
                    "dates": [str(d) for d in full.dates],
                    "net": [None if not np.isfinite(x) else float(x) for x in run.pnl_net],
                },
            }
            # the market: an equal-weight basket of the same universe. A long-only book earns mostly this, so
            # its skill is the active return above it (information ratio), not its own Sharpe
            bench = bench_all if bench_all is not None else benchmark_run(bt)
            active = FactorRun(pnl_gross=run.pnl_net - bench.pnl_net, cost=np.zeros_like(run.cost),
                               turnover=run.turnover, ic=run.ic, coverage=run.coverage)
            out["portfolio"]["benchmark"] = {name: {k: bench.stats(getattr(seg, name))[k] for k in keys}
                                             for name in ("train", "validation", "test")}
            out["portfolio"]["active"] = {name: {k: active.stats(getattr(seg, name))[k] for k in keys}
                                          for name in ("train", "validation", "test")}
        planted = full.quality.get("synthetic", {}).get("planted", {})
        if planted and self.kb.active_factors():
            out["planted_recovery"] = self._planted_recovery(ev, ectx, planted)
        self.kb.meta["holdout_views"] = int(self.kb.meta.get("holdout_views", 0)) + 1
        out["holdout_views"] = self.kb.meta["holdout_views"]
        self.kb.save()
        return out

    def _planted_recovery(self, ev: Evaluator, ectx: EvalContext, planted: dict) -> dict:
        res = {}
        lib = [(r.expr, cs_rank(ectx, factor_signal(ev, r.expr))) for r in self.kb.active_factors()]
        for name, expr in planted.items():
            try:
                p = cs_rank(ectx, ev.evaluate(parse(expr, ev.fields)))
            except Exception:
                continue
            best = (0.0, None)
            for e, s in lib:
                c = float(np.nanmean(rowwise_corr(p, s)))
                if abs(c) > abs(best[0]):
                    best = (c, e)
            res[name] = {"planted": expr, "best_match": best[1], "rank_corr": round(best[0], 3)}
        return res

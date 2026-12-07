"""Evaluation agent: turns hypotheses into training-period evidence.

Publishes only *training* statistics. Validation results stay sealed in the
result store for the critic, so the search can never optimise on them.

Signals are computed sequentially (they share a sub-expression cache); the
backtests, which are pure functions of the signal, run in a thread pool
(NumPy releases the GIL inside its kernels).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..analytics.backtest import FactorRun
from ..bus import Topics
from ..expr.nodes import (
    Node,
    ParseError,
    canonical,
    hypothesis_key,
    is_cross_section_safe,
    is_degenerate,
    parse,
    strip_neg,
)

MAX_EXTERNAL_SIZE = 64  # nodes; the genetic search itself stays far below (grammar max_size)
from .base import Agent

__all__ = ["EvaluatorAgent"]

_TRAIN_KEYS = ("sharpe", "sharpe_gross", "ic", "icir", "turnover", "max_drawdown", "coverage", "n_days")


def _flip(run: FactorRun) -> FactorRun:
    return FactorRun(-run.pnl_gross, run.cost, run.turnover, -run.ic, run.coverage)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return 0.0
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


class EvaluatorAgent(Agent):
    name = "evaluator"

    def __init__(self, bus, ctx):
        super().__init__(bus, ctx)
        self.subscribe(Topics.HYPOTHESIS_PROPOSED, self.on_proposed)
        self.fields = set(ctx.panel.fields)
        workers = ctx.cfg.search.workers or (os.cpu_count() or 1)
        self.workers = max(1, int(workers))
        self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="backtest") if self.workers > 1 else None
        self.n_evaluated = 0
        self.seconds = 0.0

    # ------------------------------------------------------------------
    def on_proposed(self, msg) -> None:
        t0 = time.perf_counter()
        prepared = [self._prepare(c, msg.sender) for c in msg.payload.get("candidates", [])]
        todo = [p for p in prepared if "signal" in p]
        bt = self.ctx.screen_backtester or self.ctx.backtester

        def job(p):
            try:
                return bt.run(p["signal"])
            except Exception as exc:  # numerical edge cases must not stop the batch
                return exc

        runs = list(self._pool.map(job, todo)) if self._pool and len(todo) > 1 else [job(p) for p in todo]
        for p, run in zip(todo, runs):
            p["run"] = run
        results = [self._finish(p) for p in prepared]
        dt = time.perf_counter() - t0
        self.n_evaluated += sum(r["status"] == "ok" for r in results)
        self.seconds += dt
        self.publish(
            Topics.EVALUATION_COMPLETED,
            {
                "proposer": msg.sender,
                "results": results,
                "seconds": round(dt, 3),
                "per_candidate_ms": round(1000 * dt / max(1, len(results)), 1),
                "cache": self.ctx.evaluator.cache_info(),
            },
        )

    def evaluate(self, cand: dict, proposer: str = "external") -> dict:
        """Evaluate a single candidate synchronously (used by tools and tests)."""
        p = self._prepare(cand, proposer)
        if "signal" in p:
            try:
                p["run"] = (self.ctx.screen_backtester or self.ctx.backtester).run(p["signal"])
            except Exception as exc:
                p["run"] = exc
        return self._finish(p)

    # ------------------------------------------------------------------
    def _prepare(self, cand: dict, proposer: str) -> dict:
        ctx = self.ctx
        base = {
            "expr": cand.get("expr"),
            "origin": cand.get("origin", proposer),
            "operator": cand.get("operator", "external"),
            "parent_fitness": cand.get("parent_fitness"),
            "rationale": cand.get("rationale", ""),
        }
        try:
            node = canonical(parse(str(cand["expr"]), self.fields, field_units=ctx.panel.field_units))
        except (ParseError, KeyError) as exc:
            return {"base": base, "status": "invalid", "error": str(exc)}
        if node.size() > MAX_EXTERNAL_SIZE:  # proposals from outside the grammar (LLM, CLI) are bounded too
            return {"base": base, "status": "invalid",
                    "error": f"too complex: {node.size()} nodes (limit {MAX_EXTERNAL_SIZE})"}
        if not is_cross_section_safe(node, ctx.panel.field_units):
            return {
                "base": base,
                "status": "invalid",
                "error": (
                    "unit mismatch: cross-sectional operators and factor outputs "
                    "require dimensionless or value units"
                ),
            }
        if is_degenerate(node):
            return {"base": base, "status": "invalid", "error": "degenerate expression (constant or window too short)"}
        key = hypothesis_key(node)
        base["key"] = key
        if ctx.kb.seen(key) and not cand.get("force", False):
            return {"base": base, "status": "duplicate"}
        core = strip_neg(node)
        try:
            sig = (ctx.screen_evaluator or ctx.evaluator).evaluate(core)
        except Exception as exc:
            return {"base": base, "status": "invalid", "error": f"{type(exc).__name__}: {exc}"}
        return {"base": base, "key": key, "core": core, "signal": sig}

    def _invalid(self, base: dict, error: str, record: bool = True) -> dict:
        if record and base.get("key"):
            self.ctx.kb.record_trial({"key": base["key"], "expr": base["expr"], "origin": base["origin"],
                                      "round": self.ctx.round, "run": self.ctx.run_id, "status": "invalid"})
        return {**base, "status": "invalid", "error": error}

    def library_pnls(self) -> list[tuple[str, np.ndarray]]:
        return [(r.key, self.ctx.store.train_pnl(r.key)) for r in self.ctx.kb.active_factors() if r.key in self.ctx.store]

    def _finish(self, p: dict) -> dict:
        base = p["base"]
        if "signal" not in p:
            out = {**base, "status": p["status"]}
            if "error" in p:
                out["error"] = p["error"]
            return out
        run = p["run"]
        if isinstance(run, Exception):
            return self._invalid(base, f"{type(run).__name__}: {run}")
        ctx, cfg = self.ctx, self.ctx.cfg
        key, core = p["key"], p["core"]
        tr = ctx.segments.train
        gross_tr = run.pnl_gross[tr]
        n_days = int(np.isfinite(gross_tr).sum())
        coverage = float(np.nanmean(run.coverage[tr])) if n_days else 0.0
        if n_days < 100 or coverage < cfg.search.min_coverage or not np.nanstd(gross_tr) > 0:
            return self._invalid(base, f"insufficient coverage ({coverage:.0%}) or history ({n_days}d)")

        oriented: Node = core
        if np.nanmean(gross_tr) < 0:
            run = _flip(run)
            oriented = canonical(Node("neg", (core,)))
        st = run.stats(tr)

        net_tr = run.pnl_net[tr]
        max_corr, corr_with = 0.0, None
        for k, lib_pnl in self.library_pnls():
            if k == key:
                continue
            c = abs(_corr(net_tr, lib_pnl))
            if c > max_corr:
                max_corr, corr_with = c, k
        pol = ctx.policy
        sr = st["sharpe"] if np.isfinite(st["sharpe"]) else -5.0
        fitness = (
            sr
            - pol.complexity_penalty * max(0, oriented.size() - 5)
            - pol.novelty_penalty * max(0.0, max_corr - 0.3)
        )
        ctx.store.put(key, str(oriented), run, fitness)
        ctx.kb.record_trial(
            {"key": key, "expr": str(oriented), "origin": base["origin"], "operator": base["operator"],
             "round": ctx.round, "run": ctx.run_id, "status": "ok", "fitness": fitness,
             "train_sharpe": st["sharpe"], "train_ic": st["ic"]}
        )
        return {
            **base,
            "status": "ok",
            "expr": str(oriented),
            "fitness": round(float(fitness), 4),
            "size": oriented.size(),
            "max_corr_library": round(max_corr, 3),
            "corr_with": corr_with,
            "train": {k: st[k] for k in _TRAIN_KEYS},
        }

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=True)

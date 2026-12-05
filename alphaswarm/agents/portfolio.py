"""Portfolio agent: turns the factor library into a single tradable book.

Every time the library changes it re-fits combination weights on the training
period and selects the combination method / turnover smoothing with the best
*validation* net Sharpe (a small, fixed menu, so selection bias is limited).
"""

from __future__ import annotations

import numpy as np

from ..analytics.portfolio import PortfolioSpec, fit_weights, portfolio_run
from ..bus import Topics
from .base import Agent

__all__ = ["PortfolioAgent"]

_KEYS = ("sharpe", "sharpe_gross", "ann_return", "ann_vol", "max_drawdown", "turnover", "ic", "n_days")


class PortfolioAgent(Agent):
    name = "portfolio"

    def __init__(self, bus, ctx):
        super().__init__(bus, ctx)
        self.subscribe(Topics.LIBRARY_UPDATED, self.on_library_updated)
        self.current: dict | None = None

    def _risk(self) -> dict | None:
        from ..analytics.risk import risk_enabled

        rc = self.ctx.cfg.risk
        return dict(vars(rc)) if risk_enabled(rc) else None

    def _spec(self, recs, w, method: str, halflife: float) -> PortfolioSpec:
        pcfg = self.ctx.cfg.portfolio
        return PortfolioSpec([r.expr for r in recs], list(w), method, float(halflife), self._risk(),
                             long_only=pcfg.long_only, top_fraction=pcfg.top_fraction)

    def _candidates(self):
        kb, store = self.ctx.kb, self.ctx.store
        recs = [r for r in kb.active_factors() if r.key in store]
        return recs, [store.sealed(r.key) for r in recs]

    def build(self, fit: slice, score: slice) -> dict | None:
        recs, runs = self._candidates()
        if not recs:
            return None
        pcfg = self.ctx.cfg.portfolio
        best = None
        for method in pcfg.methods:
            w = fit_weights(method, runs, fit, pcfg.shrinkage)
            for hl in pcfg.halflives:
                spec = self._spec(recs, w, method, hl)
                run, _ = portfolio_run(self.ctx.evaluator, self.ctx.backtester, spec)
                st = run.stats(score)
                s = st["sharpe"] if np.isfinite(st["sharpe"]) else -np.inf
                if best is None or s > best[0]:
                    best = (s, spec, run)
        _, spec, run = best
        seg = self.ctx.segments
        return {
            "spec": spec,
            "train": {k: run.stats(seg.train)[k] for k in _KEYS},
            "validation": {k: run.stats(seg.validation)[k] for k in _KEYS},
        }

    def on_library_updated(self, msg) -> None:
        seg = self.ctx.segments
        res = self.build(fit=seg.train, score=seg.validation)
        if res is None:
            return
        self.current = res
        spec = res["spec"]
        self.publish(
            Topics.PORTFOLIO_UPDATED,
            {
                "n_factors": len(spec.factors),
                "method": spec.method,
                "halflife": spec.halflife,
                "weights": dict(zip(spec.factors, [round(w, 4) for w in spec.weights])),
                "train": res["train"],
                "validation": res["validation"],
            },
        )

    def finalize(self) -> PortfolioSpec | None:
        """Refit the chosen method on train + validation for holdout / live use."""
        if self.current is None:
            self.on_library_updated(None)
        if self.current is None:
            return None
        chosen = self.current["spec"]
        recs, runs = self._candidates()
        if not recs:
            return None
        seg = self.ctx.segments
        fit = slice(seg.train.start, seg.validation.stop)
        w = fit_weights(chosen.method, runs, fit, self.ctx.cfg.portfolio.shrinkage)
        return self._spec(recs, w, chosen.method, chosen.halflife)

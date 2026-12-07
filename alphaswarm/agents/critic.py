"""Critic (risk & validation) agent: the gatekeeper against false discoveries.

Only the critic sees validation-period results. Every submission counts as a
validation trial, and acceptance requires a high *Deflated* Sharpe Ratio given
all validation trials so far (this and previous runs), so asking the critic
more often makes acceptance harder, which is the honest behaviour.

Rejections carry machine-readable reasons the other agents learn from:

=================  ============================================================
weak_oos           validation net Sharpe below threshold
sign_flip          validation gross P&L has the wrong sign
decay              validation Sharpe collapsed relative to training
low_dsr            not significant after multiple-testing deflation
cost_drag          transaction costs eat too much of the gross edge
unstable           P&L concentrated in a few periods
redundant          highly correlated with an existing, at-least-as-good factor
insufficient_data  too few validation days
style_clone        returns mostly explained by known styles (optional gate)
weak_long_only     long-only active return (above equal-weight universe) not positive on validation
=================  ============================================================
"""

from __future__ import annotations

import numpy as np

from ..analytics.backtest import benchmark_run, long_only_factor_run
from ..analytics.metrics import deflated_sharpe, effective_trials, finite, sharpe
from ..analytics.portfolio import factor_signal
from ..bus import Topics
from ..expr.nodes import canonical, hypothesis_key, parse, strip_neg
from ..memory import FactorRecord
from .base import Agent

__all__ = ["CriticAgent"]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return 0.0
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


class CriticAgent(Agent):
    name = "critic"

    def __init__(self, bus, ctx):
        super().__init__(bus, ctx)
        self.subscribe(Topics.VALIDATION_REQUESTED, self.on_validation_requested)
        self._val_pnls: list[np.ndarray] = []  # this run's validation series (for effective N)
        self.decisions: list[dict] = []
        self._bench = None
        self._bench_bt_id: int | None = None

    def _benchmark(self):
        bt = self.ctx.backtester
        if self._bench is None or self._bench_bt_id != id(bt):
            self._bench = benchmark_run(bt)
            self._bench_bt_id = id(bt)
        return self._bench

    # ------------------------------------------------------------------
    def _segment_series(self, key: str):
        run = self.ctx.store.sealed(key)
        seg = self.ctx.segments
        return run, seg.train, seg.validation

    def _update_effective_corr(self, val_net: np.ndarray) -> None:
        kb = self.ctx.kb
        if self._val_pnls:
            recent = self._val_pnls[-50:]
            cs = [abs(_corr(val_net, p)) for p in recent]
            new = float(np.mean(cs))
            n = len(self._val_pnls)
            kb.validation_avg_corr = (kb.validation_avg_corr * n + new) / (n + 1)
        self._val_pnls.append(val_net)

    def assess(self, key: str, count_trial: bool = True) -> dict:
        cfg = self.ctx.cfg.critic
        run, tr, va = self._segment_series(key)
        net, gross = run.pnl_net, run.pnl_gross
        val_net, val_gross = net[va], gross[va]
        tv = slice(tr.start, va.stop)
        reasons: list[str] = []

        n_val = finite(val_net).size
        sr_val = sharpe(val_net)
        sr_val_gross = sharpe(val_gross)
        sr_train = sharpe(net[tr])
        sr_tv_net = sharpe(net[tv])
        sr_tv_gross = sharpe(gross[tv])

        if n_val < cfg.min_val_days:
            reasons.append("insufficient_data")
        mean_vg = float(np.nanmean(val_gross)) if n_val else 0.0
        if n_val and mean_vg <= 0:
            reasons.append("sign_flip")
        elif not (np.isfinite(sr_val) and sr_val >= cfg.min_val_sharpe):
            reasons.append("weak_oos")
        if np.isfinite(sr_train) and sr_train > 0 and np.isfinite(sr_val) and sr_val < cfg.min_decay_ratio * sr_train:
            reasons.append("decay")
        if np.isfinite(sr_tv_gross) and sr_tv_gross > 0:
            drag = (sr_tv_gross - (sr_tv_net if np.isfinite(sr_tv_net) else 0.0)) / sr_tv_gross
            if drag > cfg.max_cost_drag:
                reasons.append("cost_drag")
        else:
            drag = float("nan")
        blocks = [np.nansum(b) for b in _blocks(net[tv], 63) if np.isfinite(b).sum() > 20]
        pos_frac = float(np.mean([b > 0 for b in blocks])) if blocks else 0.0
        if blocks and pos_frac < cfg.min_positive_quarters:
            reasons.append("unstable")

        # multiple-testing deflation over all validation trials so far
        kb = self.ctx.kb
        vf = finite(val_net)
        sr_pp = float(vf.mean() / vf.std(ddof=1)) if vf.size > 20 and vf.std(ddof=1) > 0 else float("nan")
        if count_trial:
            self._update_effective_corr(val_net)
        dates = self.ctx.panel.dates
        val_start, val_end = str(dates[va.start]), str(dates[min(va.stop, len(dates)) - 1])
        prior = kb.overlapping_trials(val_start)
        n_trials = len(prior) + (1 if count_trial else 0)
        n_eff = effective_trials(n_trials, kb.validation_avg_corr)
        var_null = 1.0 / max(n_val, 1)
        if cfg.dsr_variance == "empirical":
            srs = [t["sr"] for t in prior] + ([sr_pp] if count_trial and np.isfinite(sr_pp) else [])
            var_sr = max(float(np.var(srs, ddof=1)) if len(srs) > 2 else 0.0, var_null)
        else:
            var_sr = var_null
        dsr = deflated_sharpe(val_net, n_eff, var_sr)
        if not (np.isfinite(dsr) and dsr >= cfg.min_dsr):
            reasons.append("low_dsr")

        # Additional long-only gate when trading a long-only account: never replaces or loosens
        # any long-short check above. Uses the oriented expression in the profitable LS direction.
        long_only_info: dict | None = None
        pcfg = self.ctx.cfg.portfolio
        if pcfg.long_only:
            expr = self.ctx.store.expr(key)
            sig = factor_signal(self.ctx.evaluator, expr)
            lo_run, lo_active = long_only_factor_run(
                self.ctx.backtester, sig, top_fraction=pcfg.top_fraction, bench=self._benchmark()
            )
            lo_val = lo_active.pnl_net[va]
            lo_n = finite(lo_val).size
            lo_sr = sharpe(lo_val)
            lo_dsr = deflated_sharpe(lo_val, n_eff, var_sr)
            lo_tr_sr = sharpe(lo_active.pnl_net[tr])
            lo_val_stats = lo_active.stats(va)
            floor = cfg.min_long_only_val_sharpe
            lo_ok = lo_n >= cfg.min_val_days and np.isfinite(lo_sr) and (
                lo_sr > 0.0 if floor == 0.0 else lo_sr >= floor
            )
            if not lo_ok:
                reasons.append("weak_long_only")
            long_only_info = {
                "train_active_sharpe": lo_tr_sr,
                "val_active_sharpe": lo_sr,
                "val_active_dsr": lo_dsr,
                "val_active_ann_return": lo_val_stats["ann_return"],
                "val_sharpe": lo_run.stats(va)["sharpe"],
                "val_turnover": lo_run.stats(va)["turnover"],
            }

        # redundancy against the active library (train + validation returns)
        best_corr, corr_key = 0.0, None
        for rec in kb.active_factors():
            if rec.key == key or rec.key not in self.ctx.store:
                continue
            other = self.ctx.store.sealed(rec.key).pnl_net[tv]
            c = abs(_corr(net[tv], other))
            if c > best_corr:
                best_corr, corr_key = c, rec.key
        style_r2 = float("nan")
        if cfg.max_style_r2 < 1.0:  # is it just a known style (momentum, reversal, low vol, size, market)?
            from ..analytics.attribution import attribute, style_returns

            styles = style_returns(self.ctx.evaluator, self.ctx.backtester)
            style_r2 = attribute(net, styles, tv).get("r2", float("nan"))
            if np.isfinite(style_r2) and style_r2 > cfg.max_style_r2:
                reasons.append("style_clone")
        replaces = None
        if best_corr > cfg.max_corr:
            incumbent = kb.library[corr_key]
            inc_sr = incumbent.validation.get("sharpe") or 0.0
            if not reasons and np.isfinite(sr_val) and sr_val >= inc_sr + cfg.replace_margin:
                replaces = corr_key
            else:
                reasons.append("redundant")

        return {
            "key": key,
            "reasons": reasons,
            "accepted": not reasons,
            "replaces": replaces,
            "dsr": dsr,
            "n_trials": n_trials,
            "n_effective_trials": round(n_eff, 1),
            "sr_per_period": sr_pp,
            "max_corr_library": round(best_corr, 3),
            "corr_with": corr_key,
            "train": run.stats(tr),
            "validation": {**run.stats(va), "sharpe_gross": sr_val_gross},
            "cost_drag": drag,
            "positive_quarter_frac": pos_frac,
            "validation_window": (val_start, val_end),
            "style_r2": style_r2,
            "long_only": long_only_info,
        }

    # ------------------------------------------------------------------
    def on_validation_requested(self, msg) -> None:
        changed = False
        for cand in msg.payload.get("candidates", []):
            key = cand["key"]
            if key not in self.ctx.store:
                continue
            res = self.assess(key)
            kb = self.ctx.kb
            verdict = "accepted" if res["accepted"] else "rejected"
            kb.record_validation(key, verdict, res["reasons"], res["sr_per_period"], *res["validation_window"])
            summary = {
                "key": key,
                "expr": cand["expr"],
                "origin": cand.get("origin"),
                "operator": cand.get("operator"),
                "reasons": res["reasons"],
                "dsr": res["dsr"],
                "n_trials": res["n_trials"],
                "n_effective_trials": res["n_effective_trials"],
                "val_sharpe": res["validation"]["sharpe"],
                "max_corr_library": res["max_corr_library"],
                "corr_with": res["corr_with"],
            }
            if res["long_only"] is not None:
                summary["lo_active_val_sharpe"] = res["long_only"]["val_active_sharpe"]
                summary["lo_active_dsr"] = res["long_only"]["val_active_dsr"]
            self.decisions.append({**summary, "round": self.ctx.round, "verdict": verdict})
            if res["accepted"]:
                if len(kb.active_factors()) >= self.ctx.cfg.critic.max_library and not res["replaces"]:
                    weakest = min(kb.active_factors(), key=lambda r: r.validation.get("sharpe") or 0.0)
                    if (weakest.validation.get("sharpe") or 0.0) >= res["validation"]["sharpe"]:
                        self.publish(Topics.FACTOR_REJECTED, {**summary, "reasons": ["library_full"]})
                        continue
                    res["replaces"] = weakest.key
                if res["replaces"]:
                    kb.retire(res["replaces"], f"superseded by {cand['expr']}")
                    self.ctx.store.unprotect(res["replaces"])
                    self.publish(Topics.FACTOR_RETIRED, {"key": res["replaces"], "reason": "superseded", "by": key})
                rec = FactorRecord(
                    expr=cand["expr"], key=key, origin=cand.get("origin", "?"), operator=cand.get("operator", "?"),
                    round=self.ctx.round, run_id=self.ctx.run_id, train=res["train"],
                    validation=res["validation"], dsr=res["dsr"], rationale=cand.get("rationale", ""),
                    accepted_through=res["validation_window"][1], long_only=res["long_only"],
                )
                kb.add_factor(rec)
                self.ctx.store.protect(key)
                self.publish(Topics.FACTOR_ACCEPTED, {**summary, "replaces": res["replaces"]})
                changed = True
            else:
                self.publish(Topics.FACTOR_REJECTED, summary)
        if changed:
            self.publish(Topics.LIBRARY_UPDATED, {"active": [r.expr for r in self.ctx.kb.active_factors()]})

    # ------------------------------------------------------------------
    def revalidate_library(self) -> list[str]:
        """Re-check factors carried over from previous runs against current data.

        Factors that no longer pass are retired. This is not counted as a new
        trial: the hypothesis was already paid for when it was first accepted.
        """
        kb, ctx = self.ctx.kb, self.ctx
        retired = []
        fields = set(ctx.panel.fields)
        for rec in list(kb.active_factors()):
            try:
                node = canonical(parse(rec.expr, fields))
                key = hypothesis_key(node)
                run = ctx.backtester.run(ctx.evaluator.evaluate(strip_neg(node)))
                if node.op == "neg":
                    from .evaluator import _flip

                    run = _flip(run)
                ctx.store.put(key, rec.expr, run, fitness=10.0)
                ctx.store.protect(key)
            except Exception as exc:
                kb.retire(rec.key, f"cannot evaluate on current data: {exc}")
                retired.append(rec.expr)
                continue
            res = self.assess(key, count_trial=False)
            # hysteresis: entry needs the full bar, staying only needs the edge not to have reversed;
            # gradual decay is the live monitor's job (statistical test over recent data)
            hard_set = {"sign_flip", "insufficient_data"}
            if self.ctx.cfg.portfolio.long_only:
                hard_set.add("weak_long_only")
            hard = [r for r in res["reasons"] if r in hard_set]
            if hard:
                kb.retire(key, "failed revalidation: " + ",".join(hard))
                ctx.store.unprotect(key)
                retired.append(rec.expr)
                self.publish(Topics.FACTOR_RETIRED, {"key": key, "reason": "revalidation", "details": hard})
            else:
                rec.validation = res["validation"]
                rec.train = res["train"]
                rec.long_only = res["long_only"]
        return retired


def _blocks(x: np.ndarray, size: int):
    for i in range(0, len(x), size):
        yield x[i : i + size]

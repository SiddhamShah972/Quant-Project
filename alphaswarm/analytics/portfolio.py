"""Combine library factors into one tradable portfolio."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..expr.evaluator import Evaluator
from ..expr.nodes import canonical, parse, strip_neg
from ..expr.ops import cs_zscore
from .backtest import Backtester, FactorRun, drift_weights, long_only_weights, smooth_weights
from .metrics import finite
from .risk import apply_risk, risk_enabled

__all__ = ["PortfolioSpec", "factor_signal", "combine", "fit_weights", "book_weights", "portfolio_run"]


@dataclass
class PortfolioSpec:
    factors: list[str]
    weights: list[float]
    method: str
    halflife: float
    risk: dict | None = None  # RiskConfig fields; None = gross-1 book without overlay
    long_only: bool = False  # hold only the most attractive names, fully invested (no shorts, no leverage)
    top_fraction: float = 0.3  # long-only: share of the universe held

    def __post_init__(self):
        if not self.factors or len(self.factors) != len(self.weights):
            raise ValueError(f"portfolio spec needs one weight per factor ({len(self.factors)} factors, "
                             f"{len(self.weights)} weights)")
        if not all(np.isfinite(w) for w in self.weights) or not np.isfinite(self.halflife) or self.halflife < 0:
            raise ValueError("portfolio spec weights and halflife must be finite (halflife >= 0)")
        if not 0 < self.top_fraction <= 1:
            raise ValueError("portfolio spec top_fraction must be in (0, 1]")

    def to_dict(self) -> dict:
        d = {"factors": self.factors, "weights": [float(w) for w in self.weights],
             "method": self.method, "halflife": float(self.halflife)}
        if self.risk:
            d["risk"] = dict(self.risk)
        if self.long_only:  # only written when on: specs saved before long-only existed read back unchanged
            d["long_only"] = True
            d["top_fraction"] = float(self.top_fraction)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PortfolioSpec":
        return cls(list(d["factors"]), [float(w) for w in d["weights"]], d["method"], float(d["halflife"]),
                   dict(d["risk"]) if d.get("risk") else None, bool(d.get("long_only", False)),
                   float(d.get("top_fraction", 0.3)))

    def risk_config(self):
        from ..config import RiskConfig

        return RiskConfig(**self.risk) if self.risk else None


def factor_signal(ev: Evaluator, expr: str) -> np.ndarray:
    """Oriented signal (higher = more attractive) for an expression."""
    node = canonical(parse(expr, ev.fields))
    sig = ev.evaluate(strip_neg(node))
    return -sig if node.op == "neg" else sig


def combine(ev: Evaluator, exprs: list[str], weights) -> np.ndarray:
    total = None
    wsum = None
    for e, w in zip(exprs, weights):
        if w == 0:
            continue
        z = cs_zscore(ev.ctx, factor_signal(ev, e))
        z = np.clip(z, -3.0, 3.0)
        valid = np.isfinite(z)
        part = np.where(valid, z * w, 0.0)
        total = part if total is None else total + part
        cover = valid * abs(w)
        wsum = cover if wsum is None else wsum + cover
    if total is None:
        raise ValueError("no factors with non-zero weight")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / wsum
    out[wsum == 0] = np.nan
    return out


def fit_weights(method: str, runs: list[FactorRun], fit: slice, shrinkage: float = 0.5) -> np.ndarray:
    n = len(runs)
    eq = np.ones(n) / n
    if n == 1 or method == "equal":
        return eq
    if method == "icir":
        s = []
        for r in runs:
            ic = finite(r.ic[fit])
            s.append(ic.mean() / ic.std(ddof=1) if ic.size > 20 and ic.std(ddof=1) > 0 else 0.0)
        s = np.clip(np.array(s), 0, None)
        return s / s.sum() if s.sum() > 0 else eq
    if method == "mvo":
        P = np.column_stack([r.pnl_net[fit] for r in runs])
        P = P[np.isfinite(P).all(axis=1)]
        if P.shape[0] < 60:
            return eq
        mu = P.mean(axis=0)
        cov = np.cov(P, rowvar=False)
        cov = (1 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov))
        try:
            w = np.linalg.solve(cov + 1e-12 * np.eye(n), mu)
        except np.linalg.LinAlgError:
            return eq
        w = np.clip(w, 0, None)
        return w / w.sum() if w.sum() > 0 else eq
    raise ValueError(f"unknown combination method {method!r}")


def book_weights(ev: Evaluator, bt: Backtester, spec: PortfolioSpec, overlay: bool = True,
                 drift: bool = True):
    """Combined signal and the book's weights: rank -> (long-only) -> smoothing -> (risk overlay) -> (share drift).

    When ``drift=False``, returns the purely causal rebalance-day target weights (carried flat across
    hold days without reading forward returns). When ``drift=True`` (default) and ``bt.rebal_mask`` is
    set (weekly/monthly rebalancing), returns the held weights drifted with stock returns between rebalances.
    """
    sig = combine(ev, spec.factors, spec.weights)
    w, _ = bt.weights(sig, apply_rebalance=False)
    if spec.long_only:
        w = long_only_weights(w, spec.top_fraction)
    rebal = bt.rebal_mask
    w = smooth_weights(w, spec.halflife, rebal=rebal)
    rc = spec.risk_config()
    if overlay and risk_enabled(rc):
        cache = ev.__dict__.setdefault("_risk_models", {})  # the model depends on data only
        w = apply_risk(w, ev.fields["returns"], rc, cache=cache, long_only=spec.long_only, rebal=rebal)
    if rebal is not None:
        if drift:
            w, _, _ = drift_weights(w, bt._raw_fwd, rebal)
        else:
            out = w.copy()
            for t in range(1, out.shape[0]):
                if not rebal[t]:
                    out[t] = out[t - 1]
            w = out
    return sig, w


def portfolio_run(ev: Evaluator, bt: Backtester, spec: PortfolioSpec) -> tuple[FactorRun, np.ndarray]:
    sig, w_target = book_weights(ev, bt, spec, drift=False)
    rebal = bt.rebal_mask
    if rebal is not None:
        w_held, trades, _ = drift_weights(w_target, bt._raw_fwd, rebal)
        run = bt.run(sig, weights=w_target, apply_rebalance=True)
    else:
        w_held, trades = w_target, None
        run = bt.run(sig, weights=w_target, apply_rebalance=False)
    if bt.cfg.aum > 0:  # price the book's trades with market impact at the configured capital
        from .attribution import impact_costs, impact_inputs
        from .backtest import borrow_cost

        adv, sigma = impact_inputs(ev)
        cost = (impact_costs(w_held, adv, sigma, bt.cfg.aum, bt.cfg.cost_bps, bt.cfg.impact_coef, trades=trades)
                + borrow_cost(w_held, bt.cfg))
        run = FactorRun(run.pnl_gross, np.where(np.isfinite(run.pnl_gross), cost, np.nan), run.turnover, run.ic,
                        run.coverage)
    return run, w_held

"""Market impact, capacity, style attribution and alpha decay."""

import numpy as np
import pytest

from alphaswarm.analytics.attribution import attribute, capacity_curve, ic_decay, impact_costs, style_returns
from alphaswarm.analytics.portfolio import PortfolioSpec, portfolio_run
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.live import build_stack


def test_impact_costs_formula_and_monotonicity():
    W = np.array([[0.0, 0.0], [0.5, -0.5], [0.5, -0.5]])
    adv = np.full((3, 2), 1e6)
    sig = np.full((3, 2), 0.02)
    flat = impact_costs(W, adv, sig, 0.0, 5.0)
    np.testing.assert_allclose(flat, [0.0, 1.0 * 5e-4, 0.0])
    c = impact_costs(W, adv, sig, 1e6, 5.0, eta=0.1)
    # each name trades 0.5 * $1M = 50% of its ADV: impact = 0.1 * 0.02 * sqrt(0.5) per unit traded
    assert c[1] == pytest.approx(5e-4 + 1.0 * 0.1 * 0.02 * np.sqrt(0.5))
    sizes = [impact_costs(W, adv, sig, a, 5.0)[1] for a in (1e5, 1e6, 1e7, 1e8)]
    assert sizes == sorted(sizes)


def test_attribution_recovers_exposures_and_alpha():
    rng = np.random.default_rng(0)
    T = 1500
    styles = {k: rng.normal(0, 0.01, T) for k in ("market", "size", "momentum", "reversal", "low_vol")}
    y = 0.0006 + 0.5 * styles["momentum"] - 0.3 * styles["low_vol"] + rng.normal(0, 0.004, T)
    a = attribute(y, styles, slice(0, T))
    assert a["betas"]["momentum"] == pytest.approx(0.5, abs=0.05)
    assert a["betas"]["low_vol"] == pytest.approx(-0.3, abs=0.05)
    assert a["alpha_t"] > 3 and a["alpha_ann"] == pytest.approx(0.0006 * 252, rel=0.4)
    clone = attribute(0.8 * styles["reversal"] + rng.normal(0, 1e-4, T), styles, slice(0, T))
    assert clone["r2"] > 0.99 and abs(clone["alpha_t"]) < 3


@pytest.fixture(scope="module")
def stack():
    p = generate_market(SyntheticConfig(n_assets=120, n_days=900, seed=17))
    spec = {"factors": ["neg(ts_sum(returns, 5))"], "weights": [1.0], "method": "equal", "halflife": 0.0,
            "universe": {"min_history": 30}, "backtest": {"min_assets": 10}}
    return p, spec, build_stack(spec, p)


def test_capacity_curve_and_impact_priced_backtests(stack):
    p, spec, (s, bcfg, uni, ev, bt) = stack
    run, w = portfolio_run(ev, bt, s)
    cap = capacity_curve(ev, w, run.pnl_gross, slice(300, 890), fixed_bps=5.0)
    srs = [r["sharpe"] for r in cap["curve"]]
    assert all(a >= b - 1e-9 for a, b in zip(srs, srs[1:])), "Sharpe falls as capital grows"
    assert 1e6 <= cap["capacity_aum"] < float("inf")
    bt.cfg.aum = 5e8  # same book, priced with impact at $500M
    try:
        big, _ = portfolio_run(ev, bt, s)
    finally:
        bt.cfg.aum = 0.0
    assert np.nanmean(big.cost) > np.nanmean(run.cost)


def test_planted_reversal_is_a_reversal_style_with_fast_decay(stack):
    p, spec, (s, bcfg, uni, ev, bt) = stack
    from alphaswarm.analytics.portfolio import factor_signal

    sig = factor_signal(ev, "neg(ts_sum(returns, 5))")
    styles = style_returns(ev, bt)
    a = attribute(bt.run(sig).pnl_net, styles, slice(100, 890))
    assert a["betas"]["reversal"] > 0.5 and a["r2"] > 0.5
    d = ic_decay(ev.ctx, sig, np.asarray(ev.fields["returns"]), 1, slice(100, 890))
    assert d["ic"][1] > d["ic"][10] and d["ic"][1] > 0
    assert np.isfinite(d["half_life"])

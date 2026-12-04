"""Risk model and overlay: correct risk, exact constraints, same book in batch and streaming."""

import numpy as np
import pytest

from alphaswarm.analytics.risk import apply_risk, estimate_model, overlay_row
from alphaswarm.config import RiskConfig
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.live import build_stack, spec_weights
from alphaswarm.realtime import GrowingPanel, StreamingScorer


def test_model_variance_matches_a_known_factor_structure():
    rng = np.random.default_rng(0)
    W, N, k = 600, 80, 3
    B = rng.normal(0, 1, (N, k))
    f = rng.normal(0, 0.01, (W, k))
    e = rng.normal(0, 0.01, (W, N)) * rng.uniform(0.5, 2, N)
    R = f @ B.T + e
    m = estimate_model(R, k=3)
    true_cov = B @ np.diag([1e-4] * k) @ B.T + np.diag((0.01 * np.std(e / 0.01, axis=0)) ** 2)
    for _ in range(20):
        w = rng.normal(size=N)
        w -= w.mean()
        assert m.variance(w) == pytest.approx(w @ true_cov @ w, rel=0.35)


def test_overlay_guarantees():
    rng = np.random.default_rng(1)
    R = rng.normal(0, 0.01, (300, 60)) + rng.normal(0, 0.01, (300, 1)) * rng.uniform(0.5, 1.5, 60)
    model = estimate_model(R, k=4)
    w = rng.normal(size=60)
    w[:10] = 0
    w -= w[w != 0].mean() * (w != 0)
    w /= np.abs(w).sum()
    cfg = RiskConfig(target_vol=0.10, beta_neutral=True, max_weight=0.04, max_gross=10)
    out = overlay_row(w, model, cfg, ann=252)
    assert abs(out.sum()) < 1e-10, "dollar neutral"
    assert abs(model.beta @ out) < 1e-10, "beta neutral"
    assert np.all(out[:10] == 0), "never trades names outside the target"
    assert np.abs(out).max() <= 0.04 * np.abs(out).sum() * (1 + 1e-6), "position cap"
    assert np.sqrt(model.variance(out) * 252) == pytest.approx(0.10, rel=1e-6), "volatility target"
    capped = overlay_row(w, model, RiskConfig(target_vol=5.0, max_gross=2.0), ann=252)
    assert np.abs(capped).sum() == pytest.approx(2.0), "leverage cap binds before an extreme target"


@pytest.fixture(scope="module")
def market():
    return generate_market(SyntheticConfig(n_assets=120, n_days=900, seed=13))


def spec(halflife, risk):
    return {"factors": ["neg(ts_sum(returns, 5))", "neg(ts_std(returns, 20))"], "weights": [0.6, 0.4],
            "method": "equal", "halflife": halflife, "risk": risk,
            "universe": {"min_history": 30}, "backtest": {"min_assets": 10}}


RISK = {"target_vol": 0.10, "max_gross": 4.0, "beta_neutral": True, "max_weight": 0.03,
        "model_window": 120, "model_factors": 4, "model_refresh": 10}


def test_vol_targeted_book_realises_roughly_its_target(market):
    s, _, _, ev, bt = build_stack(spec(0.0, RISK), market)
    from alphaswarm.analytics.portfolio import PortfolioSpec, portfolio_run

    run, w = portfolio_run(ev, bt, PortfolioSpec.from_dict(spec(0.0, RISK)))
    late = slice(400, 890)
    vol = run.stats(late)["ann_vol"]
    assert 0.06 < vol < 0.16, vol
    plain, _ = portfolio_run(ev, bt, PortfolioSpec.from_dict(spec(0.0, None)))
    assert plain.stats(late)["ann_vol"] < 0.06, "the gross-1 book runs at a few percent volatility"


@pytest.mark.parametrize("halflife", [0.0, 3.0])
def test_streaming_book_with_risk_overlay_equals_batch(market, halflife):
    d = spec(halflife, RISK)
    s, _, _, ev, bt = build_stack(d, market)
    _, batch = spec_weights(s, ev, bt)
    start = 600
    hist = GrowingPanel(market.slice(0, start))
    scorer = StreamingScorer(d, hist)
    scorer.warm(hist)
    fields = [k for k in market.fields if k != "returns"]
    for t in range(start, start + 35):  # crosses several model refreshes
        hist.append(market.dates[t], {k: market.fields[k][t] for k in fields})
        w, _ = scorer.score(hist)
        np.testing.assert_allclose(w, batch[t], atol=1e-8, err_msg=f"bar {t}")


def test_apply_risk_is_a_no_op_when_disabled():
    W = np.random.default_rng(2).normal(size=(30, 10))
    assert apply_risk(W, np.zeros_like(W), RiskConfig()) is W


def test_borrow_fees_charge_the_short_side_every_bar(market):
    """Kernel, NumPy and custom-weight paths all charge borrow on the short notional held."""
    from alphaswarm.analytics.backtest import BacktestConfig, Backtester, borrow_cost, borrow_per_bar
    from alphaswarm.expr.ops import EvalContext, get_backend, set_backend, ts_sum

    uni = np.isfinite(market.fields["close"])
    ctx = EvalContext(universe=uni, groups=market.groups, min_assets=10)
    sig = -ts_sum(ctx, market.fields["returns"], 5)
    base, fee = BacktestConfig(min_assets=10), BacktestConfig(min_assets=10, borrow_bps=100.0)
    rate = borrow_per_bar(fee)
    assert rate == pytest.approx(0.01 / 252)
    prev = get_backend()
    for backend in ("numpy", "numba"):
        set_backend(backend)
        try:
            a = Backtester(market.forward_returns(1), uni, ctx, base).run(sig)
            b = Backtester(market.forward_returns(1), uni, ctx, fee).run(sig)
        finally:
            set_backend(prev)
        ok = np.isfinite(a.cost)
        assert ok.sum() > 100
        np.testing.assert_allclose((b.cost - a.cost)[ok], 0.5 * rate, rtol=1e-9)  # dollar-neutral, gross 1
        np.testing.assert_array_equal(a.pnl_gross[ok], b.pnl_gross[ok])
    w = np.array([[0.5, -0.2, -0.3], [0.0, 0.0, 0.0], [-1.0, 2.0, -1.0]])
    np.testing.assert_allclose(borrow_cost(w, fee), [0.5 * rate, 0.0, 2.0 * rate])
    assert not borrow_cost(w, base).any()

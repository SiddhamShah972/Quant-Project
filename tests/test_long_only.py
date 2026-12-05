"""Long-only books: no shorts, fully invested (or in cash), the same book in batch and streaming."""

import numpy as np
import pytest

from alphaswarm.analytics.backtest import long_only_weights
from alphaswarm.analytics.portfolio import PortfolioSpec, portfolio_run
from alphaswarm.analytics.risk import estimate_model, overlay_row
from alphaswarm.config import RiskConfig
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.live import build_stack, spec_weights
from alphaswarm.realtime import GrowingPanel, StreamingScorer


@pytest.fixture(scope="module")
def market():
    return generate_market(SyntheticConfig(n_assets=120, n_days=900, seed=13))


RISK = {"target_vol": 0.10, "max_gross": 4.0, "beta_neutral": True, "max_weight": 0.04,
        "model_window": 120, "model_factors": 4, "model_refresh": 10}


def spec(halflife=0.0, risk=None, top=0.3):
    return {"factors": ["neg(ts_sum(returns, 5))", "neg(ts_std(returns, 20))"], "weights": [0.6, 0.4],
            "method": "equal", "halflife": halflife, "risk": risk, "long_only": True, "top_fraction": top,
            "universe": {"min_history": 30}, "backtest": {"min_assets": 10}}


def test_long_only_weights_hold_the_top_names_fully_invested():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(50, 40))
    w[:, :5] = 0  # names outside the universe
    w[3] = 0  # a day with no book
    lo = long_only_weights(w, 0.25)
    assert (lo >= 0).all() and not lo[:, :5].any() and not lo[3].any()
    live = np.ones(50, bool)
    live[3] = False
    np.testing.assert_allclose(lo[live].sum(axis=1), 1.0)
    assert ((lo[live] > 0).sum(axis=1) <= round(0.25 * 35)).all()
    for t in (0, 10, 20):  # the most attractive name always gets the largest weight
        assert np.argmax(lo[t]) == np.argmax(np.where(w[t] != 0, w[t], -np.inf))
    with pytest.raises(ValueError):
        long_only_weights(w, 0.0)


def test_overlay_keeps_a_long_only_book_long_only():
    rng = np.random.default_rng(1)
    R = rng.normal(0, 0.01, (300, 60)) + rng.normal(0, 0.012, (300, 1))
    model = estimate_model(R, k=4)
    w = long_only_weights(rng.normal(size=60), 0.5)
    cfg = RiskConfig(target_vol=0.05, beta_neutral=True, max_weight=0.05)
    out = overlay_row(w.copy(), model, cfg, ann=252, long_only=True)
    assert (out >= -1e-15).all(), "never a short, even with beta_neutral on"
    assert out.max() <= 0.05 * out.sum() + 1e-9, "caps hold"
    assert out.sum() <= 1.0 + 1e-12, "no leverage"
    vol = np.sqrt(model.variance(out) * 252)
    assert vol == pytest.approx(0.05, rel=1e-6), "a volatility target above market vol only moves money into cash"
    hi = overlay_row(w.copy(), model, RiskConfig(target_vol=5.0), ann=252, long_only=True)
    assert hi.sum() == pytest.approx(1.0), "and never levers up"


@pytest.mark.parametrize("risk", [None, RISK])
def test_long_only_portfolio_run(market, risk):
    s, _, _, ev, bt = build_stack(spec(3.0, risk), market)
    run, w = portfolio_run(ev, bt, s)
    assert (w >= -1e-12).all() and (w.sum(axis=1) <= 1 + 1e-9).all()
    late = slice(400, 890)
    active = np.abs(w[late]).sum(axis=1) > 0
    if risk is None:
        np.testing.assert_allclose(w[late][active].sum(axis=1), 1.0, atol=1e-9)
    assert np.nanmax(run.cost[late]) < 0.01 and np.isfinite(run.stats(late)["sharpe"])
    d = s.to_dict()
    assert d["long_only"] and PortfolioSpec.from_dict(d).long_only, "the setting survives a save"
    assert "long_only" not in PortfolioSpec(["returns"], [1.0], "equal", 0.0).to_dict(), "old specs unchanged"


@pytest.mark.parametrize("halflife,risk", [(0.0, None), (3.0, RISK)])
def test_streaming_long_only_book_equals_batch(market, halflife, risk):
    d = spec(halflife, risk)
    s, _, _, ev, bt = build_stack(d, market)
    _, batch = spec_weights(s, ev, bt)
    start = 600
    hist = GrowingPanel(market.slice(0, start))
    scorer = StreamingScorer(d, hist)
    scorer.warm(hist)
    fields = [k for k in market.fields if k != "returns"]
    for t in range(start, start + 25):
        hist.append(market.dates[t], {k: market.fields[k][t] for k in fields})
        w, _ = scorer.score(hist)
        assert (w >= -1e-12).all()
        np.testing.assert_allclose(w, batch[t], atol=1e-8, err_msg=f"bar {t}")


def test_swarm_builds_a_long_only_book_and_reports_it_against_the_market(tmp_path):
    from test_swarm import small_cfg

    from alphaswarm.orchestrator import Swarm

    cfg = small_cfg(tmp_path, rounds=3)
    cfg.portfolio.long_only, cfg.portfolio.top_fraction = True, 0.25
    swarm = Swarm(cfg)
    swarm.run()
    assert swarm.final_spec is not None and swarm.final_spec.long_only and swarm.final_spec.top_fraction == 0.25
    res = swarm.evaluate_holdout()["portfolio"]
    assert res["spec"]["long_only"]
    bench, active = res["benchmark"]["test"], res["active"]["test"]
    # a long-only book mostly earns the market: the skill is what it earns above an equal-weight basket
    assert active["ann_return"] == pytest.approx(res["test"]["ann_return"] - bench["ann_return"], abs=1e-9)

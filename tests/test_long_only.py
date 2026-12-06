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


def _asymmetric_panel(short_only: bool, invert: bool, n_days: int = 600, n_assets: int = 60, seed: int = 42):
    """Build a synthetic panel where a custom field ``alpha_f`` has edge on only one tail.

    * ``short_only=True, invert=False``: bottom 25% of ``alpha_f`` crash (short-side profit),
      top 25% slightly trail market -> LS profitable in +alpha_f direction, LO active negative.
    * ``short_only=False, invert=True``: bottom 25% of ``alpha_f`` rally strongly (long-side profit
      of ``neg(alpha_f)``), top 75% earn market -> LS & LO both profitable in ``neg(alpha_f)`` direction.
    * ``short_only=True, invert=True``: top 25% of ``alpha_f`` crash (short-side profit of ``neg(alpha_f)``),
      bottom 25% slightly trail market -> LS profitable in ``neg(alpha_f)`` direction, LO active negative.
    """
    from alphaswarm.data.panel import MarketPanel

    rng = np.random.default_rng(seed)
    dates = np.busday_offset(np.datetime64("2020-01-06"), np.arange(n_days))
    assets = np.array([f"S{j:03d}" for j in range(n_assets)])
    sig = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    # Ranks on signal day t drive return on day t + 2 (matching delay=1 forward returns)
    ret = rng.normal(0.0004, 0.012, size=(n_days, n_assets))
    for t in range(n_days - 2):
        q25, q75 = np.percentile(sig[t], [25, 75])
        mid = (sig[t] > q25) & (sig[t] < q75)
        if not invert and short_only:
            # Profitable LS direction is +alpha_f: short bottom 25% (-90 bps) vs long top 25% (-20 bps)
            # -> LS earns +35 bps/day, while equal-weight market is ~-2.5 bps so LO top 25% trails market (-17.5 bps)
            ret[t + 2, sig[t] <= q25] -= 0.0090
            ret[t + 2, mid] += 0.0050
            ret[t + 2, sig[t] >= q75] -= 0.0020
        elif invert and not short_only:
            # Profitable LS direction is neg(alpha_f): long bottom 25% (+80 bps), short top 25% (neutral)
            ret[t + 2, sig[t] <= q25] += 0.0080
            ret[t + 2, sig[t] >= q75] -= 0.0002
        elif invert and short_only:
            # Profitable LS direction is neg(alpha_f): short top 25% (-90 bps) vs long bottom 25% (-20 bps)
            # -> LS earns +35 bps/day, while LO bottom 25% (top of neg(alpha_f)) trails equal-weight market
            ret[t + 2, sig[t] >= q75] -= 0.0090
            ret[t + 2, mid] += 0.0050
            ret[t + 2, sig[t] <= q25] -= 0.0020
    close = 100.0 * np.cumprod(1.0 + ret, axis=0)
    vol = np.full((n_days, n_assets), 1e6)
    return MarketPanel(
        dates=dates,
        assets=assets,
        fields={"close": close, "volume": vol, "alpha_f": sig},
        field_units={"close": "price", "volume": "volume", "alpha_f": "dimensionless"},
    )


def _assess_expr(tmp_path, panel, expr: str, long_only: bool):
    from alphaswarm.config import RunConfig
    from alphaswarm.orchestrator import Swarm

    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.universe.min_price = 0.0
    cfg.universe.min_history = 5
    cfg.backtest.min_assets = 10
    cfg.backtest.neutralize = "market"
    cfg.backtest.cost_bps = 5.0
    cfg.portfolio.long_only = long_only
    cfg.portfolio.top_fraction = 0.25
    sw = Swarm(cfg, panel=panel)
    try:
        ev_res = sw.evaluator.evaluate({"expr": expr, "origin": "test"})
        assert ev_res["status"] == "ok", ev_res
        res = sw.critic.assess(ev_res["key"])
        return ev_res["expr"], res
    finally:
        sw.bus.close()


def test_critic_rejects_short_side_only_factor_when_long_only(tmp_path):
    """A factor whose profit comes only from shorting the bottom names fails when long_only=True."""
    panel = _asymmetric_panel(short_only=True, invert=False)
    expr_ls, res_ls = _assess_expr(tmp_path / "ls", panel, "alpha_f", long_only=False)
    expr_lo, res_lo = _assess_expr(tmp_path / "lo", panel, "alpha_f", long_only=True)
    assert expr_ls == "alpha_f" and expr_lo == "alpha_f"
    assert res_ls["accepted"] and res_ls["long_only"] is None
    assert not res_lo["accepted"] and "weak_long_only" in res_lo["reasons"]
    assert res_lo["long_only"]["val_active_sharpe"] < 0
    assert np.isfinite(res_lo["long_only"]["val_active_dsr"])


def test_critic_long_only_uses_profitable_oriented_direction_not_raw_top_names(tmp_path):
    """3d must evaluate the long side in the direction the LS test found profitable (even when flipped to neg)."""
    # Case A: bottom 25% of raw alpha_f rally strongly -> profitable direction is neg(alpha_f)
    panel_long = _asymmetric_panel(short_only=False, invert=True, seed=43)
    oriented_a, res_a = _assess_expr(tmp_path / "orient_pass", panel_long, "alpha_f", long_only=True)
    assert oriented_a == "neg(alpha_f)"
    assert res_a["accepted"], res_a["reasons"]
    assert res_a["long_only"]["val_active_sharpe"] > 1.0
    assert res_a["long_only"]["val_active_dsr"] > 0.9

    # Case B: top 25% of raw alpha_f crash (short leg of neg(alpha_f)), bottom 25% slightly lag
    panel_short = _asymmetric_panel(short_only=True, invert=True, seed=44)
    oriented_b_ls, res_b_ls = _assess_expr(tmp_path / "orient_ls", panel_short, "alpha_f", long_only=False)
    oriented_b_lo, res_b_lo = _assess_expr(tmp_path / "orient_lo", panel_short, "alpha_f", long_only=True)
    assert oriented_b_ls == "neg(alpha_f)" and oriented_b_lo == "neg(alpha_f)"
    assert res_b_ls["accepted"]
    assert not res_b_lo["accepted"] and "weak_long_only" in res_b_lo["reasons"]
    assert res_b_lo["long_only"]["val_active_sharpe"] < 0


def test_long_only_report_shows_factor_active_sharpe_and_dsr(tmp_path):
    from test_swarm import small_cfg

    from alphaswarm.orchestrator import Swarm
    from alphaswarm.report import write_report

    cfg = small_cfg(tmp_path, rounds=3)
    cfg.portfolio.long_only, cfg.portfolio.top_fraction = True, 0.25
    sw = Swarm(cfg)
    sw.run()
    holdout = sw.evaluate_holdout()
    text = write_report(sw, holdout).read_text(encoding="utf-8")
    assert "LO Active Val SR" in text and "LO Active DSR" in text and "LO Active Test SR" in text
    assert "gated long-only" in text and "long-only active val SR" in text
    assert holdout["factors"] and "long_only" in holdout["factors"][0]
    assert np.isfinite(holdout["factors"][0]["long_only"]["validation"]["sharpe"])
    assert np.isfinite(holdout["factors"][0]["long_only"]["val_dsr"])

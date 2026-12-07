"""Calendar-based rebalancing (daily / weekly / monthly) and share-holding drift between rebalances."""

from __future__ import annotations

import numpy as np
import pytest

from alphaswarm.agents.operations import read_track_record
from alphaswarm.analytics.attribution import capacity_curve, impact_costs, impact_inputs
from alphaswarm.analytics.backtest import (
    BacktestConfig,
    Backtester,
    benchmark_run,
    drift_step,
    drift_weights,
    is_rebalance_bar,
    long_only_weights,
    make_segments,
    rebalance_mask,
    smooth_weights,
)
from alphaswarm.analytics.portfolio import PortfolioSpec, book_weights, portfolio_run
from alphaswarm.config import RunConfig
from alphaswarm.data.panel import MarketPanel, UniverseConfig, build_universe
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.expr.evaluator import Evaluator
from alphaswarm.expr.ops import EvalContext
from alphaswarm.live import build_stack
from alphaswarm.realtime import RealtimeEngine
from alphaswarm.streams import ReplayStream


@pytest.fixture(scope="module")
def market():
    return generate_market(SyntheticConfig(n_assets=80, n_days=500, seed=17))


def test_rebalance_mask_calendar_dates_and_holidays():
    # Week 1: Mon 2024-01-01 is holiday -> Tue Jan 2 starts the week.
    # Week 2: Mon Jan 8 starts the week.
    # Month 2: Thu Feb 1 starts February.
    dates = np.array(
        [
            "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",  # week 1 (Tue-Fri)
            "2024-01-08", "2024-01-09", "2024-01-12",                # week 2 (Mon, Tue, Fri)
            "2024-01-15", "2024-01-31",                              # week 3 & end of Jan
            "2024-02-01", "2024-02-02",                              # Thu Feb 1 (same week as Jan 31, new month)
            "2024-02-05",                                            # Mon Feb 5 (new week)
        ],
        dtype="datetime64[D]",
    )
    assert rebalance_mask(dates, "daily") is None

    wk = rebalance_mask(dates, "weekly")
    assert [str(d) for d in dates[wk]] == [
        "2024-01-02", "2024-01-08", "2024-01-15", "2024-01-31", "2024-02-05"
    ]
    mo = rebalance_mask(dates, "monthly")
    assert [str(d) for d in dates[mo]] == ["2024-01-02", "2024-02-01"]

    for mode, expected in (("weekly", wk), ("monthly", mo)):
        for i in range(1, len(dates)):
            assert is_rebalance_bar(dates[i - 1], dates[i], mode) == bool(expected[i])


@pytest.mark.parametrize("mode", ["weekly", "monthly"])
def test_panel_sliced_at_different_start_rows_rebalances_on_same_dates(market, mode):
    """Rebalance dates depend only on calendar dates, never on row index modulo k."""
    full_mask = rebalance_mask(market.dates, mode)
    full_by_date = {str(d): bool(m) for d, m in zip(market.dates, full_mask)}

    for start in (1, 2, 3, 7, 13, 29):
        sub = market.slice(start, None)
        sub_mask = rebalance_mask(sub.dates, mode)
        # Skip only the opening partial week/month at row 0 (no prior session inside the slice)
        first_new = int(np.flatnonzero(sub_mask[1:])[0]) + 1
        for d, m in zip(sub.dates[first_new:], sub_mask[first_new:]):
            assert bool(m) == full_by_date[str(d)], f"{mode} start={start} date={d}"

    # Verify full-stack target weights also rebalance on the exact same dates across start slices
    uni_cfg = UniverseConfig(min_price=1.0, min_history=20, top_n=60)
    bcfg = BacktestConfig(delay=1, min_assets=10, rebalance=mode)
    spec = PortfolioSpec(["neg(ts_sum(returns, 5))"], [1.0], "equal", 0.0, long_only=True, top_fraction=0.25)

    def target_rebal_dates(panel: MarketPanel):
        uni = build_universe(panel, uni_cfg)
        ctx = EvalContext(universe=uni, groups=panel.groups, min_assets=bcfg.min_assets)
        ev = Evaluator(panel.fields, ctx)
        bt = Backtester(panel.forward_returns(bcfg.delay), uni, ctx, bcfg, dates=panel.dates)
        _, w = book_weights(ev, bt, spec, drift=False)
        changed = np.zeros(panel.T, dtype=bool)
        changed[1:] = np.abs(w[1:] - w[:-1]).sum(axis=1) > 1e-12
        return set(str(d) for d in panel.dates[changed] if d >= market.dates[80])

    ref = target_rebal_dates(market)
    assert len(ref) >= 5
    for start in (1, 3, 9):
        got = target_rebal_dates(market.slice(start, None))
        assert got == ref, f"rebalance dates drifted for start={start} ({mode})"


def test_hold_shares_exact_drift_and_zero_hold_day_cost():
    """Between rebalances, weights drift as w_{t+1} = w_t * (1 + r_t) / (1 + sum(w_t * r_t)) with 0 trades."""
    # Two full weeks (10 trading days), 4 stocks
    dates = np.array(
        [
            "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
            "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12",
        ],
        dtype="datetime64[D]",
    )
    rebal = rebalance_mask(dates, "weekly")
    assert list(np.flatnonzero(rebal)) == [0, 5]

    # Long-only target: equal weight 0.5 in stocks 0 and 1 on week 1; equal weight 0.5 in stocks 2 and 3 on week 2
    w_tgt = np.zeros((10, 4))
    w_tgt[:5, :2] = 0.5
    w_tgt[5:, 2:] = 0.5

    fwd = np.zeros((10, 4))
    fwd[0] = [0.20, -0.10, 0.01, 0.02]  # stock 0 +20%, stock 1 -10% -> portfolio +5%
    fwd[1] = [0.05, 0.10, 0.00, 0.00]
    fwd[2] = [-0.04, 0.02, 0.03, -0.01]
    fwd[3] = [0.00, np.nan, 0.01, 0.01]  # missing return treated as 0%
    fwd[4] = [0.02, 0.02, 0.00, 0.00]

    held, trades, turnover = drift_weights(w_tgt, fwd, rebal)

    # Day 0 (Mon, rebalance): target [0.5, 0.5, 0, 0], turnover = 1.0
    np.testing.assert_allclose(held[0], [0.5, 0.5, 0.0, 0.0], atol=1e-12)
    assert turnover[0] == pytest.approx(1.0)

    # Day 1 (Tue, hold): w_0 * (1 + r_0) / (1 + 0.05) = [0.6 / 1.05, 0.45 / 1.05, 0, 0]
    exp_d1 = np.array([0.5 * 1.20 / 1.05, 0.5 * 0.90 / 1.05, 0.0, 0.0])
    np.testing.assert_allclose(held[1], exp_d1, atol=1e-12)
    assert held[1].sum() == pytest.approx(1.0)  # fully invested long-only stays sum = 1
    assert turnover[1] == 0.0 and not trades[1].any()

    # Verify every hold day matches sequential drift_step and has zero turnover
    cur = held[0]
    for t in range(1, 5):
        cur = drift_step(cur, fwd[t - 1])
        np.testing.assert_allclose(held[t], cur, atol=1e-12)
        assert held[t].sum() == pytest.approx(1.0)
        assert turnover[t] == 0.0 and not trades[t].any()

    # Day 5 (Mon week 2, rebalance): trades from drifted pre-trade weights to [0, 0, 0.5, 0.5]
    pre_d5 = drift_step(held[4], fwd[4])
    np.testing.assert_allclose(held[5], [0.0, 0.0, 0.5, 0.5], atol=1e-12)
    np.testing.assert_allclose(trades[5], np.abs(w_tgt[5] - pre_d5), atol=1e-12)
    assert turnover[5] == pytest.approx(float(np.abs(w_tgt[5] - pre_d5).sum()))
    assert (turnover[6:] == 0.0).all()

    # Hold days pay zero trading cost in Backtester (long-only) and only borrow fee if short
    uni = np.ones((10, 4), dtype=bool)
    ctx = EvalContext(universe=uni, min_assets=2)
    bt_lo = Backtester(fwd, uni, ctx, BacktestConfig(delay=1, cost_bps=20.0, borrow_bps=400.0, min_assets=2,
                                                     rebalance="weekly"), dates=dates)
    run_lo = bt_lo.run(None, weights=w_tgt)
    for t in (1, 2, 3, 4, 6, 7, 8, 9):
        assert run_lo.turnover[t] == 0.0
        assert run_lo.cost[t] == 0.0  # no trades, no shorts

    # Long-short: zero trading cost on hold days, borrow fee charged on drifted short notional
    w_ls = np.zeros((10, 4))
    w_ls[:5] = [0.5, -0.5, 0.0, 0.0]
    w_ls[5:] = [0.0, 0.0, 0.5, -0.5]
    run_ls = bt_lo.run(None, weights=w_ls)
    held_ls, _, _ = drift_weights(w_ls, fwd, rebal)
    rate = 400.0 / 1e4 / 252.0
    for t in (1, 2, 3, 4):
        assert run_ls.turnover[t] == 0.0
        expected_borrow = float(np.maximum(-held_ls[t], 0.0).sum()) * rate
        assert run_ls.cost[t] == pytest.approx(expected_borrow, abs=1e-12)


def test_weekly_rebalancing_cuts_turnover_and_costs_vs_daily(market):
    uni = build_universe(market, UniverseConfig(min_price=1.0, min_history=20))
    ctx = EvalContext(universe=uni, groups=market.groups, min_assets=10)
    ev = Evaluator(market.fields, ctx)
    sig = ev.evaluate(
        __import__("alphaswarm.expr.nodes", fromlist=["parse"]).parse("neg(ts_sum(returns, 5))", ev.fields)
    )
    fwd = market.forward_returns(1)

    bt_d = Backtester(fwd, uni, ctx, BacktestConfig(cost_bps=15.0, min_assets=10, rebalance="daily"), dates=market.dates)
    bt_w = Backtester(fwd, uni, ctx, BacktestConfig(cost_bps=15.0, min_assets=10, rebalance="weekly"), dates=market.dates)
    rd, rw = bt_d.run(sig), bt_w.run(sig)
    sl = slice(60, 480)
    # 5-day reversal refreshes completely across a 5-day gap yet weekly still cuts turnover > 50%
    assert rw.stats(sl)["turnover"] < 0.50 * rd.stats(sl)["turnover"]
    assert float(np.nanmean(rw.cost[sl])) < 0.50 * float(np.nanmean(rd.cost[sl]))
    # 1-day signal turns over nearly every day under daily rebalancing -> ~5x cut under weekly
    sig_fast = -market.fields["returns"]
    rd_f, rw_f = bt_d.run(sig_fast), bt_w.run(sig_fast)
    assert rw_f.stats(sl)["turnover"] < 0.25 * rd_f.stats(sl)["turnover"]
    assert float(np.nanmean(rw_f.cost[sl])) < 0.25 * float(np.nanmean(rd_f.cost[sl]))

    # Benchmark also rebalances weekly with zero turnover on hold days
    bw = benchmark_run(bt_w)
    rebal = bt_w.rebal_mask
    hold_ok = (~rebal) & np.isfinite(bw.turnover)
    assert hold_ok.sum() > 200
    assert (bw.turnover[hold_ok] == 0.0).all()
    assert (bw.cost[hold_ok] == 0.0).all()

    # Impact costs and capacity curve charge zero on hold days when trades are passed
    spec = PortfolioSpec(["neg(ts_sum(returns, 5))"], [1.0], "equal", 0.0, long_only=True, top_fraction=0.25)
    run_p, w_held = portfolio_run(ev, bt_w, spec)
    _, w_tgt = book_weights(ev, bt_w, spec, drift=False)
    _, trades, _ = drift_weights(w_tgt, bt_w._raw_fwd, rebal)
    adv, sigma = impact_inputs(ev)
    icost = impact_costs(w_held, adv, sigma, aum=1e8, fixed_bps=15.0, eta=0.1, trades=trades)
    assert (icost[~rebal] == 0.0).all()
    cap = capacity_curve(ev, w_held, run_p.pnl_gross, sl, fixed_bps=15.0, eta=0.1, trades=trades)
    assert cap["no_impact_sharpe"] == pytest.approx(run_p.stats(sl)["sharpe"], abs=1e-9)


@pytest.mark.parametrize("long_only,halflife,with_risk", [
    (True, 0.0, False),
    (True, 2.0, True),
    (False, 0.0, False),
    (False, 3.0, True),
])
def test_realtime_hold_day_positions_match_backtest_drifted_weights(tmp_path, market, long_only, halflife, with_risk):
    """Real-time engine sends no orders on hold days and its held positions match the backtest's drifted weights."""
    risk = (
        {"target_vol": 0.12, "max_gross": 2.0, "beta_neutral": not long_only, "max_weight": 0.08,
         "model_window": 100, "model_factors": 3, "model_refresh": 10}
        if with_risk else None
    )
    spec_d = {
        "factors": ["neg(ts_sum(returns, 5))", "neg(ts_std(returns, 20))"],
        "weights": [0.6, 0.4],
        "method": "equal",
        "halflife": halflife,
        "risk": risk,
        "long_only": long_only,
        "top_fraction": 0.25,
        "universe": {"min_price": 1.0, "min_history": 20, "top_n": 60},
        "backtest": {"delay": 1, "cost_bps": 15.0, "borrow_bps": 200.0, "min_assets": 10, "rebalance": "weekly"},
    }
    # Full-history batch backtest (reference)
    spec, bcfg, _, ev, bt = build_stack(spec_d, market)
    batch_run, batch_w = portfolio_run(ev, bt, spec)
    rebal_mask = bt.rebal_mask
    assert rebal_mask is not None

    # Pick a start right before a Monday rebalance so the first streamed bar opens a new week
    rebal_idxs = np.flatnonzero(rebal_mask)
    first_rebal = int(rebal_idxs[rebal_idxs >= 250][0])
    start = first_rebal
    stop = start + 40

    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.backtest = BacktestConfig(**spec_d["backtest"])
    cfg.universe = UniverseConfig(**spec_d["universe"])
    cfg.portfolio.long_only = long_only
    cfg.portfolio.top_fraction = 0.25
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    cfg.realtime.monitor_every_bars = 10**6

    eng = RealtimeEngine(cfg, history=market.slice(0, start))
    try:
        eng.state["research"]["every"] = 10**6
        eng._deploy("promoted", spec_d, "test")

        dates_str = [str(d) for d in market.dates]
        realized_weights: dict[str, np.ndarray] = {}
        order_dates: list[str] = []
        hold_dates: list[str] = []

        for ts, bar in ReplayStream(market, start, stop=stop):
            info = eng.on_bar(ts, bar)
            assert info["status"] == "ok"
            d_str = str(ts)[:10]
            idx = dates_str.index(d_str)
            if info["orders"] is not None:
                order_dates.append(d_str)
                assert rebal_mask[idx], f"orders sent on non-rebalance day {d_str}"
            else:
                hold_dates.append(d_str)
                assert not rebal_mask[idx], f"no orders sent on rebalance day {d_str}"
            if info["realized"]:
                # The realized bar corresponds to signal date `idx - 1 - delay`
                sig_d = dates_str[idx - 1 - bcfg.delay]
                realized_weights[sig_d] = eng.last_realized_weights.copy()
    finally:
        eng.close()

    assert len(order_dates) >= 6 and len(hold_dates) >= 20
    rows = read_track_record(tmp_path)
    assert len(rows) >= 30

    # Compare EVERY realized bar (both rebalance days and hold days) after the first rebalance
    # (Skip the very first rebalance's entry turnover because batch already held shares from earlier weeks.)
    second_rebal = int(rebal_idxs[rebal_idxs > first_rebal][0])
    checked_hold = 0
    checked_rebal = 0
    for row in rows:
        i = dates_str.index(row["signal_date"])
        w_rt = realized_weights[row["signal_date"]]
        # Held weights (including exact share drift on hold days) match batch from the very first rebalance
        np.testing.assert_allclose(w_rt, batch_w[i], atol=1e-10, err_msg=f"weights mismatch on {row['signal_date']}")
        assert row["gross"] == pytest.approx(float(batch_run.pnl_gross[i]), abs=1e-9)
        if not rebal_mask[i]:
            assert row["turnover"] == 0.0, f"non-zero turnover on hold day {row['signal_date']}"
            assert row["cost"] == pytest.approx(float(batch_run.cost[i]), abs=1e-9)
            assert row["net"] == pytest.approx(float(batch_run.pnl_net[i]), abs=1e-9)
            checked_hold += 1
        elif i >= second_rebal:
            assert row["turnover"] == pytest.approx(float(batch_run.turnover[i]), abs=1e-9)
            assert row["cost"] == pytest.approx(float(batch_run.cost[i]), abs=1e-9)
            assert row["net"] == pytest.approx(float(batch_run.pnl_net[i]), abs=1e-9)
            checked_rebal += 1
    assert checked_hold >= 20 and checked_rebal >= 4


def test_realtime_rebalance_threshold_still_applies_on_rebalance_days(tmp_path, market):
    spec_d = {
        "factors": ["neg(ts_sum(returns, 5))"],
        "weights": [1.0],
        "method": "equal",
        "halflife": 0.0,
        "long_only": True,
        "top_fraction": 0.25,
        "universe": {"min_price": 1.0, "min_history": 20, "top_n": 60},
        "backtest": {"delay": 1, "cost_bps": 15.0, "min_assets": 10, "rebalance": "weekly"},
    }
    rebal = rebalance_mask(market.dates, "weekly")
    start = int(np.flatnonzero(rebal)[np.flatnonzero(rebal) >= 250][0])

    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.backtest = BacktestConfig(**spec_d["backtest"])
    cfg.universe = UniverseConfig(**spec_d["universe"])
    cfg.realtime.rebalance_threshold = 5.0  # larger than max possible turnover (2.0): skips all rebalances after entry
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    cfg.realtime.monitor_every_bars = 10**6

    eng = RealtimeEngine(cfg, history=market.slice(0, start))
    try:
        eng.state["research"]["every"] = 10**6
        eng._deploy("promoted", spec_d, "test")
        infos = eng.run(ReplayStream(market, start, stop=start + 20))
    finally:
        eng.close()
    sent = [i for i in infos if i["orders"] is not None]
    assert len(sent) == 1, "only initial entry exceeds threshold; subsequent weekly rebalances filtered by threshold"


def test_config_validation_rebalance_and_embargo():
    # Default config valid
    cfg = RunConfig()
    assert cfg.backtest.rebalance == "daily"
    cfg.validate()

    # Unknown rebalance rejected
    bad = RunConfig()
    bad.backtest.rebalance = "biweekly"
    with pytest.raises(ValueError, match="backtest.rebalance"):
        bad.validate()

    # Weekly requires embargo >= delay + 5
    w_bad = RunConfig()
    w_bad.backtest.rebalance = "weekly"
    w_bad.backtest.delay = 1
    w_bad.split.embargo = 5
    with pytest.raises(ValueError, match="split.embargo"):
        w_bad.validate()
    w_bad.split.embargo = 6
    w_bad.validate()

    # Monthly requires embargo >= delay + 21
    m_bad = RunConfig()
    m_bad.backtest.rebalance = "monthly"
    m_bad.backtest.delay = 1
    m_bad.split.embargo = 10
    with pytest.raises(ValueError, match="split.embargo"):
        m_bad.validate()
    m_bad.split.embargo = 22
    m_bad.validate()

    # make_segments respects rebalance holding period
    seg_w = make_segments(500, w_bad.split, delay=1, rebalance="weekly")
    assert seg_w.validation.start - seg_w.train.stop >= 6

    # Backtester requires dates when rebalance != "daily"
    u = np.ones((20, 5), dtype=bool)
    with pytest.raises(ValueError, match="dates"):
        Backtester(np.zeros((20, 5)), u, EvalContext(universe=u, min_assets=2),
                   BacktestConfig(min_assets=2, rebalance="weekly"))

    # configs/nse.toml validates with weekly rebalancing and embargo=10
    nse_cfg = RunConfig.load("configs/nse.toml")
    assert nse_cfg.backtest.rebalance == "weekly"
    assert nse_cfg.split.embargo == 10
    assert nse_cfg.portfolio.long_only is True


def test_daily_rebalance_regression_unchanged(market):
    """rebalance='daily' gives the exact same output with or without dates."""
    uni = build_universe(market, UniverseConfig(min_price=1.0, min_history=20))
    ctx = EvalContext(universe=uni, groups=market.groups, min_assets=10)
    ev = Evaluator(market.fields, ctx)
    sig = ev.evaluate(
        __import__("alphaswarm.expr.nodes", fromlist=["parse"]).parse("neg(ts_sum(returns, 5))", ev.fields)
    )
    fwd = market.forward_returns(1)
    bt_no_dates = Backtester(fwd, uni, ctx, BacktestConfig(min_assets=10))
    bt_daily = Backtester(fwd, uni, ctx, BacktestConfig(min_assets=10, rebalance="daily"), dates=market.dates)
    r1, r2 = bt_no_dates.run(sig), bt_daily.run(sig)
    for field in ("pnl_gross", "cost", "turnover", "ic", "coverage"):
        np.testing.assert_allclose(getattr(r1, field), getattr(r2, field), equal_nan=True, atol=0.0)


def test_next_rebalance_date_calendar_rules():
    from alphaswarm.analytics.backtest import next_rebalance_date

    # Daily: next weekday (including special Sat/Sun sessions rolling to Monday)
    assert next_rebalance_date("2026-12-03", "daily") == "2026-12-04"  # Thu -> Fri
    assert next_rebalance_date("2026-12-04", "daily") == "2026-12-07"  # Fri -> Mon
    assert next_rebalance_date("2026-12-05", "daily") == "2026-12-07"  # Sat -> Mon
    assert next_rebalance_date("2026-12-06", "daily") == "2026-12-07"  # Sun -> Mon

    # Weekly: Monday of the next ISO week
    assert next_rebalance_date("2026-12-07", "weekly") == "2026-12-14"  # Mon -> next Mon
    assert next_rebalance_date("2026-12-09", "weekly") == "2026-12-14"  # Wed -> next Mon
    assert next_rebalance_date("2026-12-11", "weekly") == "2026-12-14"  # Fri -> next Mon

    # Monthly: first weekday of the next calendar month
    assert next_rebalance_date("2026-01-15", "monthly") == "2026-02-02"  # 2026-02-01 is Sun -> Mon
    assert next_rebalance_date("2026-07-15", "monthly") == "2026-08-03"  # 2026-08-01 is Sat -> Mon
    assert next_rebalance_date("2026-12-04", "monthly") == "2027-01-01"  # Dec -> Jan Fri


def test_generate_targets_weekly_hold_day_rebalance_day_and_cli(market, tmp_path, capsys):
    """Weekly generate_targets uses drift=False: zero trades on hold days, exact backtest target on rebalance days."""
    from dataclasses import asdict

    from alphaswarm.analytics.backtest import next_rebalance_date
    from alphaswarm.cli import main
    from alphaswarm.config import RunConfig
    from alphaswarm.live import build_stack, generate_targets, spec_weights
    from alphaswarm.memory import KnowledgeBase

    ucfg = UniverseConfig(min_price=1.0, min_history=20)
    bcfg = BacktestConfig(delay=1, min_assets=10, cost_bps=5.0, rebalance="weekly")
    spec = PortfolioSpec(
        factors=["neg(ts_sum(returns, 5))"],
        weights=[1.0],
        method="equal",
        halflife=5.0,
        long_only=True,
        top_fraction=0.25,
    )
    spec_d = spec.to_dict()
    spec_d["universe"] = asdict(ucfg)
    spec_d["backtest"] = asdict(bcfg)

    state_dir = tmp_path / "weekly_state"
    kb = KnowledgeBase(state_dir)
    kb.portfolio_spec = spec_d
    kb.save()

    spec_loaded, _, _, ev, bt = build_stack(spec_d, market)
    _, w_target = spec_weights(spec_loaded, ev, bt, drift=False)
    _, w_drifted = spec_weights(spec_loaded, ev, bt, drift=True)

    rebal = rebalance_mask(market.dates, "weekly")
    # Pick a weekly rebalance bar well past warm-up that is followed by mid-week hold days.
    t_rebal = next(
        t for t in range(80, market.T - 10)
        if rebal[t] and not rebal[t + 1] and not rebal[t + 2] and np.abs(w_target[t]).sum() > 0
    )
    t_hold = t_rebal + 2  # mid-week hold day (e.g. Wednesday)
    assert not rebal[t_hold]
    # Sanity check: drifted weights really do differ from the rebalance target on the hold day.
    assert np.max(np.abs(w_drifted[t_hold] - w_target[t_rebal])) > 1e-4

    # 1. Rebalance day: matches backtest target, rebalance_day=True, non-zero trade_weight.
    df_rebal = generate_targets(state_dir, market, capital=1e6, as_of=market.dates[t_rebal])
    assert df_rebal.attrs["rebalance_day"] is True
    assert df_rebal.attrs["rebalance"] == "weekly"
    assert df_rebal.attrs["next_rebalance"] == next_rebalance_date(market.dates[t_rebal], "weekly")
    got_rebal = dict(zip(df_rebal["ticker"], df_rebal["weight"]))
    got_trade = dict(zip(df_rebal["ticker"], df_rebal["trade_weight"]))
    expected_rebal = w_target[t_rebal]
    expected_trade = w_target[t_rebal] - w_target[t_rebal - 1]
    for j, ticker in enumerate(market.assets):
        assert got_rebal.get(ticker, 0.0) == pytest.approx(expected_rebal[j], abs=1e-12)
        assert got_trade.get(ticker, 0.0) == pytest.approx(expected_trade[j], abs=1e-12)
    assert df_rebal.attrs["turnover"] > 0.0

    # 2. Mid-week hold day: reports last rebalance target, trade_weight == 0, rebalance_day=False.
    df_hold = generate_targets(state_dir, market, capital=1e6, as_of=market.dates[t_hold])
    assert df_hold.attrs["rebalance_day"] is False
    assert df_hold.attrs["rebalance"] == "weekly"
    assert df_hold.attrs["next_rebalance"] == next_rebalance_date(market.dates[t_hold], "weekly")
    assert df_hold.attrs["turnover"] == 0.0
    assert (df_hold["trade_weight"] == 0.0).all()
    got_hold = dict(zip(df_hold["ticker"], df_hold["weight"]))
    for j, ticker in enumerate(market.assets):
        assert got_hold.get(ticker, 0.0) == pytest.approx(expected_rebal[j], abs=1e-12)

    # 3. Past as_of must not depend on future prices after t_hold (old drift=True leaked fwd returns).
    corrupted = market.slice(0, None)
    rng = np.random.default_rng(99)
    for k, arr in corrupted.fields.items():
        arr[t_hold + 1 :] = arr[t_hold + 1 :] * rng.lognormal(0.0, 0.5, size=arr[t_hold + 1 :].shape)
    df_hold_corrupt = generate_targets(state_dir, corrupted, capital=1e6, as_of=market.dates[t_hold])
    assert df_hold_corrupt.attrs == df_hold.attrs
    np.testing.assert_allclose(df_hold_corrupt["weight"].to_numpy(), df_hold["weight"].to_numpy(), atol=0.0)
    np.testing.assert_allclose(df_hold_corrupt["trade_weight"].to_numpy(), 0.0, atol=0.0)

    # 4. CLI `alphaswarm signals` output reports rebalance_day, next_rebalance, and hold-day guidance.
    csv_path = tmp_path / "market.csv"
    rows = []
    for ti in range(market.T):
        dstr = str(market.dates[ti])
        for j, ticker in enumerate(market.assets):
            rows.append((dstr, ticker, market.close[ti, j], market.fields["volume"][ti, j]))
    import pandas as pd

    pd.DataFrame(rows, columns=["date", "ticker", "close", "volume"]).to_csv(csv_path, index=False)
    cfg = RunConfig()
    cfg.data.source = "csv"
    cfg.data.path = str(csv_path)
    cfg.backtest = bcfg
    cfg.universe = ucfg
    cfg_path = tmp_path / "cfg.json"
    cfg.save(cfg_path)

    assert main(["signals", "--config", str(cfg_path), "--state", str(state_dir),
                 "--as-of", str(market.dates[t_hold])]) == 0
    out_hold = capsys.readouterr().out
    assert "rebalance_day: no" in out_hold
    assert "not a rebalance day: hold your shares, no orders" in out_hold
    assert df_hold.attrs["next_rebalance"] in out_hold

    assert main(["signals", "--config", str(cfg_path), "--state", str(state_dir),
                 "--as-of", str(market.dates[t_rebal])]) == 0
    out_rebal = capsys.readouterr().out
    assert "rebalance_day: yes" in out_rebal
    assert "not a rebalance day" not in out_rebal
    assert df_rebal.attrs["next_rebalance"] in out_rebal

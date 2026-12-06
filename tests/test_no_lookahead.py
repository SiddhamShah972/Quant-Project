"""Property test: nothing computed for day t may depend on data after day t.

Random expressions from the grammar are evaluated on the original data and on
a copy whose future (rows > t0) has been replaced by garbage. Every value up
to t0 must be identical. Same for the universe and the backtest weights.
"""

import numpy as np
import pytest

from alphaswarm.analytics.backtest import BacktestConfig, Backtester
from alphaswarm.data.panel import UniverseConfig, build_universe
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.expr.evaluator import Evaluator
from alphaswarm.expr.grammar import Grammar, GrammarLimits
from alphaswarm.expr.nodes import parse
from alphaswarm.expr.ops import EvalContext


@pytest.fixture(scope="module")
def panels():
    p = generate_market(SyntheticConfig(n_assets=60, n_days=300, seed=5))
    t0 = 200
    rng = np.random.default_rng(0)
    q = p.slice(0, None)
    for k, v in q.fields.items():
        noise = rng.lognormal(0, 1, size=v[t0 + 1 :].shape)
        v[t0 + 1 :] = v[t0 + 1 :] * noise * 3 - 1
    return p, q, t0


def test_universe_is_point_in_time(panels):
    p, q, t0 = panels
    cfg = UniverseConfig(min_price=2, min_history=20, top_n=40)
    a, b = build_universe(p, cfg), build_universe(q, cfg)
    np.testing.assert_array_equal(a[: t0 + 1], b[: t0 + 1])


def test_random_expressions_have_no_lookahead(panels):
    p, q, t0 = panels
    uni = build_universe(p, UniverseConfig(min_history=20))
    ctx_p = EvalContext(universe=uni, groups=p.groups, min_assets=5)
    ctx_q = EvalContext(universe=uni, groups=q.groups, min_assets=5)
    ev_p, ev_q = Evaluator(p.fields, ctx_p), Evaluator(q.fields, ctx_q)
    g = Grammar(field_units=dict(p.field_units), limits=GrammarLimits(max_depth=5, max_size=15), has_groups=True)
    rng = np.random.default_rng(1)
    for _ in range(150):
        node = g.random_tree(rng)
        a = ev_p.evaluate(node)[: t0 + 1]
        b = ev_q.evaluate(node)[: t0 + 1]
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        diff = np.nanmax(np.abs(a - b)) if np.isfinite(a).any() else 0.0
        scale = max(1.0, np.nanmax(np.abs(a)) if np.isfinite(a).any() else 1.0)
        assert same_nan and diff <= 1e-9 * scale, f"look-ahead in {node}: max diff {diff}"


def test_backtest_weights_have_no_lookahead(panels):
    p, q, t0 = panels
    uni = build_universe(p, UniverseConfig(min_history=20))
    ctx = EvalContext(universe=uni, groups=p.groups, min_assets=5)
    cfg = BacktestConfig(min_assets=5)
    node = parse("ts_delta(close, 5)", p.fields)
    sig_p = Evaluator(p.fields, ctx).evaluate(node)
    sig_q = Evaluator(q.fields, ctx).evaluate(node)
    w_p, _ = Backtester(p.forward_returns(1), uni, ctx, cfg).weights(sig_p)
    w_q, _ = Backtester(q.forward_returns(1), uni, ctx, cfg).weights(sig_q)
    np.testing.assert_allclose(w_p[: t0 + 1], w_q[: t0 + 1], atol=1e-12)


def test_forward_returns_alignment():
    p = generate_market(SyntheticConfig(n_assets=10, n_days=120, seed=2))
    r = p.returns()
    fwd = p.forward_returns(delay=1)
    # position decided at close t, executed at close t+1, earns return of t+2
    np.testing.assert_array_equal(fwd[:-2], r[2:])
    assert np.isnan(fwd[-2:]).all()


def test_weekly_rebalance_and_drifted_weights_have_no_lookahead(panels):
    from alphaswarm.analytics.portfolio import PortfolioSpec, book_weights

    p, q, t0 = panels
    uni = build_universe(p, UniverseConfig(min_history=20))
    ctx_p = EvalContext(universe=uni, groups=p.groups, min_assets=5)
    ctx_q = EvalContext(universe=uni, groups=q.groups, min_assets=5)
    cfg = BacktestConfig(delay=1, min_assets=5, rebalance="weekly")
    spec = PortfolioSpec(["ts_delta(close, 5)"], [1.0], "equal", 2.0, long_only=True, top_fraction=0.3)
    ev_p, ev_q = Evaluator(p.fields, ctx_p), Evaluator(q.fields, ctx_q)
    bt_p = Backtester(p.forward_returns(1), uni, ctx_p, cfg, dates=p.dates)
    bt_q = Backtester(q.forward_returns(1), uni, ctx_q, cfg, dates=q.dates)
    # Target decisions up to t0 depend only on data up to t0
    _, tgt_p = book_weights(ev_p, bt_p, spec, drift=False)
    _, tgt_q = book_weights(ev_q, bt_q, spec, drift=False)
    np.testing.assert_allclose(tgt_p[: t0 + 1], tgt_q[: t0 + 1], atol=1e-12)
    # Drifted weights entering execution bar t + delay depend only on returns up to t + delay
    _, held_p = book_weights(ev_p, bt_p, spec, drift=True)
    _, held_q = book_weights(ev_q, bt_q, spec, drift=True)
    np.testing.assert_allclose(held_p[: t0], held_q[: t0], atol=1e-12)

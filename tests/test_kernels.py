"""The compiled (numba) kernels must reproduce the NumPy reference exactly."""

import numpy as np
import pytest

from alphaswarm.analytics.backtest import BacktestConfig, Backtester, smooth_weights
from alphaswarm.data.panel import UniverseConfig, build_universe
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.expr import kernels, ops
from alphaswarm.expr.evaluator import Evaluator
from alphaswarm.expr.grammar import Grammar, GrammarLimits
from alphaswarm.expr.ops import EvalContext

pytestmark = pytest.mark.skipif(not kernels.HAVE_NUMBA, reason="numba not installed")


class backend:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.prev = ops.get_backend()
        ops.set_backend(self.name)

    def __exit__(self, *exc):
        ops.set_backend(self.prev)


def both(fn, *args):
    with backend("numpy"):
        a = fn(*args)
    with backend("numba"):
        b = fn(*args)
    return a, b


def same(a, b, tol=1e-8):
    assert a.shape == b.shape
    na, nb = np.isnan(a), np.isnan(b)
    assert np.array_equal(na, nb), f"NaN pattern differs in {int((na != nb).sum())} cells"
    if (~na).any():
        scale = max(1.0, float(np.nanmax(np.abs(a))))
        assert float(np.nanmax(np.abs(a - b))) <= tol * scale


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    T, N = 400, 37
    x = rng.normal(size=(T, N)).cumsum(axis=0) + 50
    y = rng.lognormal(10, 0.4, size=(T, N))
    for a in (x, y):
        a[rng.random(a.shape) < 0.04] = np.nan
    x[:, :4] = np.round(x[:, :4] / 5)  # ties / plateaus
    x[100:130, 5] = 42.0  # constant stretch (zero variance)
    uni = rng.random((T, N)) > 0.1
    groups = rng.integers(-1, 5, size=N)
    return x, y, uni, groups


@pytest.mark.parametrize("d", [2, 3, 5, 10, 20, 60, 130])
def test_time_series_kernels(data, d):
    x, y, _, _ = data
    ctx = EvalContext()
    for name in ("ts_sum", "ts_mean", "ts_std", "ts_zscore", "ts_rank", "ts_decay", "ts_min", "ts_max"):
        same(*both(ops.OPS[name].fn, ctx, x, d))
    same(*both(ops.ts_corr, ctx, x, y, d))
    same(*both(ops.ts_std, ctx, np.sign(x), d))  # discrete inputs: exact zero variance windows


@pytest.mark.parametrize("with_universe", [True, False])
def test_cross_sectional_kernels(data, with_universe):
    x, _, uni, groups = data
    ctx = EvalContext(universe=uni if with_universe else None, groups=groups, min_assets=5)
    for name in ("cs_rank", "cs_zscore", "cs_demean", "grp_demean"):
        same(*both(ops.OPS[name].fn, ctx, x))


@pytest.mark.parametrize("neutralize", ["sector", "market"])
@pytest.mark.parametrize("rebalance", ["daily", "weekly", "monthly"])
def test_fused_backtest_matches_reference(neutralize, rebalance):
    p = generate_market(SyntheticConfig(n_assets=80, n_days=400, seed=3))
    uni = build_universe(p, UniverseConfig(min_history=20))
    ctx = EvalContext(universe=uni, groups=p.groups, min_assets=10)
    cfg = BacktestConfig(neutralize=neutralize, min_assets=10, rebalance=rebalance)
    sig = ops.ts_delta(ctx, p.fields["close"], 5)
    sig_ties = np.round(sig)
    for s in (sig, sig_ties):
        with backend("numpy"):
            bt = Backtester(p.forward_returns(1), uni, ctx, cfg, dates=p.dates)
            ra, wa = bt.run(s), bt.weights(s)[0]
            rebal = bt.rebal_mask
        with backend("numba"):
            bt = Backtester(p.forward_returns(1), uni, ctx, cfg, dates=p.dates)
            rb, wb = bt.run(s), bt.weights(s)[0]
        for f in ("pnl_gross", "cost", "turnover", "ic", "coverage"):
            same(getattr(ra, f)[:, None], getattr(rb, f)[:, None], 1e-10)
        same(wa, wb, 1e-12)
        same(*both(smooth_weights, wa, 3.0, rebal), 1e-12)


def test_random_expressions_agree_across_backends():
    p = generate_market(SyntheticConfig(n_assets=60, n_days=300, seed=11))
    uni = build_universe(p, UniverseConfig(min_history=20))
    g = Grammar(field_units=dict(p.field_units), limits=GrammarLimits(max_depth=5, max_size=15), has_groups=True)
    rng = np.random.default_rng(5)
    nodes = [g.random_tree(rng) for _ in range(120)]
    with backend("numpy"):
        ev = Evaluator(p.fields, EvalContext(universe=uni, groups=p.groups, min_assets=5))
        ref = [ev.evaluate(n).copy() for n in nodes]
    with backend("numba"):
        ev = Evaluator(p.fields, EvalContext(universe=uni, groups=p.groups, min_assets=5))
        got = [ev.evaluate(n) for n in nodes]
    for n, a, b in zip(nodes, ref, got):
        try:
            same(a, b, 1e-7)
        except AssertionError as exc:
            raise AssertionError(f"{n}: {exc}") from None


def test_screening_on_training_rows_gives_identical_training_stats(tmp_path):
    """Research agents screen on training rows only; the numbers must not change."""
    from alphaswarm.config import RunConfig
    from alphaswarm.orchestrator import Swarm

    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.data.synthetic.n_assets, cfg.data.synthetic.n_days = 80, 700
    sw = Swarm(cfg)
    c = sw.ctx
    tr = c.segments.train
    for expr in ("neg(ts_sum(returns, 5))", "ts_corr(close, volume, 20)", "grp_demean(ts_rank(vwap, 10))"):
        from alphaswarm.analytics.portfolio import factor_signal

        full = c.backtester.run(factor_signal(c.evaluator, expr)).stats(tr)
        screened = c.screen_backtester.run(factor_signal(c.screen_evaluator, expr)).stats(tr)
        for k in ("sharpe", "sharpe_gross", "ic", "turnover", "coverage", "n_days"):
            assert full[k] == pytest.approx(screened[k], rel=1e-12, abs=1e-12), (expr, k)
    sw.bus.close()


def test_time_series_rank_is_robust_to_rounding_noise():
    """Values tied in exact arithmetic must stay tied whatever the summation order."""
    rng = np.random.default_rng(2)
    base = np.repeat(rng.integers(-1, 2, size=(60, 1)).astype(float), 8, axis=1) / 7.0  # includes zeros
    noisy = base * (1 + rng.choice([-1, 0, 1], size=base.shape) * 2e-16) + rng.choice([-1, 0, 1], size=base.shape) * 1e-17
    ctx = EvalContext()
    for be in ("numpy", "numba"):
        with backend(be):
            same(ops.ts_rank(ctx, base, 20), ops.ts_rank(ctx, noisy, 20), 1e-12)


def test_cross_sectional_rank_is_robust_to_rounding_noise():
    rng = np.random.default_rng(4)
    base = np.round(rng.normal(size=(30, 40)) * 3) * 1e8  # large values with exact ties
    noisy = base * (1 + rng.choice([-1, 0, 1], size=base.shape) * 3e-16)
    ctx = EvalContext(min_assets=5)
    for be in ("numpy", "numba"):
        with backend(be):
            same(ops.cs_rank(ctx, base), ops.cs_rank(ctx, noisy), 1e-12)

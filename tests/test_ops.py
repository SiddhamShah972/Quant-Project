"""Operators must match straightforward pandas reference implementations."""

import numpy as np
import pandas as pd
import pytest

from alphaswarm.expr import ops
from alphaswarm.expr.ops import EvalContext


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(300, 9)).cumsum(axis=0) + 100.0
    y = rng.lognormal(10, 0.5, size=(300, 9))
    x[rng.random(x.shape) < 0.03] = np.nan
    y[rng.random(y.shape) < 0.03] = np.nan
    return x, y


def _cmp(got, ref, tol=1e-8):
    assert got.shape == ref.shape
    assert np.array_equal(np.isnan(got), np.isnan(ref)), "NaN pattern differs"
    if np.isfinite(ref).any():
        assert np.nanmax(np.abs(got - ref)) < tol


CTX = EvalContext()


@pytest.mark.parametrize("d", [2, 3, 5, 10, 20, 37, 60])
def test_rolling_against_pandas(data, d):
    x, y = data
    df, dy = pd.DataFrame(x), pd.DataFrame(y)
    _cmp(ops.ts_mean(CTX, x, d), df.rolling(d).mean().to_numpy())
    _cmp(ops.ts_sum(CTX, x, d), df.rolling(d).sum().to_numpy(), 1e-7)
    _cmp(ops.ts_min(CTX, x, d), df.rolling(d).min().to_numpy())
    _cmp(ops.ts_max(CTX, x, d), df.rolling(d).max().to_numpy())
    _cmp(ops.ts_delay(CTX, x, d), df.shift(d).to_numpy())
    _cmp(ops.ts_delta(CTX, x, d), (df - df.shift(d)).to_numpy())
    w = np.arange(1, d + 1, dtype=float)
    _cmp(ops.ts_decay(CTX, x, d), df.rolling(d).apply(lambda a: (a * w).sum() / w.sum(), raw=True).to_numpy(), 1e-7)
    ref_rank = df.rolling(d).apply(
        lambda a: ((a[:-1] < a[-1]).sum() + 0.5 * (a[:-1] == a[-1]).sum()) / (d - 1) - 0.5, raw=True
    ).to_numpy()
    _cmp(ops.ts_rank(CTX, x, d), ref_rank)
    if d >= 3:
        _cmp(ops.ts_std(CTX, x, d), df.rolling(d).std().to_numpy(), 1e-6)
        z = (df - df.rolling(d).mean()) / df.rolling(d).std()
        _cmp(ops.ts_zscore(CTX, x, d), z.to_numpy(), 1e-6)
        _cmp(ops.ts_corr(CTX, x, y, d), df.rolling(d).corr(dy).to_numpy(), 1e-6)


def test_cross_sectional_against_pandas(data):
    x, _ = data
    rng = np.random.default_rng(1)
    xt = x.copy()
    xt[:, :3] = np.round(xt[:, :3] / 10)  # create ties
    uni = rng.random(x.shape) > 0.1
    ctx = EvalContext(universe=uni, min_assets=3)
    xm = pd.DataFrame(np.where(uni, xt, np.nan))
    r = xm.rank(axis=1, method="average")
    ref_rank = (r.sub(1).div((r.notna().sum(axis=1) - 1).clip(lower=1), axis=0) - 0.5).to_numpy().copy()
    ref_rank[(xm.notna().sum(axis=1) < 3).to_numpy()] = np.nan
    _cmp(ops.cs_rank(ctx, xt), ref_rank, 1e-12)
    ref_z = xm.sub(xm.mean(axis=1), axis=0).div(xm.std(axis=1), axis=0).to_numpy().copy()
    _cmp(ops.cs_zscore(ctx, xt), ref_z, 1e-9)
    _cmp(ops.cs_demean(ctx, xt), xm.sub(xm.mean(axis=1), axis=0).to_numpy(), 1e-9)


def test_group_demean():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 12))
    groups = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, -1, 1])
    ctx = EvalContext(groups=groups, min_assets=2)
    out = ops.grp_demean(ctx, x)
    for g in (0, 1, 2):
        cols = groups == g
        np.testing.assert_allclose(out[:, cols], x[:, cols] - x[:, cols].mean(axis=1, keepdims=True), atol=1e-12)
    assert np.isnan(out[:, groups == -1]).all()


def test_operators_never_mutate_inputs_and_never_return_inf(data):
    x, y = data
    xc, yc = x.copy(), y.copy()
    ctx = EvalContext(universe=np.isfinite(x), groups=np.arange(x.shape[1]) % 3, min_assets=2)
    for name, spec in ops.OPS.items():
        args = [x, y][: spec.arity]
        out = spec.fn(ctx, *args, 10) if spec.has_window else spec.fn(ctx, *args)
        assert out.shape == x.shape, name
        assert not np.isinf(out).any(), name
        assert out is not x and out is not y, name
    np.testing.assert_array_equal(x, xc)
    np.testing.assert_array_equal(y, yc)


def test_division_by_zero_is_nan():
    x = np.ones((5, 3))
    y = np.zeros((5, 3))
    assert np.isnan(ops.op_div(CTX, x, y)).all()

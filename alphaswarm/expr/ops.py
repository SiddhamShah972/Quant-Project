"""Vectorised, NaN-aware operators over (T x N) panels.

Every operator:
  * takes ``float64`` arrays shaped ``(dates, assets)`` and returns a *new* array
    (inputs are never mutated, so cached results can be shared safely);
  * only uses information available at or before row ``t`` to produce row ``t``
    (no look-ahead; this is enforced by ``tests/test_no_lookahead.py``);
  * returns ``NaN`` where a value is undefined (warm-up, missing data, division
    by zero) instead of ``inf`` or garbage.

Rolling statistics are O(T*N) via cumulative sums; data are first shifted by the
first observed value of each column (information available from the start) to
keep the sums numerically well conditioned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

__all__ = ["EvalContext", "OpSpec", "OPS", "UNITS", "MAX_WINDOW"]

MAX_WINDOW = 252
UNITS = ("price", "volume", "dimensionless")


@dataclass
class EvalContext:
    """Cross-sectional context shared by all operators."""

    universe: np.ndarray | None = None  # (T, N) bool, tradable assets
    groups: np.ndarray | None = None  # (N,) int group codes, -1 = unknown
    min_assets: int = 5
    _onehot: np.ndarray | None = field(default=None, init=False, repr=False)
    _cols: np.ndarray | None = field(default=None, init=False, repr=False)

    def group_columns(self) -> np.ndarray:
        """Column of each asset in :meth:`onehot` (-1 for unknown group)."""
        if self._cols is None:
            g = np.asarray(self.groups)
            col = np.full(g.shape[0], -1)
            for j, c in enumerate(np.unique(g[g >= 0])):
                col[g == c] = j
            self._cols = col
        return self._cols

    def onehot(self) -> np.ndarray | None:
        if self.groups is None:
            return None
        if self._onehot is None:
            g = np.asarray(self.groups)
            codes = np.unique(g[g >= 0])
            oh = np.zeros((g.shape[0], codes.shape[0]))
            for j, c in enumerate(codes):
                oh[g == c, j] = 1.0
            self._onehot = oh
        return self._onehot


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _clean(x: np.ndarray) -> np.ndarray:
    x[~np.isfinite(x)] = np.nan
    return x


def _nan_like(x: np.ndarray) -> np.ndarray:
    return np.full(x.shape, np.nan)


def _first_valid(x: np.ndarray) -> np.ndarray:
    valid = np.isfinite(x)
    idx = valid.argmax(axis=0)
    first = x[idx, np.arange(x.shape[1])]
    return np.where(valid.any(axis=0), first, 0.0)


def _roll(a: np.ndarray, d: int) -> np.ndarray:
    """Trailing window sum of a zero-filled array."""
    c = np.cumsum(a, axis=0)
    out = c.copy()
    if d < a.shape[0]:
        out[d:] -= c[:-d]
    return out


def _shift(x: np.ndarray, d: int) -> np.ndarray:
    out = _nan_like(x)
    if d < x.shape[0]:
        out[d:] = x[:-d] if d > 0 else x
    return out


def _cs_input(ctx: EvalContext, x: np.ndarray) -> np.ndarray:
    if ctx.universe is not None:
        return np.where(ctx.universe, x, np.nan)
    return x


def _enough_assets(ctx: EvalContext, valid: np.ndarray) -> np.ndarray:
    return valid.sum(axis=1) >= ctx.min_assets


# --------------------------------------------------------------------------
# element-wise
# --------------------------------------------------------------------------


def op_add(ctx, x, y):
    return _clean(x + y)


def op_sub(ctx, x, y):
    return _clean(x - y)


def op_mul(ctx, x, y):
    return _clean(x * y)


def op_div(ctx, x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = x / np.where(np.abs(y) < 1e-12, np.nan, y)
    return _clean(out)


def op_neg(ctx, x):
    return -x


def op_abs(ctx, x):
    return np.abs(x)


def op_sign(ctx, x):
    return np.sign(x)


def op_slog(ctx, x):
    return np.sign(x) * np.log1p(np.abs(x))


# --------------------------------------------------------------------------
# time-series (trailing windows)
# --------------------------------------------------------------------------


def ts_delay(ctx, x, d):
    return _shift(x, d)


def ts_delta(ctx, x, d):
    return _clean(x - _shift(x, d))


def ts_sum(ctx, x, d):
    valid = np.isfinite(x)
    c0 = _first_valid(x)
    xz = np.where(valid, x - c0, 0.0)
    s = _roll(xz, d) + d * c0
    n = _roll(valid.astype(np.float64), d)
    s[n < d - 0.5] = np.nan
    return _clean(s)


def ts_mean(ctx, x, d):
    return ts_sum(ctx, x, d) / d


def _rolling_var(x: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(x)
    xc = np.where(valid, x - _first_valid(x), 0.0)
    s1 = _roll(xc, d)
    s2 = _roll(xc * xc, d)
    n = _roll(valid.astype(np.float64), d)
    var = (s2 - s1 * s1 / d) / (d - 1)
    full = n >= d - 0.5
    # treat numerically-zero variance as exactly zero
    tiny = var <= 1e-10 * np.maximum(s2 / d, 1e-300)
    var = np.where(tiny, 0.0, np.maximum(var, 0.0))
    return var, full, s1 / d


def ts_std(ctx, x, d):
    if d < 2:
        return _nan_like(x)
    var, full, _ = _rolling_var(x, d)
    out = np.sqrt(var)
    out[~full] = np.nan
    return out


def ts_zscore(ctx, x, d):
    if d < 2:
        return _nan_like(x)
    var, full, mean_c = _rolling_var(x, d)
    centred = x - _first_valid(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (centred - mean_c) / np.sqrt(var)
    out[~full | (var <= 0)] = np.nan
    return _clean(out)


def ts_rank(ctx, x, d):
    """Rank of today's value inside the trailing window, centred to [-0.5, 0.5]."""
    if d < 2:
        return _nan_like(x)
    T = x.shape[0]
    valid = np.isfinite(x)
    full = _roll(valid.astype(np.float64), d) >= d - 0.5
    lt = np.zeros(x.shape, dtype=np.float64)
    le = np.zeros(x.shape, dtype=np.float64)
    for k in range(1, min(d, T)):
        past, cur = x[:-k], x[k:]
        lt[k:] += past < cur
        le[k:] += past <= cur
    out = (lt + le) / (2.0 * (d - 1)) - 0.5
    out[~full] = np.nan
    return out


def ts_decay(ctx, x, d):
    """Linearly-decaying weighted mean (weight d for today, 1 for d-1 days ago).

    Uses sum_j (j - (t-d)) x_j = (C2_t - C2_{t-d}) - (t-d) (C1_t - C1_{t-d}) with
    C1 = cumsum(x), C2 = cumsum(j * x), so the cost does not depend on ``d``.
    """
    T = x.shape[0]
    valid = np.isfinite(x)
    c0 = _first_valid(x)
    xz = np.where(valid, x - c0, 0.0)
    j = np.arange(T, dtype=np.float64)[:, None]
    s1 = _roll(xz, d)
    s2 = _roll(xz * j, d)
    base = j - d  # (t - d) for each row
    wsum = s2 - base * s1
    n = _roll(valid.astype(np.float64), d)
    out = wsum / (d * (d + 1) / 2.0) + c0
    out[n < d - 0.5] = np.nan
    return _clean(out)


def _ts_extreme(x, d, fn):
    """Trailing-window min/max in O(log d) passes (sparse-table doubling).

    NaN anywhere in the window propagates (np.minimum / np.maximum semantics),
    and the first d-1 rows are NaN.
    """
    T = x.shape[0]
    if d <= 1:
        return x.copy()
    cur, p = x.copy(), 1
    while 2 * p <= d:
        nxt = cur.copy()
        nxt[p:] = fn(cur[p:], cur[:-p]) if p < T else nxt[p:]
        nxt[: min(p, T)] = np.nan
        cur, p = nxt, 2 * p
    out = cur.copy()
    off = d - p
    if off > 0:
        out[off:] = fn(cur[off:], cur[:-off]) if off < T else out[off:]
    out[: min(d - 1, T)] = np.nan
    return out


def ts_min(ctx, x, d):
    return _ts_extreme(x, d, np.minimum)


def ts_max(ctx, x, d):
    return _ts_extreme(x, d, np.maximum)


def ts_corr(ctx, x, y, d):
    if d < 3:
        return _nan_like(x)
    valid = np.isfinite(x) & np.isfinite(y)
    xc = np.where(valid, x - _first_valid(np.where(valid, x, np.nan)), 0.0)
    yc = np.where(valid, y - _first_valid(np.where(valid, y, np.nan)), 0.0)
    n = _roll(valid.astype(np.float64), d)
    sx, sy = _roll(xc, d), _roll(yc, d)
    sxx, syy, sxy = _roll(xc * xc, d), _roll(yc * yc, d), _roll(xc * yc, d)
    vx = sxx - sx * sx / d
    vy = syy - sy * sy / d
    cov = sxy - sx * sy / d
    bad = (n < d - 0.5) | (vx <= 1e-9 * np.maximum(sxx, 1e-300)) | (vy <= 1e-9 * np.maximum(syy, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = cov / np.sqrt(vx * vy)
    out[bad] = np.nan
    return np.clip(_clean(out), -1.0, 1.0)


# --------------------------------------------------------------------------
# cross-sectional (restricted to the tradable universe)
# --------------------------------------------------------------------------


def cs_rank(ctx, x):
    """Tie-aware cross-sectional rank, centred to [-0.5, 0.5].

    Missing values are filled with +inf before sorting (NumPy sorts NaN-laden
    rows ~5x slower) and excluded from tie detection.
    """
    T, N = x.shape
    valid = np.isfinite(x)
    if ctx.universe is not None:
        valid &= ctx.universe
    xf = np.where(valid, x, np.inf)
    order = np.argsort(xf, axis=1)  # quicksort; ties are averaged below
    rows = np.arange(T)[:, None]
    ranks = np.empty((T, N))
    cnt = valid.sum(axis=1, keepdims=True)
    s = np.take_along_axis(xf, order, axis=1)
    if N > 1:
        eq = s[:, 1:] == s[:, :-1]
        eq &= np.arange(1, N) < cnt  # only ties between valid values
    else:
        eq = np.zeros((T, 0), bool)
    if eq.any():
        idx = np.broadcast_to(np.arange(N), (T, N))
        brk = ~eq
        start = np.concatenate([np.ones((T, 1), bool), brk], axis=1)
        end = np.concatenate([brk, np.ones((T, 1), bool)], axis=1)
        first = np.maximum.accumulate(np.where(start, idx, 0), axis=1)
        last = np.minimum.accumulate(np.where(end, idx, N - 1)[:, ::-1], axis=1)[:, ::-1]
        ranks[rows, order] = (first + last) / 2.0
    else:
        ranks[rows, order] = np.arange(N, dtype=np.float64)
    out = ranks / np.maximum(cnt - 1, 1) - 0.5
    out[~valid] = np.nan
    out[cnt[:, 0] < ctx.min_assets] = np.nan
    return out


def cs_demean(ctx, x):
    x = _cs_input(ctx, x)
    valid = np.isfinite(x)
    n = valid.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.where(valid, x, 0.0).sum(axis=1, keepdims=True) / n
    out = x - mu
    out[~_enough_assets(ctx, valid)] = np.nan
    return _clean(out)


def cs_zscore(ctx, x):
    x = _cs_input(ctx, x)
    valid = np.isfinite(x)
    n = valid.sum(axis=1, keepdims=True)
    xz = np.where(valid, x, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = xz.sum(axis=1, keepdims=True) / n
        dev = np.where(valid, x - mu, 0.0)
        sd = np.sqrt((dev * dev).sum(axis=1, keepdims=True) / np.maximum(n - 1, 1))
        out = (x - mu) / np.where(sd > 1e-12, sd, np.nan)
    out[~_enough_assets(ctx, valid)] = np.nan
    return _clean(out)


def grp_demean(ctx, x):
    """Subtract the group (e.g. sector) mean; falls back to cs_demean without groups."""
    oh = ctx.onehot()
    if oh is None or oh.shape[1] == 0:
        return cs_demean(ctx, x)
    x = _cs_input(ctx, x)
    valid = np.isfinite(x)
    sums = np.where(valid, x, 0.0) @ oh
    cnts = valid.astype(np.float64) @ oh
    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums / cnts
    col = ctx.group_columns()
    known = col >= 0
    if known.all():
        out = x - means[:, col]
    else:
        out = np.full_like(x, np.nan)
        out[:, known] = x[:, known] - means[:, col[known]]
    out[~_enough_assets(ctx, valid)] = np.nan
    return _clean(out)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

UnitRule = Callable[..., "str | None"]


def _keep(u, *_):
    return u


def _dimless(*_):
    return "dimensionless"


def _same(u1, u2):
    return u1 if u1 == u2 else None


def _mul(u1, u2):
    if u1 == "dimensionless":
        return u2
    if u2 == "dimensionless":
        return u1
    return None


def _div(u1, u2):
    if u1 == u2:
        return "dimensionless"
    if u2 == "dimensionless":
        return u1
    return None


@dataclass(frozen=True)
class OpSpec:
    name: str
    arity: int  # number of expression children
    has_window: bool
    kind: str  # "elem" | "ts" | "cs"
    fn: Callable
    unit: UnitRule
    family: str  # used for priors / feedback ("smooth", "rank", "arith", ...)


def _spec(name, arity, has_window, kind, fn, unit, family):
    return name, OpSpec(name, arity, has_window, kind, fn, unit, family)


OPS: dict[str, OpSpec] = dict(
    [
        _spec("add", 2, False, "elem", op_add, _same, "arith"),
        _spec("sub", 2, False, "elem", op_sub, _same, "arith"),
        _spec("mul", 2, False, "elem", op_mul, _mul, "arith"),
        _spec("div", 2, False, "elem", op_div, _div, "arith"),
        _spec("neg", 1, False, "elem", op_neg, _keep, "arith"),
        _spec("abs", 1, False, "elem", op_abs, _keep, "arith"),
        _spec("sign", 1, False, "elem", op_sign, _dimless, "nonlinear"),
        _spec("slog", 1, False, "elem", op_slog, _dimless, "nonlinear"),
        _spec("ts_delay", 1, True, "ts", ts_delay, _keep, "lag"),
        _spec("ts_delta", 1, True, "ts", ts_delta, _keep, "change"),
        _spec("ts_sum", 1, True, "ts", ts_sum, _keep, "smooth"),
        _spec("ts_mean", 1, True, "ts", ts_mean, _keep, "smooth"),
        _spec("ts_decay", 1, True, "ts", ts_decay, _keep, "smooth"),
        _spec("ts_std", 1, True, "ts", ts_std, _keep, "risk"),
        _spec("ts_zscore", 1, True, "ts", ts_zscore, _dimless, "normalise"),
        _spec("ts_rank", 1, True, "ts", ts_rank, _dimless, "normalise"),
        _spec("ts_min", 1, True, "ts", ts_min, _keep, "extreme"),
        _spec("ts_max", 1, True, "ts", ts_max, _keep, "extreme"),
        _spec("ts_corr", 2, True, "ts", ts_corr, lambda *_: "dimensionless", "dependence"),
        _spec("cs_rank", 1, False, "cs", cs_rank, _dimless, "rank"),
        _spec("cs_zscore", 1, False, "cs", cs_zscore, _dimless, "rank"),
        _spec("cs_demean", 1, False, "cs", cs_demean, _keep, "neutralise"),
        _spec("grp_demean", 1, False, "cs", grp_demean, _keep, "neutralise"),
    ]
)

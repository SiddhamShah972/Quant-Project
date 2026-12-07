"""Compiled multicore kernels (numba) for the hot paths.

Each kernel reproduces the NumPy reference implementation in
:mod:`alphaswarm.expr.ops` / :mod:`alphaswarm.analytics.backtest` (same NaN
rules, same tie handling, same thresholds); ``tests/test_kernels.py`` checks
the two agree. Differences from the NumPy versions are purely about speed:

* rolling statistics are single-pass sliding updates (O(T*N), independent of
  the window), re-synchronised exactly at intervals to bound rounding drift;
* time-series kernels run columns in parallel, cross-sectional kernels rows;
* the backtest is one fused pass (rank -> sector demean -> weights -> P&L ->
  IC -> coverage) instead of a chain of full-array NumPy temporaries.

If numba is not installed everything falls back to NumPy transparently.
"""

from __future__ import annotations

import numpy as np

try:  # optional dependency
    from numba import njit, prange

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False

__all__ = ["HAVE_NUMBA", "warmup"]

_RESYNC = 128  # exact recomputation interval for sliding statistics


def _ensure_writable_cache() -> None:
    """``cache=True`` needs a writable numba cache directory when the kernels are defined.

    On a read-only filesystem (a hardened container) use a fresh private temporary
    directory, seeded with the precompiled cache so start-up stays warm. Never a
    predictable shared path: numba cache files are pickles, and a directory another
    user could create first would let them run code in this process.
    """
    import os
    import shutil
    import tempfile

    from numba.core import config

    def writable(d: str) -> bool:
        try:
            os.makedirs(d, exist_ok=True)
            tempfile.TemporaryFile(dir=d).close()
            return True
        except OSError:
            return False

    current = config.CACHE_DIR
    if current and writable(current):
        return
    if not current:  # numba's own fallbacks: next to the source, then the user's cache directory
        if writable(os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__")):
            return
        try:
            from numba.misc.appdirs import AppDirs

            if writable(AppDirs(appname="numba", appauthor=False).user_cache_dir):
                return
        except ImportError:  # pragma: no cover - layout of other numba versions
            pass
    try:
        alt = tempfile.mkdtemp(prefix="alphaswarm-numba-")  # 0700, unique
    except OSError:
        return  # nowhere writable: numba reports it
    if current and os.path.isdir(current):
        try:
            shutil.copytree(current, alt, dirs_exist_ok=True)
        except OSError:
            pass
    config.CACHE_DIR = alt


if HAVE_NUMBA:
    _ensure_writable_cache()
    _jit = dict(cache=True, nogil=True)

    # ------------------------------------------------------------------
    # time series (parallel over assets)
    # ------------------------------------------------------------------
    @njit(parallel=True, **_jit)
    def ts_sum(x, d):
        T, N = x.shape
        out = np.full((T, N), np.nan)
        for j in prange(N):
            s = 0.0
            cnt = 0
            for t in range(T):
                v = x[t, j]
                if np.isfinite(v):
                    s += v
                    cnt += 1
                if t >= d:
                    u = x[t - d, j]
                    if np.isfinite(u):
                        s -= u
                        cnt -= 1
                if t % _RESYNC == 0 and cnt > 0:
                    s = 0.0
                    for k in range(max(0, t - d + 1), t + 1):
                        if np.isfinite(x[k, j]):
                            s += x[k, j]
                if cnt == d:
                    out[t, j] = s
        return out

    @njit(parallel=True, **_jit)
    def ts_moments(x, d, zscore):
        """Rolling sample std (zscore=False) or z-score of today's value (zscore=True)."""
        T, N = x.shape
        out = np.full((T, N), np.nan)
        for j in prange(N):
            cnt = 0
            ok = False
            mean = 0.0
            m2 = 0.0
            for t in range(T):
                v = x[t, j]
                if np.isfinite(v):
                    cnt += 1
                if t >= d and np.isfinite(x[t - d, j]):
                    cnt -= 1
                if cnt < d:
                    ok = False
                    continue
                # small windows: exact two-pass every step (a sliding update would carry
                # rounding error from earlier, larger-variance windows into tiny ones)
                if (not ok) or d <= 16 or t % _RESYNC == 0:
                    s = 0.0
                    for k in range(t - d + 1, t + 1):
                        s += x[k, j]
                    mean = s / d
                    m2 = 0.0
                    for k in range(t - d + 1, t + 1):
                        e = x[k, j] - mean
                        m2 += e * e
                    ok = True
                else:
                    old = x[t - d, j]
                    nm = mean + (v - old) / d
                    m2 += (v - old) * (v - nm + old - mean)
                    mean = nm
                var = m2 / (d - 1)
                if var <= 1e-13 * (abs(var) + mean * mean) or var < 0.0:
                    var = 0.0
                if zscore:
                    if var > 0.0:
                        out[t, j] = (v - mean) / np.sqrt(var)
                else:
                    out[t, j] = np.sqrt(var)
        return out

    @njit(parallel=True, **_jit)
    def ts_corr(x, y, d):
        T, N = x.shape
        out = np.full((T, N), np.nan)
        for j in prange(N):
            cnt = 0
            for t in range(T):
                if np.isfinite(x[t, j]) and np.isfinite(y[t, j]):
                    cnt += 1
                if t >= d and np.isfinite(x[t - d, j]) and np.isfinite(y[t - d, j]):
                    cnt -= 1
                if cnt < d:
                    continue
                # exact two-pass per window keeps the result identical to the reference
                sx = 0.0
                sy = 0.0
                for k in range(t - d + 1, t + 1):
                    sx += x[k, j]
                    sy += y[k, j]
                mx = sx / d
                my = sy / d
                cxx = 0.0
                cyy = 0.0
                cxy = 0.0
                for k in range(t - d + 1, t + 1):
                    a = x[k, j] - mx
                    b = y[k, j] - my
                    cxx += a * a
                    cyy += b * b
                    cxy += a * b
                if cxx <= 1e-12 * (cxx + d * mx * mx) or cyy <= 1e-12 * (cyy + d * my * my):
                    continue
                c = cxy / np.sqrt(cxx * cyy)
                out[t, j] = min(1.0, max(-1.0, c))
        return out

    @njit(parallel=True, **_jit)
    def ts_rank(x, d):
        T, N = x.shape
        out = np.full((T, N), np.nan)
        denom = 2.0 * (d - 1)
        for j in prange(N):
            cnt = 0
            for t in range(T):
                if np.isfinite(x[t, j]):
                    cnt += 1
                if t >= d and np.isfinite(x[t - d, j]):
                    cnt -= 1
                if cnt < d:
                    continue
                v = x[t, j]
                lt = 0
                le = 0
                scale = 0.0
                for k in range(t - d + 1, t + 1):
                    scale = max(scale, abs(x[k, j]))
                tol = 1e-12 * scale  # ties up to floating-point noise relative to the window
                for k in range(t - d + 1, t):
                    u = x[k, j]
                    if u < v - tol:
                        lt += 1
                    if u <= v + tol:
                        le += 1
                out[t, j] = (lt + le) / denom - 0.5
        return out

    @njit(parallel=True, **_jit)
    def ts_extreme(x, d, is_max):
        T, N = x.shape
        out = np.full((T, N), np.nan)
        for j in prange(N):
            cnt = 0
            for t in range(T):
                if np.isfinite(x[t, j]):
                    cnt += 1
                if t >= d and np.isfinite(x[t - d, j]):
                    cnt -= 1
                if cnt < d:
                    continue
                m = x[t, j]
                for k in range(t - d + 1, t):
                    u = x[k, j]
                    if (is_max and u > m) or ((not is_max) and u < m):
                        m = u
                out[t, j] = m
        return out

    @njit(parallel=True, **_jit)
    def ts_decay(x, d):
        """Linearly-weighted mean: W_t = W_{t-1} + d*x_t - P_{t-1} (P = plain window sum)."""
        T, N = x.shape
        out = np.full((T, N), np.nan)
        wsum = d * (d + 1) / 2.0
        for j in prange(N):
            cnt = 0
            ok = False
            W = 0.0
            P = 0.0
            for t in range(T):
                v = x[t, j]
                if np.isfinite(v):
                    cnt += 1
                if t >= d and np.isfinite(x[t - d, j]):
                    cnt -= 1
                if cnt < d:
                    ok = False
                    continue
                if (not ok) or t % _RESYNC == 0:
                    W = 0.0
                    P = 0.0
                    for k in range(d):
                        W += (d - k) * x[t - k, j]
                        P += x[t - k, j]
                    ok = True
                else:
                    W = W + d * v - P
                    P = P + v - x[t - d, j]
                out[t, j] = W / wsum
        return out

    # ------------------------------------------------------------------
    # cross section (parallel over dates)
    # ------------------------------------------------------------------
    @njit(**_jit)
    def _rank_row(xrow, urow, has_uni, out_row):
        """Average-tie ranks of valid entries, centred to [-0.5, 0.5]. Returns #valid.

    ``urow`` is always a full row (all True when there is no universe), which
    keeps numba's types simple inside parallel loops.
    """
        N = xrow.shape[0]
        idx = np.empty(N, np.int64)
        vals = np.empty(N)
        m = 0
        for j in range(N):
            v = xrow[j]
            if np.isfinite(v) and ((not has_uni) or urow[j]):
                idx[m] = j
                vals[m] = v
                m += 1
        if m == 0:
            return 0
        order = np.argsort(vals[:m])
        denom = max(m - 1, 1)
        scale = 0.0
        for q in range(m):
            scale = max(scale, abs(vals[q]))
        tol = 1e-12 * scale  # ties up to floating-point noise, as in the NumPy reference
        i = 0
        while i < m:
            k = i
            while k + 1 < m and vals[order[k + 1]] - vals[order[k]] <= tol:
                k += 1
            r = (i + k) / 2.0 / denom - 0.5
            for q in range(i, k + 1):
                out_row[idx[order[q]]] = r
            i = k + 1
        return m

    @njit(parallel=True, **_jit)
    def cs_rank(x, uni, has_uni, min_assets):
        T, N = x.shape
        out = np.full((T, N), np.nan)
        for t in prange(T):
            row = np.full(N, np.nan)
            m = _rank_row(x[t], uni[t], has_uni, row)
            if m >= min_assets:
                out[t] = row
        return out

    @njit(parallel=True, **_jit)
    def cs_moments(x, uni, has_uni, min_assets, mode):
        """mode 0: demean, mode 1: z-score (ddof 1)."""
        T, N = x.shape
        out = np.full((T, N), np.nan)
        for t in prange(T):
            n = 0
            s = 0.0
            for j in range(N):
                v = x[t, j]
                if np.isfinite(v) and ((not has_uni) or uni[t, j]):
                    n += 1
                    s += v
            if n < min_assets or n == 0:
                continue
            mu = s / n
            sd = 1.0
            if mode == 1:
                ss = 0.0
                for j in range(N):
                    v = x[t, j]
                    if np.isfinite(v) and ((not has_uni) or uni[t, j]):
                        ss += (v - mu) * (v - mu)
                sd = np.sqrt(ss / max(n - 1, 1))
                if sd <= 1e-12:
                    continue
            for j in range(N):
                v = x[t, j]
                if np.isfinite(v) and ((not has_uni) or uni[t, j]):
                    out[t, j] = (v - mu) / sd
        return out

    @njit(parallel=True, **_jit)
    def grp_demean(x, uni, has_uni, gcol, n_groups, min_assets):
        T, N = x.shape
        out = np.full((T, N), np.nan)
        for t in prange(T):
            sums = np.zeros(n_groups)
            cnts = np.zeros(n_groups)
            n = 0
            for j in range(N):
                v = x[t, j]
                if np.isfinite(v) and ((not has_uni) or uni[t, j]):
                    n += 1
                    g = gcol[j]
                    if g >= 0:
                        sums[g] += v
                        cnts[g] += 1.0
            if n < min_assets:
                continue
            for j in range(N):
                v = x[t, j]
                g = gcol[j]
                if g >= 0 and np.isfinite(v) and ((not has_uni) or uni[t, j]):
                    out[t, j] = v - sums[g] / cnts[g]
        return out

    # ------------------------------------------------------------------
    # fused backtest
    # ------------------------------------------------------------------
    @njit(parallel=True, **_jit)
    def backtest_core(signal, uni, has_uni, gcol, n_groups, sector, fwd, fwd_rank, min_assets):
        """Weights, gross P&L, turnover, rank IC and coverage for every date in one pass."""
        T, N = signal.shape
        W = np.zeros((T, N))
        pnl = np.zeros(T)
        ic = np.full(T, np.nan)
        cov = np.zeros(T)
        active = np.zeros(T, np.bool_)
        for t in prange(T):
            urow = uni[t]
            r = np.full(N, np.nan)
            m = _rank_row(signal[t], urow, has_uni, r)
            ucount = 0
            if has_uni:
                for j in range(N):
                    if urow[j]:
                        ucount += 1
            else:
                ucount = N
            if m < min_assets:
                continue
            cov[t] = m / max(ucount, 1)
            # rank IC against forward-return ranks (joint valid entries)
            n = 0
            sa = 0.0
            sb = 0.0
            saa = 0.0
            sbb = 0.0
            sab = 0.0
            for j in range(N):
                a = r[j]
                b = fwd_rank[t, j]
                if np.isfinite(a) and np.isfinite(b):
                    n += 1
                    sa += a
                    sb += b
                    saa += a * a
                    sbb += b * b
                    sab += a * b
            if n >= min_assets:
                va = saa - sa * sa / n
                vb = sbb - sb * sb / n
                if va > 1e-14 * n and vb > 1e-14 * n:
                    c = (sab - sa * sb / n) / np.sqrt(va * vb)
                    ic[t] = min(1.0, max(-1.0, c))
            # optional sector neutralisation of the ranks
            x = r
            if sector:
                sums = np.zeros(n_groups)
                cnts = np.zeros(n_groups)
                for j in range(N):
                    g = gcol[j]
                    if g >= 0 and np.isfinite(r[j]):
                        sums[g] += r[j]
                        cnts[g] += 1.0
                x = np.full(N, np.nan)
                for j in range(N):
                    g = gcol[j]
                    if g >= 0 and np.isfinite(r[j]):
                        x[j] = r[j] - sums[g] / cnts[g]
            # dollar-neutral, gross-1 weights
            k = 0
            s = 0.0
            for j in range(N):
                if np.isfinite(x[j]):
                    k += 1
                    s += x[j]
            if k < min_assets:
                continue
            mu = s / k
            gross = 0.0
            for j in range(N):
                if np.isfinite(x[j]):
                    gross += abs(x[j] - mu)
            if gross <= 1e-12:
                continue
            p = 0.0
            for j in range(N):
                if np.isfinite(x[j]):
                    w = (x[j] - mu) / gross
                    W[t, j] = w
                    f = fwd[t, j]
                    if np.isfinite(f):
                        p += w * f
            pnl[t] = p
            active[t] = True
        turnover = np.zeros(T)
        for t in prange(T):
            s = 0.0
            for j in range(N):
                prev = W[t - 1, j] if t > 0 else 0.0
                s += abs(W[t, j] - prev)
            turnover[t] = s
        return W, pnl, turnover, ic, cov, active

    @njit(**_jit)
    def smooth_weights(w, a):
        T, N = w.shape
        out = np.empty((T, N))
        cur = np.zeros(N)
        for t in range(T):
            g = 0.0
            for j in range(N):
                g += abs(w[t, j])
            if g == 0.0:
                for j in range(N):
                    cur[j] = 0.0
            else:
                g2 = 0.0
                for j in range(N):
                    cur[j] = (1.0 - a) * cur[j] + a * w[t, j]
                    g2 += abs(cur[j])
                if g2 > 0.0:
                    for j in range(N):
                        cur[j] /= g2
            for j in range(N):
                out[t, j] = cur[j]
        return out

    @njit(**_jit)
    def smooth_weights_rebal(w, a, rebal):
        T, N = w.shape
        out = np.empty((T, N))
        cur = np.zeros(N)
        for t in range(T):
            if rebal[t]:
                g = 0.0
                for j in range(N):
                    g += abs(w[t, j])
                if g == 0.0:
                    for j in range(N):
                        cur[j] = 0.0
                else:
                    g2 = 0.0
                    for j in range(N):
                        cur[j] = (1.0 - a) * cur[j] + a * w[t, j]
                        g2 += abs(cur[j])
                    if g2 > 0.0:
                        for j in range(N):
                            cur[j] /= g2
            for j in range(N):
                out[t, j] = cur[j]
        return out

    @njit(**_jit)
    def drift_weights(w, fwd, rebal):
        """Hold shares between rebalance dates: weights drift with each stock's return, zero trades on hold days."""
        T, N = w.shape
        held = np.empty((T, N))
        trades = np.zeros((T, N))
        turnover = np.zeros(T)
        pre = np.zeros(N)
        for t in range(T):
            if rebal[t]:
                to = 0.0
                for j in range(N):
                    c = w[t, j]
                    d = abs(c - pre[j])
                    held[t, j] = c
                    trades[t, j] = d
                    to += d
                turnover[t] = to
            else:
                for j in range(N):
                    held[t, j] = pre[j]
            pnl = 0.0
            for j in range(N):
                r = fwd[t, j]
                if np.isfinite(r):
                    pnl += held[t, j] * r
            denom = 1.0 + pnl
            if denom > 1e-6:
                for j in range(N):
                    r = fwd[t, j]
                    rf = r if np.isfinite(r) else 0.0
                    pre[j] = held[t, j] * (1.0 + rf) / denom
            else:
                for j in range(N):
                    pre[j] = 0.0
        return held, trades, turnover


def warmup() -> float:
    """Compile (or load cached) kernels up front so the first real call is fast."""
    if not HAVE_NUMBA:
        return 0.0
    import time

    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    u = np.ones((40, 12), np.bool_)
    g = np.arange(12, dtype=np.int64) % 3
    fw = rng.normal(size=(40, 12))
    rb = np.zeros(40, np.bool_)
    rb[::5] = True
    for writable in (True, False):  # evaluator results and fields are read-only at runtime
        x = rng.normal(size=(40, 12))
        y = rng.normal(size=(40, 12))
        x.flags.writeable = writable
        y.flags.writeable = writable
        ts_sum(x, 5)
        ts_moments(x, 5, False)
        ts_moments(x, 5, True)
        ts_corr(x, y, 5)
        ts_rank(x, 5)
        ts_extreme(x, 5, True)
        ts_decay(x, 5)
        for has_uni in (True, False):
            cs_rank(x, u, has_uni, 3)
            cs_moments(x, u, has_uni, 3, 0)
            cs_moments(x, u, has_uni, 3, 1)
            grp_demean(x, u, has_uni, g, 3, 3)
            backtest_core(x, u, has_uni, g, 3, True, fw, fw, 3)
            backtest_core(x, u, has_uni, g, 1, False, fw, fw, 3)
        smooth_weights(x, 0.3)
        smooth_weights_rebal(x, 0.3, rb)
        drift_weights(x, fw, rb)
    return time.perf_counter() - t0

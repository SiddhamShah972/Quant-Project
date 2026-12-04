"""Optional CUDA backend for hypothesis screening (numba.cuda).

Design for consumer GPUs such as a laptop GTX 1650 (Turing, 4 GB, float64
throughput 1/32 of float32):

* **float32 by default.** Double precision on these cards is too slow to win.
  Because float32 can change the order of near-equal values, the GPU is only
  enabled after a calibration check shows its backtests agree with the CPU
  (see :func:`calibrate`), and only for screening; everything that decides
  what gets deployed (validation, portfolio, live trading) runs on the CPU in
  float64.
* **One thread per output element.** Windowed statistics are computed directly
  over each window (no sliding state), ranks by counting (exact average ties),
  so every (date, asset) cell is independent and the card stays busy.
* **Data stays on the device.** Market fields are uploaded once; intermediate
  results are cached on the GPU; only a few T-length series come back per
  hypothesis.

Correctness of the kernels is tested on machines without a GPU with numba's
CUDA simulator (``NUMBA_ENABLE_CUDASIM=1``).
"""

from __future__ import annotations

import math
import os
import time
from collections import OrderedDict

import numpy as np

try:
    from numba import cuda

    HAVE_NUMBA_CUDA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA_CUDA = False

__all__ = ["cuda_available", "GpuEvaluator", "GpuBacktester", "calibrate", "agreement", "agreement_fraction"]

NAN = np.nan
_SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
_TPB = (4, 8) if _SIM else (16, 16)


def cuda_available() -> bool:
    if not HAVE_NUMBA_CUDA:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:  # pragma: no cover
        return False


def _grid(T: int, N: int):
    return (math.ceil(T / _TPB[0]), math.ceil(N / _TPB[1])), _TPB


def _grid1(n: int):
    tpb = 32 if _SIM else 128
    return math.ceil(n / tpb), tpb


if HAVE_NUMBA_CUDA:
    # ------------------------------------------------------------------
    # element-wise
    # ------------------------------------------------------------------
    @cuda.jit
    def k_binary(x, y, out, op, tiny):
        t, j = cuda.grid(2)
        if t < out.shape[0] and j < out.shape[1]:
            a = x[t, j]
            b = y[t, j]
            if op == 0:
                r = a + b
            elif op == 1:
                r = a - b
            elif op == 2:
                r = a * b
            else:
                r = a / b if abs(b) >= tiny else NAN
            out[t, j] = r if not (math.isinf(r) or math.isnan(r)) else NAN

    @cuda.jit
    def k_unary(x, out, op, one):
        t, j = cuda.grid(2)
        if t < out.shape[0] and j < out.shape[1]:
            v = x[t, j]
            if op == 0:
                r = -v
            elif op == 1:
                r = abs(v)
            elif op == 2:
                r = one if v > 0 else (-one if v < 0 else (v * 0 if v == 0 else v))
            else:
                r = (one if v >= 0 else -one) * math.log1p(abs(v))
            out[t, j] = r

    @cuda.jit
    def k_shift(x, out, d, delta):
        t, j = cuda.grid(2)
        if t < out.shape[0] and j < out.shape[1]:
            if t < d:
                out[t, j] = NAN
            else:
                p = x[t - d, j]
                out[t, j] = (x[t, j] - p) if delta else p

    # ------------------------------------------------------------------
    # time series: each cell computed directly over its own window
    # ------------------------------------------------------------------
    @cuda.jit
    def k_ts(x, out, d, op, fzero, fd, tie_eps, var_eps):
        """op: 0 sum, 1 mean, 2 std, 3 zscore, 4 rank, 5 min, 6 max, 7 decay."""
        t, j = cuda.grid(2)
        T = x.shape[0]
        if t >= T or j >= x.shape[1]:
            return
        if t < d - 1:
            out[t, j] = NAN
            return
        s = fzero
        for k in range(t - d + 1, t + 1):
            v = x[k, j]
            if math.isnan(v):
                out[t, j] = NAN
                return
            s += v
        cur = x[t, j]
        if op == 0:
            out[t, j] = s
        elif op == 1:
            out[t, j] = s / fd
        elif op == 2 or op == 3:
            mean = s / fd
            m2 = fzero
            for k in range(t - d + 1, t + 1):
                e = x[k, j] - mean
                m2 += e * e
            var = m2 / (fd - 1)
            if var <= var_eps * (var + mean * mean):
                var = fzero
            if op == 2:
                out[t, j] = math.sqrt(var)
            else:
                out[t, j] = (cur - mean) / math.sqrt(var) if var > 0 else NAN
        elif op == 4:
            scale = fzero
            for k in range(t - d + 1, t + 1):
                scale = max(scale, abs(x[k, j]))
            tol = tie_eps * scale
            lt = 0
            le = 0
            for k in range(t - d + 1, t):
                u = x[k, j]
                if u < cur - tol:
                    lt += 1
                if u <= cur + tol:
                    le += 1
            out[t, j] = (lt + le) / (2.0 * (d - 1)) - 0.5
        elif op == 5 or op == 6:
            m = cur
            for k in range(t - d + 1, t):
                u = x[k, j]
                if (op == 6 and u > m) or (op == 5 and u < m):
                    m = u
            out[t, j] = m
        else:
            w = fzero
            for k in range(d):
                w += (fd - k) * x[t - k, j]
            out[t, j] = w / (fd * (fd + 1) / 2)

    @cuda.jit
    def k_corr(x, y, out, d, fzero, fd, eps):
        t, j = cuda.grid(2)
        if t >= x.shape[0] or j >= x.shape[1]:
            return
        if t < d - 1:
            out[t, j] = NAN
            return
        sx = fzero
        sy = fzero
        for k in range(t - d + 1, t + 1):
            a = x[k, j]
            b = y[k, j]
            if math.isnan(a) or math.isnan(b):
                out[t, j] = NAN
                return
            sx += a
            sy += b
        mx = sx / fd
        my = sy / fd
        cxx = fzero
        cyy = fzero
        cxy = fzero
        for k in range(t - d + 1, t + 1):
            a = x[k, j] - mx
            b = y[k, j] - my
            cxx += a * a
            cyy += b * b
            cxy += a * b
        if cxx <= eps * (cxx + fd * mx * mx) or cyy <= eps * (cyy + fd * my * my):
            out[t, j] = NAN
            return
        c = cxy / math.sqrt(cxx * cyy)
        out[t, j] = min(1.0, max(-1.0, c))

    # ------------------------------------------------------------------
    # cross section
    # ------------------------------------------------------------------
    @cuda.jit
    def k_row_count(x, uni, has_uni, cnt):
        t = cuda.grid(1)
        if t < x.shape[0]:
            c = 0
            for j in range(x.shape[1]):
                if not math.isnan(x[t, j]) and (not has_uni or uni[t, j]):
                    c += 1
            cnt[t] = c

    @cuda.jit
    def k_row_scale(x, uni, has_uni, scale):
        t = cuda.grid(1)
        if t < x.shape[0]:
            m = 0.0
            for j in range(x.shape[1]):
                v = x[t, j]
                if not math.isnan(v) and (not has_uni or uni[t, j]):
                    m = max(m, abs(v))
            scale[t] = m

    @cuda.jit
    def k_cs_rank(x, uni, has_uni, cnt, scale, tie_eps, min_assets, out):
        t, i = cuda.grid(2)
        if t >= x.shape[0] or i >= x.shape[1]:
            return
        v = x[t, i]
        m = cnt[t]
        if math.isnan(v) or (has_uni and not uni[t, i]) or m < min_assets:
            out[t, i] = NAN
            return
        tol = tie_eps * scale[t]  # ties up to floating-point noise, as on the CPU
        lt = 0
        eq = 0
        for j in range(x.shape[1]):
            u = x[t, j]
            if not math.isnan(u) and (not has_uni or uni[t, j]):
                if u < v - tol:
                    lt += 1
                elif u <= v + tol:
                    eq += 1
        out[t, i] = (lt + (eq - 1) / 2.0) / max(m - 1, 1) - 0.5

    @cuda.jit
    def k_row_moments(x, uni, has_uni, min_assets, mode, fzero, mu, sd):
        t = cuda.grid(1)
        if t >= x.shape[0]:
            return
        n = 0
        s = fzero
        for j in range(x.shape[1]):
            v = x[t, j]
            if not math.isnan(v) and (not has_uni or uni[t, j]):
                n += 1
                s += v
        if n < min_assets or n == 0:
            mu[t] = NAN
            return
        m = s / n
        mu[t] = m
        if mode == 1:
            ss = fzero
            for j in range(x.shape[1]):
                v = x[t, j]
                if not math.isnan(v) and (not has_uni or uni[t, j]):
                    ss += (v - m) * (v - m)
            q = math.sqrt(ss / max(n - 1, 1))
            sd[t] = q if q > 1e-12 else NAN

    @cuda.jit
    def k_cs_apply(x, uni, has_uni, mu, sd, mode, out):
        t, j = cuda.grid(2)
        if t >= x.shape[0] or j >= x.shape[1]:
            return
        v = x[t, j]
        if math.isnan(v) or (has_uni and not uni[t, j]) or math.isnan(mu[t]):
            out[t, j] = NAN
        elif mode == 0:
            out[t, j] = v - mu[t]
        else:
            out[t, j] = (v - mu[t]) / sd[t] if not math.isnan(sd[t]) else NAN

    @cuda.jit
    def k_grp_stats(x, uni, has_uni, gcol, min_assets, sums, cnts, rowok):
        t = cuda.grid(1)
        if t >= x.shape[0]:
            return
        for g in range(sums.shape[1]):
            sums[t, g] = 0
            cnts[t, g] = 0
        n = 0
        for j in range(x.shape[1]):
            v = x[t, j]
            if not math.isnan(v) and (not has_uni or uni[t, j]):
                n += 1
                g = gcol[j]
                if g >= 0:
                    sums[t, g] += v
                    cnts[t, g] += 1
        rowok[t] = 1 if n >= min_assets else 0

    @cuda.jit
    def k_grp_apply(x, uni, has_uni, gcol, sums, cnts, rowok, out):
        t, j = cuda.grid(2)
        if t >= x.shape[0] or j >= x.shape[1]:
            return
        v = x[t, j]
        g = gcol[j]
        if rowok[t] == 0 or g < 0 or math.isnan(v) or (has_uni and not uni[t, j]):
            out[t, j] = NAN
        else:
            out[t, j] = v - sums[t, g] / cnts[t, g]

    # ------------------------------------------------------------------
    # backtest
    # ------------------------------------------------------------------
    @cuda.jit
    def k_bt_rows(r, x, fwd, fwd_rank, uni, has_uni, cnt, min_assets, fzero, W, pnl, ic, cov, active):
        """Per date: rank IC, coverage, dollar-neutral gross-1 weights and gross P&L."""
        t = cuda.grid(1)
        if t >= r.shape[0]:
            return
        N = r.shape[1]
        uc = 0
        for j in range(N):
            if not has_uni or uni[t, j]:
                uc += 1
        pnl[t] = 0
        ic[t] = NAN
        cov[t] = 0
        active[t] = 0
        for j in range(N):
            W[t, j] = 0
        if cnt[t] < min_assets:
            return
        cov[t] = cnt[t] / max(uc, 1)
        n = 0
        sa = 0.0
        sb = 0.0
        saa = 0.0
        sbb = 0.0
        sab = 0.0
        for j in range(N):
            a = r[t, j]
            b = fwd_rank[t, j]
            if not math.isnan(a) and not math.isnan(b):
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
                ic[t] = min(1.0, max(-1.0, (sab - sa * sb / n) / math.sqrt(va * vb)))
        k = 0
        s = fzero
        for j in range(N):
            if not math.isnan(x[t, j]):
                k += 1
                s += x[t, j]
        if k < min_assets:
            return
        mu = s / k
        gross = fzero
        for j in range(N):
            if not math.isnan(x[t, j]):
                gross += abs(x[t, j] - mu)
        if gross <= 1e-12:
            return
        p = 0.0
        for j in range(N):
            if not math.isnan(x[t, j]):
                w = (x[t, j] - mu) / gross
                W[t, j] = w
                f = fwd[t, j]
                if not math.isnan(f):
                    p += w * f
        pnl[t] = p
        active[t] = 1

    @cuda.jit
    def k_turnover(W, out):
        t = cuda.grid(1)
        if t >= W.shape[0]:
            return
        s = 0.0
        for j in range(W.shape[1]):
            prev = W[t - 1, j] if t > 0 else 0.0
            s += abs(W[t, j] - prev)
        out[t] = s


# =============================================================================
# host-side wrappers
# =============================================================================


class _Dev:
    """Device context: dtype, typed constants, universe and group columns on the GPU."""

    def __init__(self, ctx, shape, dtype):
        self.dtype = np.dtype(dtype)
        f = self.dtype.type
        self.zero, self.one = f(0), f(1)
        self.tie_eps = f(1e-12 if self.dtype == np.float64 else 1e-6)
        self.var_eps = f(1e-13 if self.dtype == np.float64 else 1e-10)
        self.corr_eps = f(1e-12 if self.dtype == np.float64 else 1e-8)
        self.tiny = f(1e-12)
        self.shape = shape
        self.has_uni = ctx.universe is not None
        u = ctx.universe if self.has_uni else np.ones(shape, bool)
        self.uni = cuda.to_device(np.ascontiguousarray(u, dtype=np.uint8))
        self.min_assets = int(ctx.min_assets)
        oh = ctx.onehot()
        self.n_groups = int(oh.shape[1]) if oh is not None else 0
        cols = ctx.group_columns() if self.n_groups else np.full(shape[1], -1)
        self.gcol = cuda.to_device(np.ascontiguousarray(cols, dtype=np.int64))

    def empty(self):
        return cuda.device_array(self.shape, dtype=self.dtype)


_TS_OPS = {"ts_sum": 0, "ts_mean": 1, "ts_std": 2, "ts_zscore": 3, "ts_rank": 4, "ts_min": 5, "ts_max": 6,
           "ts_decay": 7}
_BIN = {"add": 0, "sub": 1, "mul": 2, "div": 3}
_UN = {"neg": 0, "abs": 1, "sign": 2, "slog": 3}


def _cs_rank(dv: _Dev, x):
    T, N = dv.shape
    cnt = cuda.device_array(T, dtype=np.int64)
    k_row_count[_grid1(T)](x, dv.uni, dv.has_uni, cnt)
    scale = cuda.device_array(T, dtype=np.float64)
    k_row_scale[_grid1(T)](x, dv.uni, dv.has_uni, scale)
    out = dv.empty()
    k_cs_rank[_grid(T, N)](x, dv.uni, dv.has_uni, cnt, scale, float(dv.tie_eps), dv.min_assets, out)
    return out, cnt


def _cs_moments(dv: _Dev, x, mode):
    T, N = dv.shape
    mu = cuda.device_array(T, dtype=dv.dtype)
    sd = cuda.device_array(T, dtype=dv.dtype)
    k_row_moments[_grid1(T)](x, dv.uni, dv.has_uni, dv.min_assets, mode, dv.zero, mu, sd)
    out = dv.empty()
    k_cs_apply[_grid(T, N)](x, dv.uni, dv.has_uni, mu, sd, mode, out)
    return out


def _grp_demean(dv: _Dev, x):
    if dv.n_groups == 0:
        return _cs_moments(dv, x, 0)
    T, N = dv.shape
    sums = cuda.device_array((T, dv.n_groups), dtype=dv.dtype)
    cnts = cuda.device_array((T, dv.n_groups), dtype=dv.dtype)
    rowok = cuda.device_array(T, dtype=np.int8)
    k_grp_stats[_grid1(T)](x, dv.uni, dv.has_uni, dv.gcol, dv.min_assets, sums, cnts, rowok)
    out = dv.empty()
    k_grp_apply[_grid(T, N)](x, dv.uni, dv.has_uni, dv.gcol, sums, cnts, rowok, out)
    return out


def apply_op(dv: _Dev, name: str, args: list, window: int | None):
    T, N = dv.shape
    g = _grid(T, N)
    out = dv.empty()
    if name in _BIN:
        k_binary[g](args[0], args[1], out, _BIN[name], dv.tiny)
    elif name in _UN:
        k_unary[g](args[0], out, _UN[name], dv.one)
    elif name in ("ts_delay", "ts_delta"):
        k_shift[g](args[0], out, int(window), name == "ts_delta")
    elif name in _TS_OPS:
        d = int(window)
        if name in ("ts_std", "ts_zscore", "ts_rank") and d < 2:
            k_shift[g](args[0], out, T + 1, False)  # all NaN
        else:
            k_ts[g](args[0], out, d, _TS_OPS[name], dv.zero, dv.dtype.type(d), dv.tie_eps, dv.var_eps)
    elif name == "ts_corr":
        d = int(window)
        if d < 3:
            k_shift[g](args[0], out, T + 1, False)
        else:
            k_corr[g](args[0], args[1], out, d, dv.zero, dv.dtype.type(d), dv.corr_eps)
    elif name == "cs_rank":
        out = _cs_rank(dv, args[0])[0]
    elif name == "cs_demean":
        out = _cs_moments(dv, args[0], 0)
    elif name == "cs_zscore":
        out = _cs_moments(dv, args[0], 1)
    elif name == "grp_demean":
        out = _grp_demean(dv, args[0])
    else:  # pragma: no cover
        raise KeyError(name)
    return out


class GpuEvaluator:
    """Drop-in for :class:`Evaluator` on the screening path; returns device arrays."""

    def __init__(self, fields: dict, ctx, cache_bytes: int = 1024 * 2**20, dtype=np.float32):
        shape = next(iter(fields.values())).shape
        self.dv = _Dev(ctx, shape, dtype)
        self.ctx = ctx
        self.fields = {k: cuda.to_device(np.ascontiguousarray(v, dtype=dtype)) for k, v in fields.items()}
        self.cache_bytes = cache_bytes
        self._cache: OrderedDict = OrderedDict()
        self._bytes = 0
        self.hits = self.misses = 0

    @property
    def shape(self):
        return self.dv.shape

    def evaluate(self, node):
        if node.is_leaf:
            return self.fields[node.op]
        key = str(node)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.hits += 1
            return hit
        self.misses += 1
        out = apply_op(self.dv, node.op, [self.evaluate(c) for c in node.children], node.window)
        nb = out.size * out.dtype.itemsize
        if nb <= self.cache_bytes:
            self._cache[key] = out
            self._bytes += nb
            while self._bytes > self.cache_bytes and self._cache:
                _, old = self._cache.popitem(last=False)
                self._bytes -= old.size * old.dtype.itemsize
        return out

    def cache_info(self) -> dict:
        tot = self.hits + self.misses
        return {"entries": len(self._cache), "megabytes": round(self._bytes / 2**20, 1),
                "hit_rate": round(self.hits / tot, 3) if tot else 0.0, "device": "cuda"}

    def clear(self) -> None:
        self._cache.clear()
        self._bytes = 0


class GpuBacktester:
    """Fused rank -> (sector demean) -> weights -> P&L / IC / turnover on the GPU."""

    def __init__(self, fwd: np.ndarray, universe: np.ndarray, ctx, cfg, dtype=np.float32):
        from ..expr.ops import cs_rank

        self.cfg = cfg
        self.ctx = ctx
        self.dv = _Dev(ctx, fwd.shape, dtype)
        fwd_m = np.where(universe, fwd, np.nan)
        self.fwd = cuda.to_device(np.ascontiguousarray(fwd_m, dtype=dtype))
        self.fwd_rank = cuda.to_device(np.ascontiguousarray(cs_rank(ctx, fwd_m), dtype=dtype))
        self._live_rows = np.isfinite(fwd_m).sum(axis=1) >= cfg.min_assets
        self.sector = cfg.neutralize == "sector" and self.dv.n_groups > 0

    def run(self, signal):
        from ..analytics.backtest import FactorRun, borrow_per_bar

        dv = self.dv
        T, N = dv.shape
        if not hasattr(signal, "copy_to_host"):
            signal = cuda.to_device(np.ascontiguousarray(signal, dtype=dv.dtype))
        r, cnt = _cs_rank(dv, signal)
        x = _grp_demean(dv, r) if self.sector else r
        W = dv.empty()
        pnl = cuda.device_array(T, np.float64)
        ic = cuda.device_array(T, np.float64)
        cov = cuda.device_array(T, np.float64)
        active = cuda.device_array(T, np.int8)
        k_bt_rows[_grid1(T)](r, x, self.fwd, self.fwd_rank, dv.uni, dv.has_uni, cnt, dv.min_assets, dv.zero,
                             W, pnl, ic, cov, active)
        turn = cuda.device_array(T, np.float64)
        k_turnover[_grid1(T)](W, turn)
        pnl, ic, cov, turn = pnl.copy_to_host(), ic.copy_to_host(), cov.copy_to_host(), turn.copy_to_host()
        ok = active.copy_to_host().astype(bool) & self._live_rows
        cost = turn * self.cfg.cost_bps / 1e4 + 0.5 * borrow_per_bar(self.cfg)  # dollar-neutral, gross 1
        return FactorRun(pnl_gross=np.where(ok, pnl, np.nan), cost=np.where(ok, cost, np.nan),
                         turnover=np.where(ok, turn, np.nan), ic=np.where(ok, ic, np.nan), coverage=cov)


# =============================================================================
# use the GPU only if it is correct *and* faster on this machine and data
# =============================================================================


def agreement_fraction(ref, got) -> float:
    """Share of hypotheses whose GPU and CPU backtests tell the same story."""
    if not ref:
        return 1.0
    return sum(agreement([a], [b]) for a, b in zip(ref, got)) / len(ref)


def agreement(ref, got) -> bool:
    """Do two sets of daily P&L series tell the same story? (rank flips on rounding are tolerated)"""
    for a, b in zip(ref, got):
        both = np.isfinite(a) & np.isfinite(b)
        either = np.isfinite(a) | np.isfinite(b)
        if either.sum() and both.sum() < 0.99 * either.sum():
            return False
        if both.sum() < 30:
            continue
        x, y = a[both], b[both]
        sd = np.std(x)
        if sd == 0:
            continue
        if np.corrcoef(x, y)[0, 1] < 0.999 or np.max(np.abs(x - y)) > 0.05 * sd:
            return False
    return True


def calibrate(cpu_ev, cpu_bt, gpu_ev, gpu_bt, nodes, min_speedup: float = 1.3, min_agreement: float = 0.85,
              log=None) -> dict:
    """Time CPU vs GPU on real hypotheses; recommend the GPU only if it agrees and is faster.

    float32 legitimately disagrees on a few numerically fragile expressions (e.g. z-scores
    of near-constant windows). Screening results only steer the search (every candidate is
    recomputed in float64 on the CPU before validation), so the GPU passes if at least
    ``min_agreement`` of the hypotheses agree; a broken kernel fails nearly all of them.
    """

    def run(ev, bt):
        bt.run(ev.evaluate(nodes[0]))  # warm-up: JIT compilation, uploads
        ev.clear()
        t0 = time.perf_counter()
        out = [bt.run(ev.evaluate(n)).pnl_gross for n in nodes]
        return (time.perf_counter() - t0) / len(nodes), out

    t_cpu, ref = run(cpu_ev, cpu_bt)
    try:
        t_gpu, got = run(gpu_ev, gpu_bt)
    except Exception as exc:  # driver/toolkit problems: stay on the CPU
        res = {"use_gpu": False, "reason": f"GPU failed: {type(exc).__name__}: {exc}", "cpu_ms": 1000 * t_cpu}
        if log:
            log(res["reason"])
        return res
    frac = agreement_fraction(ref, got)
    ok = frac >= min_agreement
    speedup = t_cpu / t_gpu if t_gpu > 0 else 0.0
    use = ok and speedup >= min_speedup
    reason = (f"GPU results disagree with the CPU on {1 - frac:.0%} of test hypotheses" if not ok else
              f"GPU {speedup:.1f}x {'faster' if speedup >= 1 else 'slower'} than CPU"
              + ("" if use else f" (needs >= {min_speedup}x)"))
    res = {"use_gpu": use, "reason": reason, "cpu_ms": 1000 * t_cpu, "gpu_ms": 1000 * t_gpu, "agrees": ok,
           "agreement": frac, "speedup": speedup}
    if log:
        log(f"compute calibration: CPU {1000 * t_cpu:.1f} ms vs GPU {1000 * t_gpu:.1f} ms per hypothesis -> "
            f"{'GPU' if use else 'CPU'} ({reason})")
    return res

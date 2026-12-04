"""Performance and statistical-significance metrics.

Includes the Probabilistic and Deflated Sharpe Ratios (Bailey & Lopez de Prado,
2012/2014), which correct a Sharpe ratio for non-normal returns, track-record
length and, crucially, *the number of strategies tried*. Without that last
correction any search over enough strategies "finds" alpha in pure noise.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

__all__ = [
    "ANN",
    "set_periods_per_year",
    "periods_per_year",
    "finite",
    "sharpe",
    "ann_return",
    "ann_vol",
    "max_drawdown",
    "moments",
    "probabilistic_sharpe",
    "expected_max_sharpe",
    "deflated_sharpe",
    "effective_trials",
    "min_track_record",
    "rowwise_corr",
    "summarize_returns",
]

ANN = 252  # default bars per year (daily data)
_PERIODS = {"n": ANN}
_N = NormalDist()


def set_periods_per_year(n: float) -> None:
    """Bars per year used to annualise (252 for daily bars, 252*390 for 1-minute bars)."""
    if not n or n <= 0:
        raise ValueError("periods per year must be positive")
    _PERIODS["n"] = float(n)


def periods_per_year() -> float:
    return _PERIODS["n"]
_EULER = 0.5772156649015329


def finite(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    return x[np.isfinite(x)]


def sharpe(x, ann: float | None = None, min_obs: int = 20) -> float:
    ann = ann or _PERIODS["n"]
    x = finite(x)
    if x.size < min_obs:
        return float("nan")
    sd = x.std(ddof=1)
    if not sd > 1e-15:
        return float("nan")
    return float(x.mean() / sd * math.sqrt(ann))


def ann_return(x, ann: float | None = None) -> float:
    ann = ann or _PERIODS["n"]
    x = finite(x)
    return float(x.mean() * ann) if x.size else float("nan")


def ann_vol(x, ann: float | None = None) -> float:
    ann = ann or _PERIODS["n"]
    x = finite(x)
    return float(x.std(ddof=1) * math.sqrt(ann)) if x.size > 1 else float("nan")


def max_drawdown(x) -> float:
    x = finite(x)
    if not x.size:
        return float("nan")
    eq = np.cumprod(1.0 + x)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float((eq / peak - 1.0).min())


def moments(x) -> tuple[float, float]:
    """Skewness and (non-excess) kurtosis."""
    x = finite(x)
    if x.size < 4:
        return 0.0, 3.0
    d = x - x.mean()
    s2 = (d * d).mean()
    if s2 <= 0:
        return 0.0, 3.0
    return float((d**3).mean() / s2**1.5), float((d**4).mean() / s2**2)


def probabilistic_sharpe(x, sr_benchmark: float = 0.0) -> float:
    """P(true per-period SR > benchmark) given the sample (PSR)."""
    x = finite(x)
    n = x.size
    if n < 20:
        return float("nan")
    sd = x.std(ddof=1)
    if not sd > 0:
        return float("nan")
    sr = x.mean() / sd
    g3, g4 = moments(x)
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        denom = 1e-6
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(_N.cdf(z))


def expected_max_sharpe(n_trials: float, var_sr: float) -> float:
    """Expected maximum per-period SR among ``n_trials`` skill-less strategies."""
    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * ((1.0 - _EULER) * a + _EULER * b))


def deflated_sharpe(x, n_trials: float, var_sr: float | None = None) -> float:
    """Deflated Sharpe Ratio: PSR against the expected max SR of ``n_trials`` nulls.

    ``var_sr`` is the cross-sectional variance of the (per-period) Sharpe ratios
    of all trials. If unknown, the sampling variance under the null, ``1/T``,
    is used.
    """
    x = finite(x)
    if x.size < 20:
        return float("nan")
    if var_sr is None or not var_sr > 0:
        var_sr = 1.0 / x.size
    return probabilistic_sharpe(x, expected_max_sharpe(n_trials, var_sr))


def effective_trials(n: int, avg_corr: float) -> float:
    """Number of independent trials implied by ``n`` trials with average correlation."""
    rho = float(np.clip(avg_corr, 0.0, 1.0))
    return max(1.0, rho + (1.0 - rho) * n)


def min_track_record(x, sr_benchmark: float = 0.0, confidence: float = 0.95) -> float:
    """Minimum track record length (periods) for SR > benchmark at ``confidence``."""
    x = finite(x)
    if x.size < 20:
        return float("nan")
    sr = x.mean() / x.std(ddof=1)
    if sr <= sr_benchmark:
        return float("inf")
    g3, g4 = moments(x)
    z = _N.inv_cdf(confidence)
    return float(1.0 + (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr) * (z / (sr - sr_benchmark)) ** 2)


def rowwise_corr(a: np.ndarray, b: np.ndarray, min_obs: int = 5) -> np.ndarray:
    """Pearson correlation of each row of ``a`` with the same row of ``b`` (NaN-aware)."""
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(axis=1).astype(np.float64)
    a0 = np.where(m, a, 0.0)
    b0 = np.where(m, b, 0.0)
    sa, sb = a0.sum(axis=1), b0.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = np.einsum("ij,ij->i", a0, b0) - sa * sb / n
        va = np.einsum("ij,ij->i", a0, a0) - sa * sa / n
        vb = np.einsum("ij,ij->i", b0, b0) - sb * sb / n
        out = cov / np.sqrt(va * vb)
    out[(n < min_obs) | ~np.isfinite(out) | (va <= 1e-14 * n) | (vb <= 1e-14 * n)] = np.nan
    return np.clip(out, -1.0, 1.0)


def summarize_returns(x, turnover=None) -> dict:
    x = np.asarray(x, dtype=np.float64)
    f = finite(x)
    sk, ku = moments(f)
    out = {
        "sharpe": sharpe(f),
        "ann_return": ann_return(f),
        "ann_vol": ann_vol(f),
        "max_drawdown": max_drawdown(f),
        "hit_rate": float((f > 0).mean()) if f.size else float("nan"),
        "skew": sk,
        "kurtosis": ku,
        "psr": probabilistic_sharpe(f),
        "n_days": int(f.size),
    }
    if turnover is not None:
        t = finite(turnover)
        out["turnover"] = float(t.mean()) if t.size else float("nan")
    return out

"""Costs at scale, style attribution and alpha decay.

* **Market impact and capacity.** Square-root law: trading a fraction ``p`` of a
  name's average daily traded value costs about ``eta * daily_vol * sqrt(p)`` of
  the traded notional, on top of the fixed cost (commission + half spread).
  Re-pricing the book's trades at increasing AUM gives the capacity curve.
* **Style attribution.** Returns are regressed on long-short versions of the
  common styles (market, size, momentum, short-term reversal, low volatility)
  built from the same data. What is left is the residual alpha, with a
  Newey-West t-statistic. A factor that is mostly a known style is cheap beta,
  not alpha.
* **Alpha decay.** Rank IC of the signal against returns ``h`` bars later, and
  the half-life: how quickly the edge fades, which says how fast one must trade.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from ..expr.ops import cs_rank, ts_mean, ts_std, ts_sum
from .metrics import finite, periods_per_year, rowwise_corr, sharpe

__all__ = ["impact_inputs", "impact_costs", "capacity_curve", "style_returns", "attribute", "ic_decay",
           "STYLE_NAMES", "DEFAULT_AUMS"]

STYLE_NAMES = ("market", "size", "momentum", "reversal", "low_vol")
DEFAULT_AUMS = (1e6, 1e7, 5e7, 1e8, 2.5e8, 5e8, 1e9, 2.5e9)


# =============================================================================
# market impact and capacity
# =============================================================================


def impact_inputs(ev) -> tuple[np.ndarray, np.ndarray]:
    """Point-in-time 20-bar average traded value and daily volatility (cached on the evaluator)."""
    cache = ev.__dict__.setdefault("_impact_inputs", {})
    if "adv" not in cache:
        f, ctx = ev.fields, ev.ctx
        if "volume" in f:
            adv = ts_mean(ctx, np.asarray(f["close"]) * np.asarray(f["volume"]), 20)
        else:
            adv = np.full(np.shape(f["close"]), np.nan)
        sig = ts_std(ctx, np.asarray(f["returns"]), 20)
        cache["adv"], cache["sigma"] = np.asarray(adv), np.asarray(sig)
    return cache["adv"], cache["sigma"]


def impact_costs(W: np.ndarray, adv: np.ndarray, sigma: np.ndarray, aum: float, fixed_bps: float,
                 eta: float = 0.1, trades: np.ndarray | None = None) -> np.ndarray:
    """Cost per bar, as a fraction of capital, of trading the weight path ``W`` with ``aum`` of capital.

    When ``trades`` is provided (absolute traded notional per name, e.g. zero on hold days under
    periodic share-holding), costs and market impact are charged only on actual trades, not price drift.
    """
    if trades is None:
        prev = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
        dw = np.abs(W - prev)
    else:
        dw = np.asarray(trades, dtype=np.float64)
    cost = dw.sum(axis=1) * fixed_bps / 1e4
    if aum <= 0 or eta <= 0:
        return cost
    with warnings.catch_warnings():  # warm-up rows have no history yet
        warnings.simplefilter("ignore", RuntimeWarning)
        med_sig = np.nanmedian(np.where(sigma > 0, sigma, np.nan), axis=1, keepdims=True)
        med_adv = np.nanmedian(np.where(adv > 0, adv, np.nan), axis=1, keepdims=True)
    sig = np.where(np.isfinite(sigma) & (sigma > 0), sigma, med_sig)
    liq = np.where(np.isfinite(adv) & (adv > 0), adv, med_adv)
    with np.errstate(invalid="ignore", divide="ignore"):
        part = dw * aum / liq
        impact = eta * sig * np.sqrt(part)
    return cost + np.nansum(dw * np.nan_to_num(impact), axis=1)


def capacity_curve(ev, W: np.ndarray, gross: np.ndarray, seg: slice, fixed_bps: float, eta: float = 0.1,
                   aums=DEFAULT_AUMS, borrow: np.ndarray | None = None,
                   trades: np.ndarray | None = None) -> dict:
    """Net Sharpe and return of the book as capital grows; capacity = AUM where Sharpe halves.

    ``borrow``: per-bar borrow cost of the book, the same at every size.
    """
    adv, sigma = impact_inputs(ev)
    extra = 0.0 if borrow is None else np.asarray(borrow)
    base = None
    rows = []
    ann = periods_per_year()
    for aum in aums:
        cost = impact_costs(W, adv, sigma, aum, fixed_bps, eta, trades=trades) + extra
        net = np.where(np.isfinite(gross), gross - cost, np.nan)[seg]
        sr = sharpe(net)
        f = finite(net)
        c = finite(np.where(np.isfinite(gross), cost, np.nan)[seg])
        rows.append({"aum": float(aum), "sharpe": sr, "ann_return": float(f.mean() * ann) if f.size else float("nan"),
                     "ann_cost": float(c.mean() * ann) if c.size else float("nan")})
    zero = impact_costs(W, adv, sigma, 0.0, fixed_bps, eta, trades=trades) + extra
    base = sharpe(np.where(np.isfinite(gross), gross - zero, np.nan)[seg])
    cap = float("inf")
    if np.isfinite(base) and base > 0:
        half = base / 2
        prev = None
        for r in rows:
            if np.isfinite(r["sharpe"]) and r["sharpe"] < half:
                if prev is None:
                    cap = r["aum"]
                else:  # interpolate in log AUM
                    a0, s0, a1, s1 = math.log(prev["aum"]), prev["sharpe"], math.log(r["aum"]), r["sharpe"]
                    cap = math.exp(a0 + (s0 - half) / (s0 - s1) * (a1 - a0)) if s0 != s1 else r["aum"]
                break
            prev = r
    return {"eta": eta, "fixed_bps": fixed_bps, "no_impact_sharpe": base, "capacity_aum": cap, "curve": rows}


# =============================================================================
# style attribution
# =============================================================================


def style_returns(ev, bt) -> dict[str, np.ndarray]:
    """Daily returns of standard style portfolios built from the same data and backtester."""
    cache = ev.__dict__.setdefault("_style_returns", {})
    if cache:
        return cache
    f, ctx = ev.fields, ev.ctx
    r = np.asarray(f["returns"])
    sigs = {
        "momentum": ts_sum(ctx, np.vstack([np.full((21, r.shape[1]), np.nan), r[:-21]]), 231),  # 12-1 months
        "reversal": -ts_sum(ctx, r, 5),
        "low_vol": -ts_std(ctx, r, 60),
    }
    if "volume" in f:
        sigs["size"] = np.log(np.maximum(ts_mean(ctx, np.asarray(f["close"]) * np.asarray(f["volume"]), 20), 1e-12))
    for name, s in sigs.items():
        cache[name] = bt.run(s).pnl_gross
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cnt = np.isfinite(bt.fwd).sum(axis=1)
        mkt = np.where(cnt >= bt.cfg.min_assets, np.nanmean(np.where(np.isfinite(bt.fwd), bt.fwd, np.nan), axis=1),
                       np.nan)
    cache["market"] = mkt
    return cache


def _newey_west(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    n = X.shape[0]
    XtX_inv = np.linalg.pinv(X.T @ X)
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)
        G = Xe[lag:].T @ Xe[:-lag]
        S += w * (G + G.T)
    return XtX_inv @ S @ XtX_inv


def attribute(y: np.ndarray, styles: dict[str, np.ndarray], seg: slice, lags: int = 5) -> dict:
    """OLS of returns on style returns: exposures, R², residual alpha and its Newey-West t-stat."""
    names = [k for k in STYLE_NAMES if k in styles]
    cols = [np.asarray(styles[k])[seg] for k in names]
    yy = np.asarray(y)[seg]
    ok = np.isfinite(yy)
    for c in cols:
        ok &= np.isfinite(c)
    n = int(ok.sum())
    if n < 60:
        return {"n": n}
    X = np.column_stack([np.ones(n)] + [c[ok] for c in cols])
    yv = yy[ok]
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    e = yv - X @ beta
    ss = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1 - float((e ** 2).sum()) / ss if ss > 0 else float("nan")
    cov = _newey_west(X, e, lags)
    se = math.sqrt(max(cov[0, 0], 0.0))
    ann = periods_per_year()
    return {
        "n": n,
        "r2": r2,
        "alpha_ann": float(beta[0] * ann),
        "alpha_t": float(beta[0] / se) if se > 0 else float("nan"),
        "betas": {k: float(b) for k, b in zip(names, beta[1:])},
        "residual_sharpe": float(e.mean() / e.std(ddof=1) * math.sqrt(ann)) if e.std(ddof=1) > 0 else float("nan"),
    }


# =============================================================================
# alpha decay
# =============================================================================


def ic_decay(ctx, signal: np.ndarray, returns: np.ndarray, delay: int, seg: slice,
             lags=(1, 2, 3, 5, 10, 20)) -> dict:
    """Mean rank IC against the return ``h`` bars after the first tradeable bar, and the half-life."""
    rs = cs_rank(ctx, signal)
    T = returns.shape[0]
    out = {}
    for h in lags:
        k = delay + h
        fwd = np.full_like(returns, np.nan)
        if k < T:
            fwd[:-k] = returns[k:]
        if ctx.universe is not None:
            fwd = np.where(ctx.universe, fwd, np.nan)
        ic = rowwise_corr(rs, cs_rank(ctx, fwd), min_obs=ctx.min_assets)[seg]
        f = finite(ic)
        out[h] = float(f.mean()) if f.size else float("nan")
    ic1 = out.get(lags[0], float("nan"))
    half = float("inf")
    if np.isfinite(ic1) and ic1 > 0:
        prev_h, prev_v = lags[0], ic1
        for h in lags[1:]:
            v = out[h]
            if np.isfinite(v) and v <= ic1 / 2:
                half = prev_h + (prev_v - ic1 / 2) / (prev_v - v) * (h - prev_h) if prev_v != v else h
                break
            prev_h, prev_v = h, v
    return {"ic": out, "half_life": half}

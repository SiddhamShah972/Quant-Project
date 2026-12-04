"""Synthetic equity market with *known* planted alphas.

Used for demos and, more importantly, for testing the research pipeline end to
end: on a market with planted signals the swarm should find them and the
holdout should confirm them; on a market with ``alpha_scale=0`` (pure noise)
it should accept nothing. A research system that cannot pass the second test
manufactures false discoveries, which is the most expensive failure in
systematic investing.

Return model (daily, per asset)::

    r[i,t] = beta_i * m_t + s[g(i),t] + alpha[i,t] + sigma[i,t] * eps[i,t]

with fat-tailed ``eps`` (Student-t, 5 dof), volatility regimes, staggered
listings / delistings, and ``alpha`` built only from information available at
the close of ``t-1``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .panel import MarketPanel

__all__ = ["SyntheticConfig", "generate_market", "PLANTED_SIGNALS"]

# Expressions in the factor language that approximate each planted signal.
PLANTED_SIGNALS = {
    "reversal_5d": "neg(ts_sum(returns, 5))",
    "low_volatility": "neg(ts_std(returns, 20))",
    "volume_confirmed_move": "ts_mean(mul(sign(returns), ts_zscore(volume, 20)), 5)",
    "momentum_60d": "ts_sum(ts_delay(returns, 5), 60)",
}


@dataclass
class SyntheticConfig:
    n_assets: int = 300
    n_days: int = 2000
    n_sectors: int = 10
    seed: int = 0
    alpha_scale: float = 1.0  # 0.0 -> no alpha at all (negative control)
    ic_reversal: float = 0.030
    ic_low_volatility: float = 0.015
    ic_volume: float = 0.020
    ic_momentum: float = 0.012
    start: str = "2016-01-04"
    listing_churn: float = 0.15  # fraction of names listing late / delisting early


def _z(x: np.ndarray) -> np.ndarray:
    m = np.isfinite(x)
    if m.sum() < 3:
        return np.zeros_like(x)
    mu = x[m].mean()
    sd = x[m].std()
    out = np.where(m, (x - mu) / (sd if sd > 0 else 1.0), 0.0)
    return np.clip(out, -4, 4)


def generate_market(cfg: SyntheticConfig | None = None) -> MarketPanel:
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    T, N, G = cfg.n_days, cfg.n_assets, cfg.n_sectors

    groups = rng.integers(0, G, size=N)
    beta = np.clip(rng.normal(1.0, 0.3, N), 0.2, 2.0)
    base_sigma = rng.uniform(0.012, 0.035, N)
    base_volume = np.exp(rng.normal(np.log(8e5), 1.0, N))
    price0 = np.exp(rng.normal(np.log(40.0), 0.8, N))

    # listing windows
    start_t = np.zeros(N, dtype=int)
    end_t = np.full(N, T, dtype=int)
    churn = rng.random(N) < cfg.listing_churn
    start_t[churn] = rng.integers(0, T // 2, churn.sum())
    churn2 = rng.random(N) < cfg.listing_churn
    end_t[churn2] = rng.integers(T // 2, T, churn2.sum())

    ret = np.full((T, N), np.nan)
    logv = np.full((T, N), np.nan)
    sig_state = np.zeros(N)
    regime = 1.0
    vol_shock = np.zeros(N)
    volsig_hist = np.zeros((T, N))
    t_scale = np.sqrt(3.0 / 5.0)  # unit-variance Student-t(5)

    a = cfg.alpha_scale
    for t in range(T):
        # volatility regime for the market
        if rng.random() < 0.01:
            regime = rng.choice([0.7, 1.0, 1.7], p=[0.35, 0.45, 0.20])
        m_t = rng.normal(0.0003, 0.009 * regime)
        s_t = rng.normal(0.0, 0.005 * regime, G)
        sig_state = 0.97 * sig_state + rng.normal(0.0, 0.06, N)
        sigma = base_sigma * np.exp(sig_state) * np.sqrt(regime)

        alpha = np.zeros(N)
        if t >= 21:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                lv = logv[t - 20 : t]
                vz = (lv[-1] - np.nanmean(lv, axis=0)) / (np.nanstd(lv, axis=0) + 1e-9)
                volsig_hist[t - 1] = np.sign(np.nan_to_num(ret[t - 1])) * np.nan_to_num(vz)
                if a > 0 and t >= 61:
                    past = ret[t - 60 : t]
                    rev = -np.nansum(past[-5:], axis=0)
                    lowvol = -np.nanstd(past[-20:], axis=0)
                    volsig = volsig_hist[t - 5 : t].mean(axis=0)
                    mom = np.nansum(past[:-5], axis=0)
                    alpha = sigma * a * (
                        cfg.ic_reversal * _z(rev)
                        + cfg.ic_low_volatility * _z(lowvol)
                        + cfg.ic_volume * _z(volsig)
                        + cfg.ic_momentum * _z(mom)
                    )

        eps = rng.standard_t(5, N) * t_scale
        r = beta * m_t + s_t[groups] + alpha + sigma * eps
        r = np.clip(r, -0.6, 1.5)
        live = (t >= start_t) & (t < end_t)
        ret[t] = np.where(live, r, np.nan)

        vol_shock = 0.8 * vol_shock + rng.normal(0.0, 0.35, N)
        lv_t = np.log(base_volume) + 4.0 * np.abs(r) + vol_shock
        logv[t] = np.where(live, lv_t, np.nan)

    # prices from returns (first live day starts at price0)
    close = np.full((T, N), np.nan)
    for i in range(N):
        s, e = start_t[i], end_t[i]
        rr = ret[s:e, i].copy()
        rr[0] = 0.0
        close[s:e, i] = price0[i] * np.cumprod(1.0 + rr)
    noise = rng.normal(0.0, 1.0, (T, N))
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * (1.0 + 0.3 * np.nan_to_num(ret) + 0.002 * noise)
    open_ = np.where(np.isfinite(close), np.where(np.isfinite(open_), open_, close), np.nan)
    rng_hi = np.abs(rng.normal(0.0, 0.006, (T, N)))
    rng_lo = np.abs(rng.normal(0.0, 0.006, (T, N)))
    high = np.fmax(open_, close) * (1.0 + rng_hi)
    low = np.fmin(open_, close) * (1.0 - rng_lo)
    volume = np.round(np.exp(logv))
    vwap = (high + low + close) / 3.0

    dates = np.busday_offset(np.datetime64(cfg.start, "D"), np.arange(T), roll="forward")
    assets = np.array([f"SYN{i:04d}" for i in range(N)])
    panel = MarketPanel(
        dates=dates,
        assets=assets,
        fields={"open": open_, "high": high, "low": low, "close": close, "volume": volume, "vwap": vwap},
        groups=groups,
        group_names=[f"SECTOR_{g}" for g in range(G)],
    )
    panel.quality["synthetic"] = {
        "seed": cfg.seed,
        "alpha_scale": cfg.alpha_scale,
        "planted": PLANTED_SIGNALS if a > 0 else {},
    }
    return panel.clean()

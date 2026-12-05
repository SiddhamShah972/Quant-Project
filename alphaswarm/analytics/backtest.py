"""Fast vectorised factor backtests with realistic frictions.

A signal at the close of day ``t`` becomes a dollar-neutral, gross-1 portfolio
(rank-weighted, optionally sector-neutral). With ``delay=1`` it trades at the
next close, so the strategy is executable on end-of-day data. Transaction costs
are charged on traded notional, and stock-borrow fees on the short side for every
bar it is held. All series are aligned on the *signal* date.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..expr import kernels as _K
from ..expr.ops import EvalContext, _uni, cs_rank, get_backend, grp_demean
from .metrics import finite, max_drawdown, periods_per_year, rowwise_corr, sharpe

__all__ = ["BacktestConfig", "SplitConfig", "Segments", "make_segments", "FactorRun", "Backtester", "smooth_weights",
           "borrow_cost", "borrow_per_bar", "long_only_weights", "benchmark_run"]


@dataclass
class BacktestConfig:
    delay: int = 1  # days between signal and execution (1 = trade next close)
    cost_bps: float = 5.0  # one-way cost per unit of traded notional (commission + spread + impact)
    neutralize: str = "sector"  # "none" | "market" | "sector"
    min_assets: int = 20  # skip days with fewer tradable names
    bars_per_year: float = 252  # annualisation: 252 for daily bars, 252*390 for 1-minute bars
    impact_coef: float = 0.1  # square-root market impact coefficient (capacity analysis; aum > 0)
    aum: float = 0.0  # capital: if > 0, portfolio backtests also charge market impact at this size
    borrow_bps: float = 0.0  # annual stock-borrow fee on short notional, charged for every bar a short is held


def borrow_per_bar(cfg: BacktestConfig) -> float:
    """Borrow fee per bar per unit of short notional."""
    return cfg.borrow_bps / 1e4 / cfg.bars_per_year if cfg.borrow_bps > 0 else 0.0


def borrow_cost(w: np.ndarray, cfg: BacktestConfig) -> np.ndarray:
    """Borrow fee of holding the short side of each row of ``w`` for one bar."""
    w = np.atleast_2d(w)
    rate = borrow_per_bar(cfg)
    if rate == 0.0:
        return np.zeros(w.shape[0])
    return np.maximum(-np.nan_to_num(w), 0.0).sum(axis=1) * rate


@dataclass
class SplitConfig:
    train: float = 0.5
    validation: float = 0.3
    embargo: int = 10  # trading days dropped between segments to stop leakage


@dataclass
class Segments:
    train: slice
    validation: slice
    test: slice

    @property
    def search_end(self) -> int:
        """Rows before this index are visible to the research loop."""
        return self.validation.stop

    def as_dict(self, dates: np.ndarray) -> dict:
        def rng(s: slice):
            if s.stop <= s.start:
                return None
            return [str(dates[s.start]), str(dates[s.stop - 1]), s.stop - s.start]

        return {"train": rng(self.train), "validation": rng(self.validation), "test": rng(self.test)}


def make_segments(T: int, cfg: SplitConfig, delay: int = 1) -> Segments:
    if not (0 < cfg.train < 1 and 0 < cfg.validation < 1 and cfg.train + cfg.validation < 1):
        raise ValueError("split fractions must be in (0, 1) and leave room for a test segment")
    gap = max(cfg.embargo, delay + 1)
    a = int(T * cfg.train)
    b = int(T * (cfg.train + cfg.validation))
    seg = Segments(train=slice(0, a), validation=slice(a + gap, b), test=slice(b + gap, T))
    for name in ("train", "validation", "test"):
        s = getattr(seg, name)
        if s.stop - s.start < 60:
            raise ValueError(f"{name} segment has only {s.stop - s.start} days; need more history")
    return seg


@dataclass
class FactorRun:
    """Daily series of a factor portfolio, aligned on signal date."""

    pnl_gross: np.ndarray
    cost: np.ndarray
    turnover: np.ndarray
    ic: np.ndarray
    coverage: np.ndarray

    @property
    def pnl_net(self) -> np.ndarray:
        return self.pnl_gross - self.cost

    def stats(self, seg: slice) -> dict:
        net = self.pnl_net[seg]
        gross = self.pnl_gross[seg]
        ic = finite(self.ic[seg])
        to = finite(self.turnover[seg][np.isfinite(gross)])
        f = finite(net)
        ANN = periods_per_year()
        ic_sd = ic.std(ddof=1) if ic.size > 2 else np.nan
        return {
            "sharpe": sharpe(net),
            "sharpe_gross": sharpe(gross),
            "ann_return": float(f.mean() * ANN) if f.size else float("nan"),
            "ann_vol": float(f.std(ddof=1) * np.sqrt(ANN)) if f.size > 1 else float("nan"),
            "max_drawdown": max_drawdown(net),
            "ic": float(ic.mean()) if ic.size else float("nan"),
            "icir": float(ic.mean() / ic_sd * np.sqrt(ANN)) if ic.size > 2 and ic_sd > 0 else float("nan"),
            "turnover": float(to.mean()) if to.size else float("nan"),
            "coverage": float(np.nanmean(self.coverage[seg])) if np.isfinite(self.coverage[seg]).any() else 0.0,
            "n_days": int(f.size),
        }


class Backtester:
    """Re-usable backtest engine bound to one panel (precomputes return ranks)."""

    def __init__(self, fwd: np.ndarray, universe: np.ndarray, ctx: EvalContext, cfg: BacktestConfig):
        self.cfg = cfg
        self.ctx = ctx
        self.universe = universe
        self.fwd = np.where(universe, fwd, np.nan)
        self.fwd_rank = cs_rank(ctx, self.fwd)
        self._live_rows = np.isfinite(self.fwd).sum(axis=1) >= cfg.min_assets

    def _kernel(self, signal: np.ndarray):
        u, has = _uni(self.ctx, signal.shape)
        sector = self.cfg.neutralize == "sector" and self.ctx.groups is not None and self.ctx.onehot().shape[1] > 0
        cols = np.ascontiguousarray(self.ctx.group_columns() if sector else np.zeros(signal.shape[1]), dtype=np.int64)
        ng = int(self.ctx.onehot().shape[1]) if sector else 1
        return _K.backtest_core(np.ascontiguousarray(signal, dtype=np.float64), u, has, cols, ng, sector,
                                self.fwd, self.fwd_rank, int(self.cfg.min_assets))

    def weights(self, signal: np.ndarray):
        """Dollar-neutral, gross-1 target weights for every date (and the signal ranks when available)."""
        if get_backend() == "numba":
            return self._kernel(signal)[0], None
        r = cs_rank(self.ctx, signal)  # universe-restricted, centred ranks
        return self._weights_from_rank(r), r

    def _weights_from_rank(self, r: np.ndarray) -> np.ndarray:
        if self.cfg.neutralize == "sector" and self.ctx.groups is not None:
            x = grp_demean(self.ctx, r)
        else:
            x = r
        valid = np.isfinite(x)
        n = valid.sum(axis=1, keepdims=True)
        x0 = np.where(valid, x, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            x0 = np.where(valid, x0 - x0.sum(axis=1, keepdims=True) / n, 0.0)
            gross = np.abs(x0).sum(axis=1, keepdims=True)
            w = np.where(gross > 1e-12, x0 / gross, 0.0)
        w[(n[:, 0] < self.cfg.min_assets)] = 0.0
        return w

    def run(self, signal: np.ndarray, weights: np.ndarray | None = None) -> FactorRun:
        if weights is None and get_backend() == "numba":
            _, pnl, turnover, ic, cov, active = self._kernel(signal)
            ok = active & self._live_rows
            # factor books are dollar-neutral with gross 1: the short side is exactly 0.5 when active
            cost = turnover * self.cfg.cost_bps / 1e4 + 0.5 * borrow_per_bar(self.cfg)
            nan = np.nan
            return FactorRun(pnl_gross=np.where(ok, pnl, nan), cost=np.where(ok, cost, nan),
                             turnover=np.where(ok, turnover, nan), ic=np.where(ok, ic, nan), coverage=cov)
        if weights is None:
            w, r = self.weights(signal)
        else:
            w = weights
            r = cs_rank(self.ctx, signal) if signal is not None else None
        active = np.abs(w).sum(axis=1) > 0
        fz = np.where(np.isfinite(self.fwd), self.fwd, 0.0)
        pnl = (w * fz).sum(axis=1)
        prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
        turnover = np.abs(w - prev).sum(axis=1)
        cost = turnover * self.cfg.cost_bps / 1e4 + borrow_cost(w, self.cfg)
        ok = active & self._live_rows
        pnl = np.where(ok, pnl, np.nan)
        cost = np.where(ok, cost, np.nan)
        turnover = np.where(ok, turnover, np.nan)
        if r is not None:
            ic = rowwise_corr(r, self.fwd_rank, min_obs=self.cfg.min_assets)
            cov = np.isfinite(r).sum(axis=1) / np.maximum(self.universe.sum(axis=1), 1)
        else:
            ic = np.full(w.shape[0], np.nan)
            cov = (np.abs(w) > 0).sum(axis=1) / np.maximum(self.universe.sum(axis=1), 1)
        ic = np.where(ok, ic, np.nan)
        return FactorRun(pnl_gross=pnl, cost=cost, turnover=turnover, ic=ic, coverage=cov.astype(float))


def benchmark_run(bt: "Backtester") -> FactorRun:
    """The market a long-only book is measured against: every name in the universe, equally weighted."""
    u = np.asarray(bt.universe, dtype=bool)  # known on the day: no look at which names trade tomorrow
    n = u.sum(axis=1, keepdims=True)
    w = np.divide(u.astype(np.float64), n, out=np.zeros(u.shape), where=n > 0)
    return bt.run(None, weights=w)


def long_only_weights(w: np.ndarray, top_fraction: float = 0.3) -> np.ndarray:
    """Long-only book from long-short weights: the most attractive ``top_fraction`` of names, fully invested.

    ``w`` is a dollar-neutral rank book (row by row, any shape ``(..., N)``); its weights rise
    with the signal. Names above the ``1 - top_fraction`` quantile are held, weighted by how far
    they are above it, and each row sums to 1 (no shorts, no leverage). Rows without names stay 0.
    """
    w = np.asarray(w, dtype=np.float64)
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    flat = w.reshape(-1, w.shape[-1])
    held = np.isfinite(flat) & (flat != 0)
    n = held.sum(axis=1)
    x = np.where(held, flat, -np.inf)
    srt = -np.sort(-x, axis=1)  # descending; names not in the book sort last
    k = np.maximum(1, np.rint(top_fraction * n)).astype(np.int64)
    rows = np.arange(flat.shape[0])
    lo = srt[rows, np.maximum(n - 1, 0)]  # least attractive name in the book
    hi = srt[:, 0]
    with np.errstate(invalid="ignore"):
        # the best name not held: weights start from zero just above it (all held: just below the worst)
        cut = np.where(k < n, srt[rows, np.minimum(k, flat.shape[1] - 1)], lo - (hi - lo + 1.0) * 1e-6)
        y = np.where(held, np.maximum(flat - cut[:, None], 0.0), 0.0)
    tot = y.sum(axis=1)
    ties = (n > 0) & (tot <= 0)
    for t in np.flatnonzero(ties):  # ties at the cut (rare): hold the top k equally
        order = np.argsort(-x[t], kind="stable")[: k[t]]
        y[t] = 0.0
        y[t, order] = 1.0
    tot = y.sum(axis=1)
    out = np.divide(y, tot[:, None], out=np.zeros_like(y), where=tot[:, None] > 0)
    return out.reshape(w.shape)


def smooth_weights(w: np.ndarray, halflife: float) -> np.ndarray:
    """Exponentially smooth target weights to cut turnover; keeps gross = 1."""
    if not halflife or halflife <= 0:
        return w
    a = 1.0 - 0.5 ** (1.0 / halflife)
    if get_backend() == "numba":
        return _K.smooth_weights(np.ascontiguousarray(w, dtype=np.float64), float(a))
    out = np.empty_like(w)
    cur = np.zeros(w.shape[1])
    for t in range(w.shape[0]):
        if np.abs(w[t]).sum() == 0:
            cur = np.zeros(w.shape[1])
        else:
            cur = (1 - a) * cur + a * w[t]
            g = np.abs(cur).sum()
            if g > 0:
                cur = cur / g
        out[t] = cur
    return out

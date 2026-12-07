"""Fast vectorised factor backtests with realistic frictions.

A signal at the close of day ``t`` becomes a dollar-neutral, gross-1 portfolio
(rank-weighted, optionally sector-neutral). With ``delay=1`` it trades at the
next close, so the strategy is executable on end-of-day data. Transaction costs
are charged on traded notional, and stock-borrow fees on the short side for every
bar it is held. All series are aligned on the *signal* date.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from ..expr import kernels as _K
from ..expr.ops import EvalContext, _uni, cs_rank, get_backend, grp_demean
from .metrics import finite, max_drawdown, periods_per_year, rowwise_corr, sharpe

__all__ = [
    "BacktestConfig",
    "SplitConfig",
    "Segments",
    "make_segments",
    "FactorRun",
    "Backtester",
    "smooth_weights",
    "borrow_cost",
    "borrow_per_bar",
    "long_only_weights",
    "long_only_factor_run",
    "benchmark_run",
    "REBALANCE_HOLDING_DAYS",
    "rebalance_holding_days",
    "rebalance_mask",
    "is_rebalance_bar",
    "next_rebalance_date",
    "drift_step",
    "drift_weights",
]

REBALANCE_HOLDING_DAYS: dict[str, int] = {"daily": 1, "weekly": 5, "monthly": 21}


def rebalance_holding_days(rebalance: str) -> int:
    """Typical holding period in trading sessions for a rebalance schedule."""
    if rebalance not in REBALANCE_HOLDING_DAYS:
        raise ValueError(f"unknown rebalance schedule {rebalance!r}; expected one of {sorted(REBALANCE_HOLDING_DAYS)}")
    return REBALANCE_HOLDING_DAYS[rebalance]


def rebalance_mask(dates: np.ndarray | None, rebalance: str) -> np.ndarray | None:
    """Boolean mask of rebalance sessions, decided purely from calendar dates (never row positions).

    Returns ``None`` for ``"daily"`` (every session rebalances). For ``"weekly"`` / ``"monthly"``,
    marks the first trading session of each ISO calendar week (Mon-Sun) or calendar month.
    """
    if rebalance == "daily":
        return None
    if rebalance not in REBALANCE_HOLDING_DAYS:
        raise ValueError(f"unknown rebalance schedule {rebalance!r}; expected one of {sorted(REBALANCE_HOLDING_DAYS)}")
    if dates is None:
        raise ValueError(f"dates are required for rebalance={rebalance!r}")
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    mask = np.zeros(T, dtype=np.bool_)
    if T == 0:
        return mask
    mask[0] = True
    if T == 1:
        return mask
    if rebalance == "weekly":
        # 1970-01-01 was a Thursday (weekday 3, Mon=0), so (days + 3) // 7 is the exact Mon-Sun week index.
        period = (d.astype("int64") + 3) // 7
    else:
        period = d.astype("datetime64[M]").astype("int64")
    mask[1:] = period[1:] != period[:-1]
    return mask


def is_rebalance_bar(prev_ts, cur_ts, rebalance: str) -> bool:
    """Whether ``cur_ts`` opens a new rebalance period after ``prev_ts`` (date-only, row-independent)."""
    if rebalance == "daily" or prev_ts is None:
        return True
    if rebalance not in REBALANCE_HOLDING_DAYS:
        raise ValueError(f"unknown rebalance schedule {rebalance!r}; expected one of {sorted(REBALANCE_HOLDING_DAYS)}")
    d0 = np.datetime64(prev_ts, "D")
    d1 = np.datetime64(cur_ts, "D")
    if rebalance == "weekly":
        return int((d1.astype("int64") + 3) // 7) != int((d0.astype("int64") + 3) // 7)
    return d1.astype("datetime64[M]") != d0.astype("datetime64[M]")


def next_rebalance_date(cur_ts, rebalance: str) -> str:
    """Calendar ISO date of the next rebalance session after ``cur_ts`` (purely date-based, no look-ahead).

    For ``"daily"``, returns the next weekday; for ``"weekly"``, the Monday of the next ISO week;
    for ``"monthly"``, the first weekday of the next calendar month. If that calendar day is an
    exchange holiday, the engine automatically rebalances on the first trading session after it.
    """
    if rebalance not in REBALANCE_HOLDING_DAYS:
        raise ValueError(f"unknown rebalance schedule {rebalance!r}; expected one of {sorted(REBALANCE_HOLDING_DAYS)}")
    cur: date = np.datetime64(cur_ts, "D").astype(object)
    wd = cur.weekday()
    if rebalance == "daily":
        nxt = cur + timedelta(days=1 if wd < 4 else 7 - wd)
    elif rebalance == "weekly":
        nxt = cur + timedelta(days=7 - wd)
    else:
        nxt = date(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1)
        if nxt.weekday() == 5:
            nxt += timedelta(days=2)
        elif nxt.weekday() == 6:
            nxt += timedelta(days=1)
    return nxt.isoformat()


def drift_step(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Advance held weights through one bar of stock returns with zero trades (hold shares, not weights)."""
    w = np.asarray(w, dtype=np.float64)
    rf = np.where(np.isfinite(r), np.asarray(r, dtype=np.float64), 0.0)
    denom = 1.0 + float(np.dot(w, rf))
    if denom <= 1e-6:
        return np.zeros_like(w)
    return w * (1.0 + rf) / denom


def drift_weights(w: np.ndarray, fwd: np.ndarray, rebal: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Held weights, per-name traded notional, and daily turnover under share-holding between rebalances.

    On rebalance days (``rebal[t]`` is True), the book trades from the drifted pre-trade weights to ``w[t]``.
    On hold days (``rebal[t]`` is False), shares are held untouched: weights drift with each stock's return
    ``w_{t+1} = w_t * (1 + r_t) / (1 + sum(w_t * r_t))`` and traded turnover is identically zero.
    When ``rebal is None`` (``rebalance="daily"``), returns ``w`` and standard daily turnover unchanged.
    """
    w = np.asarray(w, dtype=np.float64)
    if rebal is None:
        prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
        trades = np.abs(w - prev)
        return w, trades, trades.sum(axis=1)
    rb = np.ascontiguousarray(rebal, dtype=np.bool_)
    fw = np.ascontiguousarray(fwd, dtype=np.float64)
    if get_backend() == "numba":
        return _K.drift_weights(np.ascontiguousarray(w, dtype=np.float64), fw, rb)
    T, N = w.shape
    held = np.empty((T, N), dtype=np.float64)
    trades = np.zeros((T, N), dtype=np.float64)
    turnover = np.zeros(T, dtype=np.float64)
    pre = np.zeros(N, dtype=np.float64)
    for t in range(T):
        if rb[t]:
            cur = w[t]
            d = np.abs(cur - pre)
            held[t] = cur
            trades[t] = d
            turnover[t] = float(d.sum())
        else:
            held[t] = pre
        pre = drift_step(held[t], fw[t])
    return held, trades, turnover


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
    rebalance: str = "daily"  # "daily" | "weekly" | "monthly" (first session of each calendar week/month)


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


def make_segments(T: int, cfg: SplitConfig, delay: int = 1, rebalance: str = "daily") -> Segments:
    if not (0 < cfg.train < 1 and 0 < cfg.validation < 1 and cfg.train + cfg.validation < 1):
        raise ValueError("split fractions must be in (0, 1) and leave room for a test segment")
    gap = max(cfg.embargo, delay + rebalance_holding_days(rebalance))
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

    def __init__(self, fwd: np.ndarray, universe: np.ndarray, ctx: EvalContext, cfg: BacktestConfig,
                 dates: np.ndarray | None = None):
        self.cfg = cfg
        self.ctx = ctx
        self.universe = universe
        self.dates = dates
        self._rebal = rebalance_mask(dates, cfg.rebalance)
        self._raw_fwd = np.asarray(fwd, dtype=np.float64)
        self.fwd = np.where(universe, fwd, np.nan)
        self.fwd_rank = cs_rank(ctx, self.fwd)
        self._live_rows = np.isfinite(self.fwd).sum(axis=1) >= cfg.min_assets

    @property
    def rebal_mask(self) -> np.ndarray | None:
        return self._rebal

    def _kernel(self, signal: np.ndarray):
        u, has = _uni(self.ctx, signal.shape)
        sector = self.cfg.neutralize == "sector" and self.ctx.groups is not None and self.ctx.onehot().shape[1] > 0
        cols = np.ascontiguousarray(self.ctx.group_columns() if sector else np.zeros(signal.shape[1]), dtype=np.int64)
        ng = int(self.ctx.onehot().shape[1]) if sector else 1
        return _K.backtest_core(np.ascontiguousarray(signal, dtype=np.float64), u, has, cols, ng, sector,
                                self.fwd, self.fwd_rank, int(self.cfg.min_assets))

    def weights(self, signal: np.ndarray, apply_rebalance: bool = True):
        """Dollar-neutral, gross-1 weights (drifted across hold days when ``apply_rebalance`` is True)."""
        if get_backend() == "numba":
            w, r = self._kernel(signal)[0], None
        else:
            r = cs_rank(self.ctx, signal)  # universe-restricted, centred ranks
            w = self._weights_from_rank(r)
        if apply_rebalance and self._rebal is not None:
            w, _, _ = drift_weights(w, self._raw_fwd, self._rebal)
        return w, r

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

    def run(self, signal: np.ndarray, weights: np.ndarray | None = None,
            apply_rebalance: bool = True) -> FactorRun:
        if weights is None and self._rebal is None and get_backend() == "numba":
            _, pnl, turnover, ic, cov, active = self._kernel(signal)
            ok = active & self._live_rows
            # factor books are dollar-neutral with gross 1: the short side is exactly 0.5 when active
            cost = turnover * self.cfg.cost_bps / 1e4 + 0.5 * borrow_per_bar(self.cfg)
            nan = np.nan
            return FactorRun(pnl_gross=np.where(ok, pnl, nan), cost=np.where(ok, cost, nan),
                             turnover=np.where(ok, turnover, nan), ic=np.where(ok, ic, nan), coverage=cov)
        if weights is None and self._rebal is not None and get_backend() == "numba":
            w_raw, _, _, ic, cov, _ = self._kernel(signal)
            w, _, turnover = drift_weights(w_raw, self._raw_fwd, self._rebal)
            active = np.abs(w).sum(axis=1) > 0
            fz = np.where(np.isfinite(self._raw_fwd), self._raw_fwd, 0.0)
            pnl = (w * fz).sum(axis=1)
            cost = turnover * self.cfg.cost_bps / 1e4 + borrow_cost(w, self.cfg)
            ok = active & self._live_rows
            nan = np.nan
            return FactorRun(pnl_gross=np.where(ok, pnl, nan), cost=np.where(ok, cost, nan),
                             turnover=np.where(ok, turnover, nan), ic=np.where(ok, ic, nan), coverage=cov)
        if weights is None:
            w, r = self.weights(signal, apply_rebalance=False)
        else:
            w = weights
            r = cs_rank(self.ctx, signal) if signal is not None else None
        if apply_rebalance and self._rebal is not None:
            w, _, turnover = drift_weights(w, self._raw_fwd, self._rebal)
            fz = np.where(np.isfinite(self._raw_fwd), self._raw_fwd, 0.0)
        else:
            prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
            turnover = np.abs(w - prev).sum(axis=1)
            fwd_src = self._raw_fwd if self._rebal is not None else self.fwd
            fz = np.where(np.isfinite(fwd_src), fwd_src, 0.0)
        active = np.abs(w).sum(axis=1) > 0
        pnl = (w * fz).sum(axis=1)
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


def long_only_factor_run(bt: "Backtester", signal: np.ndarray, top_fraction: float = 0.3,
                         bench: FactorRun | None = None) -> tuple[FactorRun, FactorRun]:
    """Long-only book and its active return above the equal-weight benchmark for an oriented signal.

    ``signal`` must already be oriented in the profitable long-short direction (higher = buy).
    Returns ``(long_only_run, active_run)`` where ``active_run.pnl_net == long_only_run.pnl_net - bench.pnl_net``.
    """
    w_ls, _ = bt.weights(signal, apply_rebalance=False)
    w_lo = long_only_weights(w_ls, top_fraction)
    lo_run = bt.run(signal, weights=w_lo, apply_rebalance=True)
    b = bench if bench is not None else benchmark_run(bt)
    active = FactorRun(
        pnl_gross=lo_run.pnl_net - b.pnl_net,
        cost=np.zeros_like(lo_run.cost),
        turnover=lo_run.turnover,
        ic=lo_run.ic,
        coverage=lo_run.coverage,
    )
    return lo_run, active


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


def smooth_weights(w: np.ndarray, halflife: float, rebal: np.ndarray | None = None) -> np.ndarray:
    """Exponentially smooth target weights to cut turnover; keeps gross = 1.

    When ``rebal`` is provided, updates occur only on rebalance dates so hold days never trigger trades.
    """
    if not halflife or halflife <= 0:
        return w
    a = 1.0 - 0.5 ** (1.0 / halflife)
    if get_backend() == "numba":
        wa = np.ascontiguousarray(w, dtype=np.float64)
        if rebal is None:
            return _K.smooth_weights(wa, float(a))
        return _K.smooth_weights_rebal(wa, float(a), np.ascontiguousarray(rebal, dtype=np.bool_))
    out = np.empty_like(w)
    cur = np.zeros(w.shape[1])
    for t in range(w.shape[0]):
        if rebal is None or rebal[t]:
            if np.abs(w[t]).sum() == 0:
                cur = np.zeros(w.shape[1])
            else:
                cur = (1 - a) * cur + a * w[t]
                g = np.abs(cur).sum()
                if g > 0:
                    cur = cur / g
        out[t] = cur
    return out

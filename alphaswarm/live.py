"""Production use: daily target positions and factor-health monitoring.

``generate_targets`` turns the saved portfolio (library factors + weights
fitted on train + validation) into target weights, dollar values and share
counts for the latest date in the data. With ``delay=1`` the targets are meant
to be traded at the *next* close, exactly as in the backtest.

``factor_health`` re-scores every library factor on the most recent window so
decaying signals are caught early (alpha decays as it gets crowded).
"""

from __future__ import annotations

import math

import numpy as np

from .analytics.backtest import BacktestConfig, Backtester, next_rebalance_date
from .analytics.metrics import finite, periods_per_year, set_periods_per_year, sharpe
from .analytics.portfolio import PortfolioSpec, book_weights, factor_signal
from .data.panel import MarketPanel, UniverseConfig, build_universe
from .expr.evaluator import Evaluator
from .expr.ops import EvalContext
from .memory import KnowledgeBase

__all__ = ["generate_targets", "factor_health", "build_stack", "spec_weights", "health_table", "LiveError"]


class LiveError(RuntimeError):
    pass


def build_stack(spec_d: dict, panel: MarketPanel):
    """Evaluation stack (universe, evaluator, backtester) for a saved portfolio spec."""
    spec = PortfolioSpec.from_dict(spec_d)
    ucfg = UniverseConfig(**spec_d.get("universe", {}))
    bcfg = BacktestConfig(**spec_d.get("backtest", {}))
    set_periods_per_year(bcfg.bars_per_year)  # annualise as the portfolio was designed (daily vs intraday)
    missing = {f for e in spec.factors for f in _fields(e)} - set(panel.fields)
    if missing:
        raise LiveError(f"data is missing field(s) required by the library: {sorted(missing)}")
    uni = build_universe(panel, ucfg)
    ectx = EvalContext(universe=uni, groups=panel.groups, min_assets=bcfg.min_assets)
    ev = Evaluator(panel.fields, ectx)
    bt = Backtester(panel.forward_returns(bcfg.delay), uni, ectx, bcfg, dates=panel.dates)
    return spec, bcfg, uni, ev, bt


def spec_weights(spec: PortfolioSpec, ev: Evaluator, bt: Backtester, overlay: bool = True, drift: bool = True):
    """Combined signal and the book's target/held weights for every date (risk overlay included)."""
    return book_weights(ev, bt, spec, overlay=overlay, drift=drift)


def _stack(kb: KnowledgeBase, panel: MarketPanel):
    if not kb.portfolio_spec:
        raise LiveError(f"no portfolio saved in {kb.dir}; run research first")
    return build_stack(kb.portfolio_spec, panel)


def _fields(expr: str) -> set[str]:
    import re

    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr))
    from .expr.ops import OPS

    return {t for t in tokens if t not in OPS}


def generate_targets(state_dir, panel: MarketPanel, capital: float = 1_000_000.0, as_of=None):
    """Return a DataFrame of target positions for ``as_of`` (default: last date)."""
    import pandas as pd

    kb = KnowledgeBase(state_dir)
    spec, bcfg, uni, ev, bt = _stack(kb, panel)
    t = panel.T - 1 if as_of is None else panel.date_index(as_of)
    # Use drift=False so decisions never peek at forward returns or emit phantom trades on hold days.
    sig, w = spec_weights(spec, ev, bt, drift=False)
    is_rebal = bt.rebal_mask is None or bool(bt.rebal_mask[t])
    row = w[t]
    prev = w[t - 1] if t > 0 else np.zeros_like(w[t])
    trade_w = (row - prev) if is_rebal else np.zeros_like(row)
    if np.abs(row).sum() == 0:
        raise LiveError(
            f"no positions on {panel.dates[t]}: fewer than {bcfg.min_assets} tradable names with valid signals"
        )
    close = panel.close[t]
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = np.where(np.isfinite(close) & (close > 0), np.round(capital * row / close), 0.0)
    df = pd.DataFrame(
        {
            "ticker": panel.assets,
            "weight": row,
            "target_value": capital * row,
            "last_close": close,
            "target_shares": shares,
            "trade_weight": trade_w,
            "score": sig[t],
            "tradable": uni[t],
        }
    )
    df = df[(df["weight"] != 0) | (df["trade_weight"] != 0)].sort_values("weight", ascending=False)
    df.attrs.update(
        {
            "as_of": str(panel.dates[t]),
            "execute": "next close" if bcfg.delay >= 1 else "this close",
            "rebalance": bcfg.rebalance,
            "rebalance_day": bool(is_rebal),
            "next_rebalance": next_rebalance_date(panel.dates[t], bcfg.rebalance),
            "gross": float(np.abs(row).sum()),
            "net": float(row.sum()),
            "n_long": int((row > 0).sum()),
            "n_short": int((row < 0).sum()),
            "turnover": float(np.abs(trade_w).sum()),
            "factors": len(spec.factors),
        }
    )
    return df.reset_index(drop=True)


def health_table(records, panel: MarketPanel, ev: Evaluator, bt: Backtester, window: int = 126,
                 broken_sharpe: float = -1.0):
    """Recent vs. long-run performance of factor records on ``panel``."""
    import pandas as pd

    rows = []
    delay = bt.cfg.delay
    recent = slice(max(0, panel.T - window - 1 - delay), panel.T)
    for rec in records:
        try:
            run = bt.run(factor_signal(ev, rec.expr))
        except Exception as exc:
            rows.append({"key": rec.key, "expr": rec.expr, "status": "error", "error": str(exc)})
            continue
        net = run.pnl_net
        sr_all, sr_recent = sharpe(net), sharpe(net[recent])
        ic_recent = finite(run.ic[recent])
        # Is performance significantly below what validation promised? Validated Sharpe
        # ratios are optimistic, so the expectation is haircut by half. Two windows:
        # the recent one (is it decaying now?) and everything since acceptance (all the
        # genuinely out-of-sample evidence there is).
        expected = 0.5 * max(float(rec.validation.get("sharpe") or 0.0), 0.0)

        def z_score(x, expected=expected):
            n = int(np.isfinite(x).sum())
            sr = sharpe(x)
            return ((sr - expected) / math.sqrt(periods_per_year() / n), sr) if n >= 20 and np.isfinite(sr) else (0.0, sr)

        z, _ = z_score(net[recent])
        z_live, sr_live = 0.0, float("nan")
        acc = getattr(rec, "accepted_through", None)
        if acc:
            start = int(np.searchsorted(panel.dates, np.datetime64(acc).astype(panel.dates.dtype), side="right"))
            if start < panel.T:
                z_live, sr_live = z_score(net[start:])
        status = "ok"
        if z < -2.0 and sr_recent < 0:
            status = "decaying"
        if (z < -3.0 and sr_recent < broken_sharpe) or (z_live < -3.0 and sr_live < broken_sharpe):
            status = "broken"
        rows.append(
            {
                "key": rec.key,
                "expr": rec.expr,
                "sharpe_full": sr_all,
                "sharpe_recent": sr_recent,
                "validation_sharpe": rec.validation.get("sharpe"),
                "ic_recent": float(ic_recent.mean()) if ic_recent.size else float("nan"),
                "turnover": float(np.nanmean(run.turnover[recent])) if np.isfinite(run.turnover[recent]).any() else float("nan"),
                "z_vs_expected": z,
                "sharpe_since_acceptance": sr_live,
                "z_since_acceptance": z_live,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def factor_health(state_dir, panel: MarketPanel, window: int = 126):
    """Recent vs. long-run performance of every active library factor."""
    kb = KnowledgeBase(state_dir)
    spec, bcfg, uni, ev, bt = _stack(kb, panel)
    df = health_table(kb.active_factors(), panel, ev, bt, window)
    return df.rename(columns={"sharpe_recent": f"sharpe_last_{window}d"}).drop(columns=["key"], errors="ignore")

"""Production use: daily target positions and factor-health monitoring.

``generate_targets`` turns the saved portfolio (library factors + weights
fitted on train + validation) into target weights, dollar values and share
counts for the latest date in the data. With ``delay=1`` the targets are meant
to be traded at the *next* close, exactly as in the backtest.

``factor_health`` re-scores every library factor on the most recent window so
decaying signals are caught early (alpha decays as it gets crowded).
"""

from __future__ import annotations

import numpy as np

from .analytics.backtest import BacktestConfig, Backtester, smooth_weights
from .analytics.metrics import finite, sharpe
from .analytics.portfolio import PortfolioSpec, combine, factor_signal
from .data.panel import MarketPanel, UniverseConfig, build_universe
from .expr.evaluator import Evaluator
from .expr.ops import EvalContext
from .memory import KnowledgeBase

__all__ = ["generate_targets", "factor_health", "LiveError"]


class LiveError(RuntimeError):
    pass


def _stack(kb: KnowledgeBase, panel: MarketPanel):
    spec_d = kb.portfolio_spec
    if not spec_d:
        raise LiveError(f"no portfolio saved in {kb.dir}; run research first")
    spec = PortfolioSpec.from_dict(spec_d)
    ucfg = UniverseConfig(**spec_d.get("universe", {}))
    bcfg = BacktestConfig(**spec_d.get("backtest", {}))
    missing = {f for e in spec.factors for f in _fields(e)} - set(panel.fields)
    if missing:
        raise LiveError(f"data is missing field(s) required by the library: {sorted(missing)}")
    uni = build_universe(panel, ucfg)
    ectx = EvalContext(universe=uni, groups=panel.groups, min_assets=bcfg.min_assets)
    ev = Evaluator(panel.fields, ectx)
    bt = Backtester(panel.forward_returns(bcfg.delay), uni, ectx, bcfg)
    return spec, bcfg, uni, ev, bt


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
    sig = combine(ev, spec.factors, spec.weights)
    w, _ = bt.weights(sig)
    w = smooth_weights(w, spec.halflife)
    row, prev = w[t], (w[t - 1] if t > 0 else np.zeros_like(w[t]))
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
            "trade_weight": row - prev,
            "score": sig[t],
            "tradable": uni[t],
        }
    )
    df = df[(df["weight"] != 0) | (df["trade_weight"] != 0)].sort_values("weight", ascending=False)
    df.attrs.update(
        {
            "as_of": str(panel.dates[t]),
            "execute": "next close" if bcfg.delay >= 1 else "this close",
            "gross": float(np.abs(row).sum()),
            "net": float(row.sum()),
            "n_long": int((row > 0).sum()),
            "n_short": int((row < 0).sum()),
            "turnover": float(np.abs(row - prev).sum()),
            "factors": len(spec.factors),
        }
    )
    return df.reset_index(drop=True)


def factor_health(state_dir, panel: MarketPanel, window: int = 126):
    """Recent vs. long-run performance of every active library factor."""
    import pandas as pd

    kb = KnowledgeBase(state_dir)
    spec, bcfg, uni, ev, bt = _stack(kb, panel)
    rows = []
    recent = slice(max(0, panel.T - window - 1 - bcfg.delay), panel.T)
    for rec in kb.active_factors():
        try:
            run = bt.run(factor_signal(ev, rec.expr))
        except Exception as exc:
            rows.append({"expr": rec.expr, "status": f"error: {exc}"})
            continue
        net = run.pnl_net
        sr_all, sr_recent = sharpe(net), sharpe(net[recent])
        ic_recent = finite(run.ic[recent])
        status = "ok"
        if np.isfinite(sr_recent) and sr_recent < 0:
            status = "decaying" if (rec.validation.get("sharpe") or 0) > 0 else "weak"
        if np.isfinite(sr_recent) and np.isfinite(sr_all) and sr_recent < -1.0:
            status = "broken"
        rows.append(
            {
                "expr": rec.expr,
                "sharpe_full": sr_all,
                f"sharpe_last_{window}d": sr_recent,
                "validation_sharpe": rec.validation.get("sharpe"),
                "ic_recent": float(ic_recent.mean()) if ic_recent.size else float("nan"),
                "turnover": float(np.nanmean(run.turnover[recent])),
                "status": status,
            }
        )
    return pd.DataFrame(rows)

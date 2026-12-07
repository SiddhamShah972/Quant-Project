"""Sequential out-of-sample walk-forward evaluation across K test windows.

A single holdout window of ~1.5 years can pass or fail by luck. Walk-forward splits
history into sequential test windows (e.g. yearly): for each window, research runs on a
physically truncated prefix ending ``embargo`` sessions before the test window begins,
freezes the resulting portfolio, and measures it out of sample on that window against
the equal-weight universe benchmark.

Shares the core evaluation stack (:class:`Swarm`, :func:`portfolio_run`,
:func:`benchmark_run`, :func:`summarize_returns`) with the single-run research loop and
autopilot, while keeping each fold clean of operational state-machine mechanics (mid-window
retirements, drawdown scaling, adaptive research backoff).
"""

from __future__ import annotations

import copy
import csv
import gc
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import fsutil
from .analytics.backtest import benchmark_run, rebalance_holding_days
from .analytics.metrics import finite, max_drawdown, periods_per_year, set_periods_per_year, sharpe, summarize_returns
from .analytics.portfolio import PortfolioSpec, portfolio_run
from .config import RunConfig, WalkForwardConfig
from .data.panel import MarketPanel
from .memory import _clean_floats, atomic_write_json
from .orchestrator import Swarm, _eval_stack, load_panel

log = logging.getLogger("alphaswarm.walkforward")

__all__ = ["Fold", "make_folds", "run_walkforward", "write_walkforward_report"]


@dataclass(frozen=True)
class Fold:
    """One sequential walk-forward split: research on [train_start, train_end), test on [test_start, test_end)."""

    index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def make_folds(T: int, wf: WalkForwardConfig, embargo: int) -> list[Fold]:
    """Partition ``T`` sessions into K sequential out-of-sample test windows with an embargo before each."""
    step = wf.step_days if wf.step_days > 0 else wf.window_days
    folds: list[Fold] = []
    test_start = int(wf.min_train_days) + int(embargo)
    idx = 0
    while test_start + wf.min_window_days <= T:
        test_end = min(T, test_start + wf.window_days)
        train_end = test_start - int(embargo)
        train_start = max(0, train_end - wf.lookback_days) if wf.lookback_days > 0 else 0
        folds.append(Fold(index=idx, train_start=train_start, train_end=train_end,
                          test_start=test_start, test_end=test_end))
        idx += 1
        test_start += step
    if not folds:
        need = int(wf.min_train_days) + int(embargo) + int(wf.min_window_days)
        raise ValueError(
            f"history has {T} sessions, need at least {need} for walk-forward "
            f"(min_train_days={wf.min_train_days} + embargo={embargo} + min_window_days={wf.min_window_days})"
        )
    return folds


def _series_metrics(net: np.ndarray) -> dict:
    f = finite(net)
    st = summarize_returns(net)
    total = float(np.prod(1.0 + f) - 1.0) if f.size else float("nan")
    return {
        "n_days": int(f.size),
        "sharpe": st["sharpe"],
        "total_return": total,
        "ann_return": st["ann_return"],
        "ann_vol": st["ann_vol"],
        "max_drawdown": max_drawdown(net),
    }


def _evaluate_fold(
    cfg: RunConfig,
    panel: MarketPanel,
    fold: Fold,
    out_dir: Path,
    rounds: int | None = None,
    llm_client=None,
) -> tuple[dict, list[dict]]:
    """Run research strictly on ``panel[train_start:train_end]`` and evaluate frozen portfolio on ``[test_start:test_end]``."""
    t0 = time.perf_counter()
    research_panel = panel.slice(fold.train_start, fold.train_end)
    fold_dir = out_dir / f"fold_{fold.index:02d}"
    fold_cfg = copy.deepcopy(cfg)
    fold_cfg.state_dir = str(fold_dir)
    fold_cfg.search.seed = int(cfg.search.seed) + fold.index
    if rounds is not None:
        fold_cfg.search.rounds = rounds

    swarm = Swarm(fold_cfg, panel=research_panel, llm_client=llm_client)
    try:
        swarm.run()
        spec: PortfolioSpec | None = swarm.final_spec
        n_active = len(swarm.kb.active_factors())
        factors = [r.expr for r in swarm.kb.active_factors()]
        n_trials = swarm.kb.n_trials
        n_val_trials = swarm.kb.n_validation_trials
    finally:
        swarm.release()
        del swarm
        gc.collect()

    # Evaluate on data up to fold.test_end + (1 + delay) so the last 1+delay signal days of the window
    # receive their realised forward returns without gaps between stitched folds (research never saw >= train_end).
    eval_end = min(panel.T, fold.test_end + 1 + fold_cfg.backtest.delay)
    eval_panel = panel.slice(0, eval_end)
    _, _, ev, bt = _eval_stack(eval_panel, fold_cfg, fold_cfg.cache_mb * 2**20)
    bench = benchmark_run(bt)
    sl = slice(fold.test_start, fold.test_end)
    bench_net = bench.pnl_net[sl]

    if spec is not None:
        run, _ = portfolio_run(ev, bt, spec)
        port_net = run.pnl_net[sl]
        active_net = port_net - bench_net
        status = "active"
        label = f"{len(spec.factors)} factor(s)"
        spec_dict = spec.to_dict()
        turnover = float(np.nanmean(run.turnover[sl][np.isfinite(run.pnl_gross[sl])])) if np.isfinite(
            run.pnl_gross[sl]
        ).any() else float("nan")
    elif cfg.portfolio.long_only:
        # Long-only investor with no surviving factor holds the equal-weight market (active return = 0)
        port_net = bench_net.copy()
        active_net = np.where(np.isfinite(bench_net), 0.0, np.nan)
        status = "no_signal"
        label = "no signal → market"
        spec_dict = None
        turnover = float(np.nanmean(bench.turnover[sl][np.isfinite(bench.pnl_gross[sl])])) if np.isfinite(
            bench.pnl_gross[sl]
        ).any() else float("nan")
    else:
        port_net = np.where(np.isfinite(bench_net), 0.0, np.nan)
        active_net = np.where(np.isfinite(bench_net), 0.0, np.nan)
        status = "no_signal"
        label = "no signal → flat"
        spec_dict = None
        turnover = 0.0

    ev.clear()
    port_m = _series_metrics(port_net)
    bench_m = _series_metrics(bench_net)
    active_m = _series_metrics(active_net)
    if status == "no_signal":
        # Exact zero active series has 0 std -> define active metrics cleanly as 0 / no edge
        active_m["total_return"] = 0.0
        active_m["ann_return"] = 0.0
        active_m["sharpe"] = float("nan")
        outcome = "no edge"
    else:
        edge_metric = active_m["total_return"] if cfg.portfolio.long_only else port_m["total_return"]
        outcome = "positive" if (np.isfinite(edge_metric) and edge_metric > 0.0) else "negative"

    fold_dates = eval_panel.dates[sl]
    daily_rows = []
    for d, pn, bn, an in zip(fold_dates, port_net, bench_net, active_net):
        daily_rows.append({
            "date": str(d),
            "fold": fold.index,
            "status": status,
            "net_return": float(pn) if np.isfinite(pn) else None,
            "benchmark_return": float(bn) if np.isfinite(bn) else None,
            "active_return": float(an) if np.isfinite(an) else None,
        })

    info = {
        "fold": fold.index,
        "train_start": str(panel.dates[fold.train_start]),
        "train_end": str(panel.dates[fold.train_end - 1]),
        "train_days": fold.train_end - fold.train_start,
        "test_start": str(panel.dates[fold.test_start]),
        "test_end": str(panel.dates[fold.test_end - 1]),
        "test_days": fold.test_end - fold.test_start,
        "status": status,
        "label": label,
        "outcome": outcome,
        "n_factors": n_active,
        "factors": factors,
        "spec": spec_dict,
        "trials": n_trials,
        "validation_trials": n_val_trials,
        "turnover": turnover,
        "portfolio": port_m,
        "benchmark": bench_m,
        "active": active_m,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return info, daily_rows


def run_walkforward(
    cfg: RunConfig,
    panel: MarketPanel | None = None,
    rounds: int | None = None,
    llm_client=None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    """Run K-window walk-forward evaluation and write Markdown, JSON, and CSV reports."""
    cfg = cfg.validate()
    set_periods_per_year(cfg.backtest.bars_per_year)
    full = panel if panel is not None else load_panel(cfg.data)
    embargo = max(int(cfg.split.embargo), int(cfg.backtest.delay) + rebalance_holding_days(cfg.backtest.rebalance))
    folds = make_folds(full.T, cfg.walkforward, embargo=embargo)
    out_dir = Path(cfg.state_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")

    windows: list[dict] = []
    all_rows: list[dict] = []
    for fold in folds:
        info, daily = _evaluate_fold(cfg, full, fold, out_dir, rounds=rounds, llm_client=llm_client)
        windows.append(info)
        all_rows.extend(daily)
        if progress:
            progress(info)

    non_overlapping = cfg.walkforward.step_days == 0 or cfg.walkforward.step_days >= cfg.walkforward.window_days
    stitched = None
    if non_overlapping and all_rows:
        p_arr = np.array([np.nan if r["net_return"] is None else r["net_return"] for r in all_rows], dtype=float)
        b_arr = np.array([np.nan if r["benchmark_return"] is None else r["benchmark_return"] for r in all_rows],
                         dtype=float)
        a_arr = np.array([np.nan if r["active_return"] is None else r["active_return"] for r in all_rows], dtype=float)
        stitched = {
            "portfolio": _series_metrics(p_arr),
            "benchmark": _series_metrics(b_arr),
            "active": _series_metrics(a_arr),
        }

    n_win = len(windows)
    n_no_edge = sum(w["outcome"] == "no edge" for w in windows)
    n_pos_active = sum(
        w["status"] == "active" and np.isfinite(w["active"]["total_return"]) and w["active"]["total_return"] > 0
        for w in windows
    )
    n_pos_net = sum(
        w["status"] == "active" and np.isfinite(w["portfolio"]["total_return"]) and w["portfolio"]["total_return"] > 0
        for w in windows
    )
    result = {
        "data": {"source": cfg.data.source, "path": cfg.data.path, "assets": full.N, "days": full.T,
                 "start": str(full.dates[0]), "end": str(full.dates[-1]), "fingerprint": full.fingerprint()},
        "config": {"rebalance": cfg.backtest.rebalance, "delay": cfg.backtest.delay, "cost_bps": cfg.backtest.cost_bps,
                   "long_only": cfg.portfolio.long_only, "top_fraction": cfg.portfolio.top_fraction,
                   "embargo": embargo, "window_days": cfg.walkforward.window_days,
                   "min_train_days": cfg.walkforward.min_train_days, "lookback_days": cfg.walkforward.lookback_days},
        "counts": {
            "total": n_win,
            "active_folds": n_win - n_no_edge,
            "no_edge": n_no_edge,
            "positive_active": n_pos_active,
            "positive_net": n_pos_net,
        },
        "stitched": stitched,
        "windows": windows,
        "daily_rows": all_rows,
    }
    report_path = write_walkforward_report(result, out_dir)
    result["report"] = str(report_path)
    return result


def _f(x, nd: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_walkforward_report(result: dict, out_dir: str | Path) -> Path:
    """Write ``walkforward_report.md``, ``walkforward.json``, and ``walkforward_returns.csv`` atomically."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = result["data"]
    c = result["config"]
    cnt = result["counts"]
    wins = result["windows"]
    lines: list[str] = []
    w = lines.append

    w("# AlphaSwarm walk-forward evaluation")
    w("")
    w(f"Data `{d['source']}`" + (f" (`{d['path']}`)" if d.get("path") else "")
      + f" · {d['assets']} assets × {d['days']} days ({d['start']} → {d['end']}) · fingerprint `{d['fingerprint']}`")
    w("")
    w("## Setup")
    w("")
    mode_txt = f"long-only (top {c['top_fraction']:.0%}; no-signal folds hold equal-weight market)" if c["long_only"] \
        else "dollar-neutral long-short (no-signal folds stay flat)"
    w(_table(
        ["Item", "Value"],
        [
            ["Mode", mode_txt],
            ["Rebalance", f"{c['rebalance']} (delay {c['delay']}d, cost {c['cost_bps']} bps/side)"],
            ["Windows", f"{cnt['total']} sequential windows × {c['window_days']}d (min train {c['min_train_days']}d, "
                        f"embargo {c['embargo']}d, lookback {'expanding' if not c['lookback_days'] else str(c['lookback_days']) + 'd'})"],
            ["Outcome summary", f"positive active: {cnt['positive_active']}/{cnt['total']} · "
                                f"positive net (active folds): {cnt['positive_net']}/{cnt['total']} · "
                                f"no edge: {cnt['no_edge']}/{cnt['total']}"],
        ],
    ))
    w("")
    w("## Per-window out-of-sample results")
    w("")
    rows = []
    for win in wins:
        pm, bm, am = win["portfolio"], win["benchmark"], win["active"]
        rows.append([
            str(win["fold"]),
            f"{win['test_start']} → {win['test_end']} ({win['test_days']}d)",
            f"≤ {win['train_end']}",
            win["label"],
            _f(pm["sharpe"]),
            _f(pm["total_return"], 1, True),
            _f(bm["total_return"], 1, True),
            _f(am["total_return"], 1, True),
            _f(am["sharpe"]),
            _f(pm["max_drawdown"], 1, True),
            win["outcome"],
        ])
    w(_table(
        ["Fold", "Test window", "Research cutoff", "Portfolio", "Net SR", "Return", "Market", "Active",
         "Info ratio", "Max DD", "Outcome"],
        rows,
    ))
    w("")
    st = result.get("stitched")
    if st:
        pm, bm, am = st["portfolio"], st["benchmark"], st["active"]
        w("## Stitched out-of-sample summary")
        w("")
        w(_table(
            ["Series", "Days", "Net Sharpe", "Total return", "Ann. return", "Ann. vol", "Max DD"],
            [
                ["Walk-forward book", str(pm["n_days"]), _f(pm["sharpe"]), _f(pm["total_return"], 1, True),
                 _f(pm["ann_return"], 1, True), _f(pm["ann_vol"], 1, True), _f(pm["max_drawdown"], 1, True)],
                ["Equal-weight market", str(bm["n_days"]), _f(bm["sharpe"]), _f(bm["total_return"], 1, True),
                 _f(bm["ann_return"], 1, True), _f(bm["ann_vol"], 1, True), _f(bm["max_drawdown"], 1, True)],
                ["Active (book − market)", str(am["n_days"]), _f(am["sharpe"]), _f(am["total_return"], 1, True),
                 _f(am["ann_return"], 1, True), _f(am["ann_vol"], 1, True), _f(am["max_drawdown"], 1, True)],
            ],
        ))
        w("")

    w("## Caveats")
    w("")
    w("- Each fold's research sees only data strictly before `test_start - embargo`; the frozen portfolio is then "
      "evaluated on the untouched test window.")
    w("- When no factor survives the critic in a fold, a long-only book holds the equal-weight universe benchmark "
      "(active return = 0, labelled `no signal → market` and counted as `no edge`).")
    w("")

    md_path = out / "walkforward_report.md"
    tmp_md = out / ".walkforward_report.md.tmp"
    tmp_md.write_text("\n".join(lines), encoding="utf-8")
    fsutil.replace(tmp_md, md_path)

    payload = {k: v for k, v in result.items() if k != "daily_rows"}
    atomic_write_json(out / "walkforward.json", _clean_floats(json.loads(json.dumps(payload, default=str))))

    csv_path = out / "walkforward_returns.csv"
    tmp_csv = out / ".walkforward_returns.csv.tmp"
    with open(tmp_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["date", "fold", "status", "net_return", "benchmark_return", "active_return"])
        for r in result.get("daily_rows", []):
            wr.writerow([
                r["date"],
                r["fold"],
                r["status"],
                "" if r["net_return"] is None else f"{r['net_return']:.8f}",
                "" if r["benchmark_return"] is None else f"{r['benchmark_return']:.8f}",
                "" if r["active_return"] is None else f"{r['active_return']:.8f}",
            ])
    fsutil.replace(tmp_csv, csv_path)
    return md_path

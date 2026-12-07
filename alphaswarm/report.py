"""Human-readable research report (Markdown) plus machine-readable JSON/CSV."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from .memory import _clean_floats, atomic_write_json

__all__ = ["write_report"]


def _f(x, nd=2, pct=False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if pct:
        return f"{100 * x:.{nd}f}%"
    return f"{x:.{nd}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _money(x: float) -> str:
    if not math.isfinite(x):
        return "above the largest size tested"
    return f"${x / 1e9:.1f}B" if x >= 1e9 else f"${x / 1e6:.0f}M"


def _analytics_sections(w, holdout: dict) -> None:
    p = holdout["portfolio"]
    cap = p.get("capacity")
    if cap and cap.get("curve"):
        w("## Capacity (market impact)")
        w("")
        w(f"Trades re-priced with a square-root impact model (cost ≈ {cap['eta']} × daily volatility × √participation, "
          f"plus {cap['fixed_bps']} bps), on the holdout segment. Without impact the net Sharpe is "
          f"{_f(cap['no_impact_sharpe'])}; it halves at about **{_money(cap['capacity_aum'])}**.")
        w("")
        rows = [[_money(r["aum"]), _f(r["sharpe"]), _f(r["ann_return"], 1, True), _f(r["ann_cost"], 2, True)]
                for r in cap["curve"]]
        w(_table(["Capital", "Net Sharpe", "Ann. return", "Ann. cost"], rows))
        w("")
    st, si = p.get("styles_test") or {}, p.get("styles_insample") or {}
    if "r2" in st or "r2" in si:
        w("## Style exposure and residual alpha")
        w("")
        w("Returns regressed on long-short market, size, momentum (12-1), short-term reversal and low-volatility "
          "portfolios built from the same data. Residual alpha is what the styles do not explain; t-statistics "
          "use Newey-West errors.")
        w("")
        names = ("market", "size", "momentum", "reversal", "low_vol")
        rows = []
        for label, a in (("Portfolio, holdout", st), ("Portfolio, train + validation", si)):
            if "r2" in a:
                rows.append([label, _f(a["r2"]), _f(a["alpha_ann"], 1, True), _f(a["alpha_t"], 1)]
                            + [_f(a["betas"].get(n), 2) for n in names])
        for fac in holdout.get("factors", []):
            a = fac.get("styles") or {}
            if "r2" in a:
                rows.append([f"`{fac['expr']}`", _f(a["r2"]), _f(a["alpha_ann"], 1, True), _f(a["alpha_t"], 1)]
                            + [_f(a["betas"].get(n), 2) for n in names])
        w(_table(["Series", "R²", "Residual alpha", "t", "Market", "Size", "Momentum", "Reversal", "Low vol"], rows))
        w("")
    decs = [(f["expr"], f.get("decay")) for f in holdout.get("factors", []) if f.get("decay")]
    if decs:
        lags = list(decs[0][1]["ic"])
        w("## Alpha decay")
        w("")
        w("Rank IC of each factor against the return h bars after the first tradeable bar (validation segment). "
          "A short half-life needs fast trading; a long one can be smoothed to save costs.")
        w("")
        def hl(v):
            return f"> {lags[-1]}" if v == float("inf") else _f(v, 1)

        rows = [[f"`{e}`"] + [_f(d["ic"][h], 4) for h in lags] + [hl(d["half_life"])] for e, d in decs]
        w(_table(["Factor"] + [f"h={h}" for h in lags] + ["Half-life (bars)"], rows))
        w("")


def _risk_text(rc) -> str:
    from .analytics.risk import risk_enabled

    if not risk_enabled(rc):
        return "off (dollar-neutral, gross 1)"
    parts = []
    if rc.target_vol > 0:
        parts.append(f"target volatility {rc.target_vol:.0%} (max gross {rc.max_gross:g})")
    if rc.beta_neutral:
        parts.append("beta-neutral")
    if rc.max_weight > 0:
        parts.append(f"max {rc.max_weight:.1%} per name")
    return ", ".join(parts) + f"; PCA risk model, {rc.model_factors} factors, {rc.model_window}-bar window"


def _compute_text(swarm) -> str:
    c = getattr(swarm, "compute", None) or {}
    cpu = {"numba": "compiled multicore kernels (numba)", "numpy": "NumPy"}.get(c.get("cpu"), c.get("cpu", "?"))
    gpu = "screening on GPU" if c.get("gpu") else "GPU not used"
    return f"{cpu}; {gpu} ({c.get('gpu_reason', '')})"


def write_report(swarm, holdout: dict | None, out_dir: str | Path | None = None) -> Path:
    out = Path(out_dir or swarm.state_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = swarm.cfg
    kb = swarm.kb
    panel = swarm.full_panel
    hist = swarm.history
    seg = swarm.segments.as_dict(panel.dates)
    lines: list[str] = []
    w = lines.append

    w("# AlphaSwarm research report")
    w("")
    w(f"Run `{swarm.run_id}` · state `{swarm.state_dir}` · data fingerprint `{kb.meta.get('fingerprint')}`")
    w("")
    w("## Setup")
    w("")
    w(_table(
        ["Item", "Value"],
        [
            ["Data source", cfg.data.source + (f" ({cfg.data.path})" if cfg.data.path else "")],
            ["Assets / dates", f"{panel.N} / {panel.T} ({panel.dates[0]} → {panel.dates[-1]})"],
            ["Avg tradable names", _f(float(swarm.ctx.universe.sum(axis=1).mean()), 0)],
            ["Train", f"{seg['train'][0]} → {seg['train'][1]} ({seg['train'][2]} days)"],
            ["Validation", f"{seg['validation'][0]} → {seg['validation'][1]} ({seg['validation'][2]} days)"],
            ["Test (holdout)", f"{seg['test'][0]} → {seg['test'][1]} ({seg['test'][2]} days)"],
            ["Execution", f"delay {cfg.backtest.delay} day(s), rebalance {cfg.backtest.rebalance}, "
                          f"cost {cfg.backtest.cost_bps} bps per unit traded, "
                          + (f"borrow {cfg.backtest.borrow_bps:g} bps a year on shorts, " if cfg.backtest.borrow_bps > 0
                             else "") + f"{cfg.backtest.neutralize}-neutral, "
                          + (f"factors screened long-short + gated long-only (top {cfg.portfolio.top_fraction:.0%}); "
                             "portfolio long-only" if cfg.portfolio.long_only else "dollar-neutral, gross 1")],
            ["Compute", _compute_text(swarm)],
            ["Risk overlay", _risk_text(cfg.risk)],
            ["Critic", f"val Sharpe ≥ {cfg.critic.min_val_sharpe}, DSR ≥ {cfg.critic.min_dsr}, "
                       f"max abs corr to library ≤ {cfg.critic.max_corr}, cost drag ≤ {cfg.critic.max_cost_drag:.0%}"
                       + (f", long-only active val SR {'>' if cfg.critic.min_long_only_val_sharpe == 0 else '≥'} "
                          f"{cfg.critic.min_long_only_val_sharpe:g}" if cfg.portfolio.long_only else "")],
        ],
    ))
    w("")

    if holdout and holdout.get("portfolio"):
        p = holdout["portfolio"]
        w("## Portfolio (combined library)")
        w("")
        w(f"Method `{p['spec']['method']}`, turnover half-life {p['spec']['halflife']} days, "
          f"{len(p['spec']['factors'])} factors. Weights fitted on train + validation only.")
        if p["spec"].get("long_only"):
            w("")
            w(f"**Long-only**: holds the top {p['spec'].get('top_fraction', 0.3):.0%} of the universe, fully invested, "
              "no shorts. Most of a long-only book's return is the market's, so judge it by the *active* rows "
              "below (return above an equal-weight basket of the same stocks; the active Sharpe is the "
              "information ratio).")
        w("")
        rows = []
        for name in ("train", "validation", "test"):
            s = p[name]
            rows.append([name + (" (holdout)" if name == "test" else ""), _f(s["sharpe"]), _f(s["sharpe_gross"]),
                         _f(s["ann_return"], 1, True), _f(s["ann_vol"], 1, True), _f(s["max_drawdown"], 1, True),
                         _f(s["ic"], 4), _f(s["turnover"], 2)])
        w(_table(["Segment", "Net Sharpe", "Gross Sharpe", "Ann. return", "Ann. vol", "Max DD", "IC", "Daily turnover"], rows))
        w("")
        if p.get("benchmark") and p.get("active"):
            rows = []
            for name in ("train", "validation", "test"):
                b, a_ = p["benchmark"][name], p["active"][name]
                rows.append([name + (" (holdout)" if name == "test" else ""), _f(b["sharpe"]),
                             _f(b["ann_return"], 1, True), _f(a_["ann_return"], 1, True), _f(a_["ann_vol"], 1, True),
                             _f(a_["sharpe"])])
            w("Against the market (equal-weight basket of the same universe):")
            w("")
            w(_table(["Segment", "Market Sharpe", "Market return", "Active return", "Tracking error",
                      "Information ratio"], rows))
            w("")
        views = holdout.get("holdout_views", 1)
        if views > 1:
            w(f"> **Warning:** the holdout has now been evaluated {views} times for this state directory. "
              "Every look leaks information; treat the test numbers as optimistic.")
            w("")

    if holdout and holdout.get("portfolio"):
        _analytics_sections(w, holdout)

    w("## Factor library")
    w("")
    facs = holdout["factors"] if holdout else []
    if facs:
        has_lo = cfg.portfolio.long_only and any(f.get("long_only") for f in facs)
        rows = []
        for f in facs:
            row = [f"`{f['expr']}`", f["origin"], _f(f["train"]["sharpe"]), _f(f["validation"]["sharpe"]),
                   _f(f["test"]["sharpe"]), _f(f["dsr"], 3), _f(f["validation"]["ic"], 4),
                   _f(f["validation"]["turnover"], 2)]
            if has_lo:
                lo = f.get("long_only") or {}
                row += [_f((lo.get("validation") or {}).get("sharpe")), _f(lo.get("val_dsr"), 3),
                        _f((lo.get("test") or {}).get("sharpe"))]
            rows.append(row)
        headers = ["Expression", "Origin", "Train SR", "Val SR", "Test SR", "DSR", "Val IC", "Turnover"]
        if has_lo:
            headers += ["LO Active Val SR", "LO Active DSR", "LO Active Test SR"]
        w(_table(headers, rows))
    else:
        lib = kb.active_factors()
        if lib:
            has_lo = cfg.portfolio.long_only and any(r.long_only for r in lib)
            rows = []
            for r in lib:
                row = [f"`{r.expr}`", r.origin, _f(r.train.get("sharpe")), _f(r.validation.get("sharpe")), _f(r.dsr, 3)]
                if has_lo:
                    lo = r.long_only or {}
                    row += [_f(lo.get("val_active_sharpe")), _f(lo.get("val_active_dsr"), 3)]
                rows.append(row)
            headers = ["Expression", "Origin", "Train SR", "Val SR", "DSR"]
            if has_lo:
                headers += ["LO Active Val SR", "LO Active DSR"]
            w(_table(headers, rows))
        else:
            w("No factor passed the critic. On a market without exploitable structure, that is the correct outcome.")
    w("")
    retired = [r for r in kb.library.values() if r.status == "retired"]
    if retired:
        w("Retired factors: " + "; ".join(f"`{r.expr}` ({r.retired_reason})" for r in retired))
        w("")

    if holdout and holdout.get("planted_recovery"):
        w("## Planted-signal recovery (synthetic data)")
        w("")
        rows = [[k, f"`{v['planted']}`", f"`{v['best_match']}`", _f(v["rank_corr"], 3)]
                for k, v in holdout["planted_recovery"].items()]
        w(_table(["Planted signal", "True expression", "Closest library factor", "Avg rank corr"], rows))
        w("")

    w("## Research process")
    w("")
    n_eval = sum(h["evaluated"] for h in hist)
    secs = sum(h["seconds"] for h in hist)
    reasons = Counter()
    for h in hist:
        reasons.update(h.get("rejections", {}))
    w(_table(
        ["Metric", "Value"],
        [
            ["Rounds (this run / all runs)", f"{len(hist)} / {kb.meta.get('rounds_total', len(hist))}"],
            ["Hypotheses evaluated (this run)", str(n_eval)],
            ["Hypotheses in ledger (all runs)", str(kb.n_trials)],
            ["Validation trials (all runs)", str(kb.n_validation_trials)],
            ["Accepted this run", str(sum(h["accepted"] for h in hist))],
            ["Throughput", f"{n_eval / secs:.1f} hypotheses/s" if secs else "–"],
            ["Rejection reasons", ", ".join(f"{k}: {v}" for k, v in reasons.most_common()) or "–"],
        ],
    ))
    w("")
    if hist:
        rows = [[h["round"], h["evaluated"], _f(h["best_fitness"]), h["submitted"], h["accepted"], h["library_size"],
                 _f(h["portfolio_val_sharpe"]), _f(h["policy"]["submit_threshold"]), _f(h["policy"]["immigrant_frac"])]
                for h in hist]
        w("<details><summary>Round-by-round</summary>\n")
        w(_table(["Round", "Evaluated", "Best fitness", "Submitted", "Accepted", "Library", "Portfolio val SR",
                  "Submit bar", "Immigrants"], rows))
        w("\n</details>")
        w("")

    w("## Self-improvement")
    w("")
    if swarm.meta.changes_log:
        def fmt(v):
            return f"{v:.3g}" if isinstance(v, float) else str(v)

        rows = [[c["round"], ", ".join(f"{k}: {fmt(c['before'][k])} → {fmt(v)}" for k, v in c["changes"].items()),
                 "; ".join(c["rationale"])] for c in swarm.meta.changes_log]
        w("Policy changes made by the meta agent:")
        w("")
        w(_table(["Round", "Change", "Why"], rows))
    else:
        w("The meta agent made no policy changes this run.")
    w("")
    if hist:
        first, last = hist[0]["operator_success"], hist[-1]["operator_success"]
        rows = [[op, _f(first.get(op), 2), _f(last.get(op), 2)] for op in sorted(last, key=last.get, reverse=True)]
        w("Variation-operator success rates learned by the research agent (posterior mean):")
        w("")
        w(_table(["Operator", "After round 1", "Now"], rows))
        w("")
    top = swarm.researcher.top_primitives(8)
    w("Most-favoured primitives (grammar priors): " + ", ".join(f"`{k}` ×{v:.2f}" for k, v in top))
    w("")

    w("## Agent communication")
    w("")
    stats = swarm.bus.stats()
    w(_table(["Topic", "Messages"], [[k, v] for k, v in sorted(stats["messages"].items())]))
    w("")
    w(f"Agent errors isolated by the bus: {stats['errors']}. Full audit trail: `messages.jsonl`.")
    w("")
    w("## Caveats")
    w("")
    w("- Backtests assume execution at the close after the signal with a flat cost per unit traded; "
      "large books need an impact model and capacity analysis.")
    w("- Delisting returns are not modelled: stocks that stop trading (delisted, suspended or merged) keep their "
      "history up to their last session, and missing returns after the last price contribute zero.")
    w("- Point-in-time correctness of extra data columns is the data provider's responsibility.")
    w("- Statistical acceptance controls false discoveries; it cannot guarantee future performance.")
    w("")

    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "run_id": swarm.run_id,
        "segments": seg,
        "history": hist,
        "policy_changes": swarm.meta.changes_log,
        "holdout": {k: v for k, v in (holdout or {}).items() if k != "portfolio"},
        "portfolio": {k: v for k, v in ((holdout or {}).get("portfolio") or {}).items() if k != "equity"},
        "bus": stats,
    }
    atomic_write_json(out / "summary.json", _clean_floats(json.loads(json.dumps(summary, default=str))))
    if holdout and holdout.get("portfolio"):
        eq = holdout["portfolio"]["equity"]
        with open(out / "portfolio_returns.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["date", "net_return", "segment"])
            s = swarm.segments
            for i, (d, r) in enumerate(zip(eq["dates"], eq["net"])):
                segname = ("train" if i < s.train.stop else "validation" if s.validation.start <= i < s.validation.stop
                           else "test" if i >= s.test.start else "embargo")
                wr.writerow([d, "" if r is None else f"{r:.8f}", segname])
    return path

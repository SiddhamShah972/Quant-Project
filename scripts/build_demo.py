"""Build the public demo page in ``docs/demo/`` (served by GitHub Pages).

Why a script: the demo must be reproducible and honest. Every number on the page comes from a real run of
the ``alphaswarm`` commands, made here from scratch, on synthetic data (the repository ships no market data).
The page states plainly that synthetic prices contain planted signals, and shows next to them what the same
machine found on real NSE data (nothing that survived), so nobody mistakes the demo for a track record.

Usage (from the repository root)::

    python scripts/build_demo.py            # about 3 minutes on a laptop
    python scripts/build_demo.py --skip-run # rebuild the page from the last run only

It writes ``docs/demo/index.html`` (the overview), ``docs/demo/live.html`` (a snapshot of the live
dashboard) and the two Markdown reports. Run state goes to ``runs/demo_*`` (not committed).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo"
RESEARCH = ROOT / "runs" / "demo_research"
LIVE = ROOT / "runs" / "demo_live"
CONFIG = ROOT / "configs" / "demo.toml"
SEED = "7"

# Real-data results, copied from the owner's runs on NSE data (see docs/NEXT_UPGRADES.md). They are not
# recomputed here because the repository ships no market data; update them when a new real run is made.
REAL_NSE = [
    ("6 years, 500 stocks, every upgrade so far", "0 factors accepted by the critic"),
    ("15 years, walk-forward, 13 yearly test windows", "13 of 13 windows: no signal, so the book holds the market"),
]

REJECTION_NAMES = {
    "low_dsr": "could be luck (deflated Sharpe too low)",
    "weak_oos": "weak on validation data",
    "redundant": "copy of a factor already held",
    "cost_drag": "eaten by trading costs",
    "weak_long_only": "edge only in shorts (untradable long-only)",
    "decay": "edge fading",
}


def _alphaswarm(*args: str) -> None:
    cmd = [sys.executable, "-m", "alphaswarm", *args]
    print("$ alphaswarm", " ".join(args), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def rel(p: Path) -> str:
    """Path relative to the repository root, so published reports do not show this machine's folders."""
    return p.relative_to(ROOT).as_posix()


def run_pipeline() -> None:
    for d in (RESEARCH, LIVE):
        shutil.rmtree(d, ignore_errors=True)
    cfg = ["--config", rel(CONFIG)]
    _alphaswarm("run", *cfg, "--rounds", "12", "--seed", SEED, "--state", rel(RESEARCH), "--quiet")
    _alphaswarm("signals", *cfg, "--state", rel(RESEARCH), "--capital", "1000000",
                "--out", rel(RESEARCH / "targets.csv"))
    _alphaswarm("realtime", *cfg, "--state", rel(LIVE), "--replay", "--replay-start", "1500", "--speed", "0",
                "--max-bars", "250", "--sync-research", "--every", "50", "--simulate-fills", "5", "--quiet")


# ---------------------------------------------------------------------------------------------- formatting

def esc(x: object) -> str:
    return html.escape(str(x), quote=True)


def pct(x: float | None, digits: int = 1, sign: bool = False) -> str:
    if x is None or not math.isfinite(x):
        return "–"
    return f"{x * 100:+.{digits}f}%" if sign else f"{x * 100:.{digits}f}%"


def num(x: float | None, digits: int = 2) -> str:
    if x is None or not math.isfinite(x):
        return "–"
    return f"{x:.{digits}f}"


def tone(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return ""
    return "pos" if x > 0 else "neg" if x < 0 else ""


def line_chart(series: list[tuple[str, pd.Series]], bands: list[tuple[str, str, str]] | None = None,
               width: int = 760, height: int = 260) -> str:
    """Inline SVG line chart of growth-of-1 curves. ``bands`` shade date ranges (label, start, end)."""
    pad_l, pad_r, pad_t, pad_b = 44, 12, 14, 26
    idx = series[0][1].index
    lo = min(float(s.min()) for _, s in series)
    hi = max(float(s.max()) for _, s in series)
    span = (hi - lo) or 1.0
    lo, hi = lo - 0.05 * span, hi + 0.05 * span
    n = len(idx)

    def xy(i: int, v: float) -> tuple[float, float]:
        x = pad_l + (width - pad_l - pad_r) * i / max(n - 1, 1)
        y = pad_t + (height - pad_t - pad_b) * (1 - (v - lo) / (hi - lo))
        return x, y

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    if bands:
        for k, (label, start, end) in enumerate(bands):
            i0 = int(idx.searchsorted(pd.Timestamp(start)))
            i1 = int(idx.searchsorted(pd.Timestamp(end), side="right")) - 1
            if i1 <= i0:
                continue
            x0, _ = xy(i0, lo)
            x1, _ = xy(i1, lo)
            parts.append(f'<rect x="{x0:.1f}" y="{pad_t}" width="{x1 - x0:.1f}" height="{height - pad_t - pad_b}"'
                         f' class="band b{k}"/>')
            parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{pad_t + 12}" class="bandlabel">{esc(label)}</text>')
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        _, y = xy(0, v)
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" class="ylab">{v:.2f}</text>')
    for k, (name, s) in enumerate(series):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(i, float(v)) for i, v in enumerate(s.values)))
        parts.append(f'<polyline points="{pts}" class="line l{k}"><title>{esc(name)}</title></polyline>')
    parts.append(f'<text x="{pad_l}" y="{height - 6}" class="xlab">{idx[0]:%b %Y}</text>')
    parts.append(f'<text x="{width - pad_r}" y="{height - 6}" class="xlab end">{idx[-1]:%b %Y}</text>')
    parts.append("</svg>")
    return "".join(parts)


def bar_rows(items: list[tuple[str, float]], fmt=lambda v: f"{v:.0f}") -> str:
    top = max((v for _, v in items), default=1) or 1
    rows = []
    for label, v in items:
        rows.append(f'<div class="barrow"><span class="barlabel">{esc(label)}</span>'
                    f'<span class="bartrack"><span class="barfill" style="width:{100 * v / top:.1f}%"></span></span>'
                    f'<span class="barval">{esc(fmt(v))}</span></div>')
    return "".join(rows)


# ---------------------------------------------------------------------------------------------- page

def build_page() -> str:
    summary = json.loads((RESEARCH / "summary.json").read_text(encoding="utf-8"))
    library = json.loads((RESEARCH / "library.json").read_text(encoding="utf-8"))
    port = summary["portfolio"]
    seg = summary["segments"]
    hist = summary["history"]

    tested = sum(h["evaluated"] for h in hist)
    submitted = sum(h["submitted"] for h in hist)
    accepted = sum(h["accepted"] for h in hist)
    rejections: Counter[str] = Counter()
    for h in hist:
        rejections.update(h.get("rejections", {}))
    active = [f for f in library if f.get("status") == "active"]

    rets = pd.read_csv(RESEARCH / "portfolio_returns.csv", parse_dates=["date"]).set_index("date")
    equity = (1 + rets["net_return"].fillna(0)).cumprod()
    bands = [("train", seg["train"][0], seg["train"][1]), ("validation", seg["validation"][0], seg["validation"][1]),
             ("holdout", seg["test"][0], seg["test"][1])]
    research_chart = line_chart([("AlphaSwarm long-only book, net of costs", equity)], bands)

    track = pd.read_csv(LIVE / "track_record.csv", parse_dates=["realized_date"]).set_index("realized_date")
    live_eq = (1 + track["net"].fillna(0)).cumprod()
    live_chart = line_chart([("live paper equity, net of costs", live_eq)], height=220)
    live_state = json.loads((LIVE / "realtime_state.json").read_text(encoding="utf-8"))
    lat = live_state.get("latency_ms", {})
    fills = pd.read_csv(LIVE / "fills.csv") if (LIVE / "fills.csv").exists() else pd.DataFrame()
    ann = 252
    live_sharpe = float(track["net"].mean() / track["net"].std() * math.sqrt(ann)) if len(track) > 2 else float("nan")
    live_ret = float(live_eq.iloc[-1] - 1)
    live_dd = float((live_eq / live_eq.cummax() - 1).min())
    rebal_days = int((track["turnover"] > 1e-9).sum())

    targets = pd.read_csv(RESEARCH / "targets.csv").sort_values("weight", ascending=False)
    targets = targets[targets["weight"] > 0]

    def seg_row(name: str, key: str) -> str:
        p, b, a = port[key], port["benchmark"][key], port["active"][key]
        return (f"<tr><td>{name}</td><td>{num(p['sharpe'])}</td><td class='{tone(p['ann_return'])}'>"
                f"{pct(p['ann_return'])}</td><td class='{tone(b['ann_return'])}'>{pct(b['ann_return'])}</td>"
                f"<td class='{tone(a['ann_return'])}'><b>{pct(a['ann_return'], sign=True)}</b></td>"
                f"<td>{pct(p['max_drawdown'])}</td></tr>")

    factor_rows = "".join(
        f"<tr><td><code>{esc(f['expr'])}</code></td><td>{num(f['validation']['sharpe'])}</td>"
        f"<td>{num(f['dsr'], 3)}</td><td>{num(f.get('long_only', {}).get('val_active_sharpe'))}</td></tr>"
        for f in sorted(active, key=lambda f: -f["validation"]["sharpe"])[:8])
    rej_items = [(REJECTION_NAMES.get(k, k), float(v)) for k, v in rejections.most_common()]
    target_rows = "".join(
        f"<tr><td>{esc(r.ticker)}</td><td>{pct(r.weight, 2)}</td><td>{r.target_value:,.0f}</td>"
        f"<td>{r.target_shares:,.0f}</td></tr>" for r in targets.head(10).itertuples())
    real_rows = "".join(f"<li><b>{esc(a)}:</b> {esc(b)}</li>" for a, b in REAL_NSE)
    lat_p50 = float(lat.get("p50", float("nan")))
    lat_p99 = float(lat.get("p99", float("nan")))
    slip = float(fills["slippage_bps"].mean()) if "slippage_bps" in fills else float("nan")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AlphaSwarm demo</title>
<style>{CSS}</style></head>
<body>
<header class="hero"><div class="wrap">
  <p class="kicker">Live demo · built {datetime.now(UTC):%d %b %Y}</p>
  <h1>AlphaSwarm</h1>
  <p class="lead">A team of software agents that invents stock-selection rules, throws away the ones that are
  probably luck, builds a long-only portfolio from the survivors and trades it on paper, with every safety
  check on.</p>
  <div class="notice"><b>Read this first.</b> This demo runs on <b>synthetic prices with hidden signals planted
  in them</b>, so there is something to find. It shows how the machine works, not a track record. On real
  NSE data the same critic has so far rejected everything (see <a href="#real">below</a>).</div>
  <nav><a href="#pipeline">How it works</a><a href="#research">Research</a><a href="#critic">Critic</a>
  <a href="#portfolio">Portfolio</a><a href="#live">Live engine</a><a href="#real">Real data</a>
  <a href="#run">Run it</a></nav>
</div></header>

<main class="wrap">
<section id="pipeline"><h2>How it works</h2>
<ol class="steps">
  <li><span>1</span><b>Invent</b><p>A genetic search (optionally Claude) writes candidate formulas from prices,
  volumes, delivery and F&amp;O data.</p></li>
  <li><span>2</span><b>Judge</b><p>A strict critic tests each one on data it never saw, corrects for the number
  of tries, checks costs, copies and long-only tradability.</p></li>
  <li><span>3</span><b>Combine</b><p>Survivors are blended into one long-only book, rebalanced weekly, with a
  risk overlay.</p></li>
  <li><span>4</span><b>Trade</b><p>A real-time engine decides in milliseconds, signs orders, keeps an audit log,
  and swaps in a better portfolio only if it wins on fresh data.</p></li>
</ol></section>

<section id="research"><h2>Research run</h2>
<div class="kpis">
  <div><b>{tested:,}</b><span>formulas tested</span></div>
  <div><b>{submitted}</b><span>sent to the critic</span></div>
  <div><b>{accepted}</b><span>accepted</span></div>
  <div><b>{len(active)}</b><span>in the library now</span></div>
</div>
<div class="card"><h3>Long-only book, growth of ₹1, net of costs</h3>{research_chart}
<p class="note">Weights were fitted on the train and validation periods only. The holdout was looked at once,
at the end.</p></div>
<div class="card"><h3>Against the market (equal-weight basket of the same stocks)</h3>
<table><thead><tr><th>Period</th><th>Net Sharpe</th><th>Return / yr</th><th>Market / yr</th>
<th>Beat market by</th><th>Worst drop</th></tr></thead><tbody>
{seg_row("Train (" + seg["train"][0][:4] + "–" + seg["train"][1][:4] + ")", "train")}
{seg_row("Validation", "validation")}
{seg_row("Holdout (never seen)", "test")}
</tbody></table>
<p class="note">Notice the drop from train to holdout. That decay is normal, and it is why the critic exists:
in-sample numbers always flatter.</p></div>
</section>

<section id="critic"><h2>The critic: why ideas get rejected</h2>
<div class="grid2">
<div class="card"><h3>Rejection reasons this run</h3>{bar_rows(rej_items) or "<p>None.</p>"}</div>
<div class="card"><h3>Strongest accepted factors</h3>
<table class="small"><thead><tr><th>Formula</th><th>Val. Sharpe</th><th>Not-luck score</th>
<th>Long-only</th></tr></thead><tbody>{factor_rows}</tbody></table>
<p class="note">"Not-luck score" is the deflated Sharpe ratio: the probability the result is real after
counting every formula tried.</p></div>
</div></section>

<section id="portfolio"><h2>Today's portfolio (₹10 lakh, long-only)</h2>
<div class="card"><table><thead><tr><th>Stock</th><th>Weight</th><th>Value (₹)</th><th>Shares</th></tr></thead>
<tbody>{target_rows}</tbody></table>
<p class="note">Top 10 of {len(targets)} holdings. Orders are only sent on the weekly rebalance day; on other
days the engine says "hold your shares".</p></div></section>

<section id="live"><h2>Live engine (paper trading, 250 days replayed as a live feed)</h2>
<div class="kpis">
  <div><b class="{tone(live_sharpe)}">{num(live_sharpe)}</b><span>net Sharpe</span></div>
  <div><b class="{tone(live_ret)}">{pct(live_ret)}</b><span>total return</span></div>
  <div><b>{pct(live_dd)}</b><span>worst drop</span></div>
  <div><b>{num(lat_p50, 1)} ms</b><span>decision time (p99 {num(lat_p99, 1)} ms)</span></div>
  <div><b>{rebal_days}</b><span>days with trades (weekly)</span></div>
  <div><b>{num(slip, 1)} bps</b><span>measured slippage</span></div>
</div>
<div class="card"><h3>Paper equity, net of costs</h3>{live_chart}
<p class="note">Research kept running in the background and swapped in a new portfolio only when it beat the
current one on data it had not trained on. <a href="live.html">Open the full live dashboard →</a></p></div>
</section>

<section id="real"><h2>And on real NSE data?</h2>
<div class="card honest"><ul>{real_rows}</ul>
<p>That is the honest result so far, and it is the point of the project: a system that says "no edge found"
instead of overfitting is the one you can trust with real money. Work continues on better data (F&amp;O,
delivery, 15-year history) and slower, cheaper trading.</p></div></section>

<section id="run"><h2>Run it yourself</h2>
<div class="card"><pre><code>git clone https://github.com/SiddhamShah972/Quant-Project
cd Quant-Project
python -m venv .venv &amp;&amp; .venv\\Scripts\\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -e ".[fast]"
python scripts/build_demo.py                         # rebuilds this page from scratch
alphaswarm dashboard --state runs/demo_live          # live dashboard in your browser</code></pre>
<p>Reports from this build: <a href="research_report.md">research report</a> ·
<a href="realtime_report.md">live engine report</a> · <a href="../how_it_works.html">animated explainer</a></p>
</div></section>

<footer>Not investment advice. Synthetic data; past (or simulated) performance says nothing about the
future.</footer>
</main></body></html>
"""


CSS = """
:root{--bg:#f6f7fb;--card:#fff;--ink:#14171f;--mute:#5b6475;--line:#e3e6ee;--accent:#2f5bea;--pos:#12805c;
--neg:#c2410c;--b0:rgba(47,91,234,.06);--b1:rgba(234,168,47,.10);--b2:rgba(18,128,92,.10)}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--card:#171b24;--ink:#e8ebf2;--mute:#9aa3b5;--line:#272d3a;
--accent:#7c9bff;--pos:#4ade80;--neg:#fb923c;--b0:rgba(124,155,255,.08);--b1:rgba(234,168,47,.10);
--b2:rgba(74,222,128,.08)}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:0 20px}
.hero{background:linear-gradient(135deg,#1d3fd1,#5b2be0);color:#fff;padding:48px 0 28px}
.hero h1{font-size:44px;margin:4px 0 8px;letter-spacing:-.02em}.kicker{opacity:.8;margin:0;font-size:14px}
.lead{font-size:19px;max-width:760px;opacity:.95}
.notice{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.3);border-radius:12px;padding:14px 16px;
max-width:780px;font-size:15px}.notice a{color:#fff}
nav{display:flex;flex-wrap:wrap;gap:6px;margin-top:22px}nav a{color:#fff;text-decoration:none;font-size:14px;
padding:6px 12px;border-radius:999px;background:rgba(255,255,255,.14)}nav a:hover{background:rgba(255,255,255,.28)}
section{padding:30px 0 6px}h2{font-size:26px;margin:0 0 14px;letter-spacing:-.01em}h3{font-size:16px;margin:0 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:16px;
overflow-x:auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.kpis div{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.kpis b{display:block;font-size:26px;letter-spacing:-.01em}.kpis span{color:var(--mute);font-size:13px}
.steps{list-style:none;padding:0;margin:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.steps li{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
.steps span{display:inline-grid;place-items:center;width:28px;height:28px;border-radius:50%;background:var(--accent);
color:#fff;font-weight:700;font-size:14px;margin-right:8px}.steps p{color:var(--mute);margin:8px 0 0;font-size:14px}
.grid2{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:16px}@media (max-width:860px){.grid2{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse;font-size:14px}th{text-align:left;color:var(--mute);font-weight:600}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}table.small td:first-child{white-space:normal;min-width:220px}td code{white-space:normal;word-break:break-word;
font-size:12.5px}table.small td{font-size:13px}
.pos{color:var(--pos)}.neg{color:var(--neg)}.note{color:var(--mute);font-size:13.5px;margin:10px 0 0}
.chart{width:100%;height:auto;display:block}.grid{stroke:var(--line)}.line{fill:none;stroke-width:1.8}
.l0{stroke:var(--accent)}.l1{stroke:var(--mute);stroke-dasharray:4 3}.ylab{fill:var(--mute);font-size:11px;
text-anchor:end}.xlab{fill:var(--mute);font-size:11px}.xlab.end{text-anchor:end}.band.b0{fill:var(--b0)}
.band.b1{fill:var(--b1)}.band.b2{fill:var(--b2)}.bandlabel{fill:var(--mute);font-size:11px;text-anchor:middle}
.barrow{display:grid;grid-template-columns:minmax(150px,1.4fr) 2fr 36px;gap:10px;align-items:center;margin:8px 0;
font-size:14px}.bartrack{background:var(--line);border-radius:6px;height:10px}.barfill{display:block;height:10px;
border-radius:6px;background:var(--accent)}.barval{text-align:right;color:var(--mute)}
.honest{border-left:4px solid var(--neg)}pre{margin:0;font-size:13.5px;overflow-x:auto}a{color:var(--accent)}
footer{color:var(--mute);font-size:13px;padding:28px 0 40px;border-top:1px solid var(--line);margin-top:24px}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-run", action="store_true", help="rebuild the page from the last run only")
    args = ap.parse_args()
    if not args.skip_run:
        run_pipeline()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(build_page(), encoding="utf-8")
    _alphaswarm("dashboard", "--state", rel(LIVE), "--snapshot", rel(OUT / "live.html"))
    shutil.copyfile(RESEARCH / "report.md", OUT / "research_report.md")
    shutil.copyfile(LIVE / "realtime_report.md", OUT / "realtime_report.md")
    print(f"demo written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Live dashboard for a running engine: ``alphaswarm dashboard --state DIR``.

Serves one page that refreshes every two seconds from ``/api/state``, built from
the files the engines already write (state JSON, track record, outbox, library).
``--snapshot out.html`` writes a self-contained copy to share.

Security: the dashboard shows positions and P&L, so it is locked down.

* Read-only, GET only, three fixed paths; everything else is 404.
* Access token (the CLI generates one per start): the first visit carries
  ``?token=...``, which is swapped for an HttpOnly, SameSite=Strict cookie and
  removed from the address bar; scripts may send ``Authorization: Bearer``.
* The Host header must name this server, which stops DNS-rebinding attacks in
  which a web page re-points its own domain at 127.0.0.1 to read the API.
* Content-Security-Policy pinned to the hash of the page's own script, no
  third-party requests at all, framing forbidden, no caching, no server banner.
* Optional TLS (``--tls-cert``/``--tls-key``) for access over a network.
* Snapshots embed their data so that no string in it can end the script block.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import ipaddress
import json
import math
import re
import ssl
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .pretrade import kill_status

__all__ = ["collect", "serve", "snapshot", "make_server", "serve_in_background", "is_loopback"]


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _bars_per_year(sd: Path) -> float:
    """The book's own annualisation (252 for daily bars, 98,280 for minute bars), from its saved config."""
    cfg = _read_json(sd / "config.json") or {}
    v = _num((cfg.get("backtest") or {}).get("bars_per_year"))
    return v if v and v > 0 else 252.0


def _track(sd: Path, max_points: int = 600) -> dict:
    path = sd / "track_record.csv"
    if not path.exists():
        return {"points": [], "stats": {}}
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    eq, peak, maxdd, nets, pts = 1.0, 1.0, 0.0, [], []
    step = max(1, len(rows) // max_points)
    for i, r in enumerate(rows):
        n = _num(r.get("net")) or 0.0
        nets.append(n)
        eq *= 1 + n
        peak = max(peak, eq)
        maxdd = min(maxdd, eq / peak - 1)
        if i % step == 0 or i == len(rows) - 1:
            pts.append([r.get("signal_date", ""), round(eq, 6)])
    stats = {"bars": len(rows)}
    if len(nets) > 20:
        m = sum(nets) / len(nets)
        vol = math.sqrt(sum((x - m) ** 2 for x in nets) / (len(nets) - 1))
        ann = _bars_per_year(sd)
        stats.update({"sharpe": m / vol * math.sqrt(ann) if vol > 0 else None, "total_return": eq - 1,
                      "max_drawdown": maxdd, "current_drawdown": eq / peak - 1,
                      "hit_rate": sum(x > 0 for x in nets) / len(nets)})
    return {"points": pts, "stats": stats}


def _execution(sd: Path) -> dict | None:
    st = _read_json(sd / "execution_state.json")
    if not st or not st.get("fills"):
        return None
    n, tot = _num(st.get("slip_notional")) or 0.0, _num(st.get("notional")) or 0.0
    slip = (_num(st.get("slippage_x_notional")) or 0.0) / n if n > 0 else None
    comm = (_num(st.get("commission")) or 0.0) / tot * 1e4 if tot > 0 else None
    recon = st.get("recon") or {}
    return {"fills": st.get("fills"), "slippage_bps": slip, "commission_bps": comm,
            "learned_cost_bps": _num(st.get("learned_cost_bps")), "recon": recon.get("status"),
            "recon_gap": _num(recon.get("gross_diff"))}


def _positions(sd: Path, top: int = 8) -> dict:
    path = sd / "outbox" / "latest_targets.csv"
    out = {"longs": [], "shorts": [], "manifest": _read_json(sd / "outbox" / "latest_orders.json")}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [(r.get("ticker", ""), _num(r.get("weight")) or 0.0) for r in csv.DictReader(fh)]
    rows.sort(key=lambda t: t[1])
    out["shorts"] = [{"ticker": t, "weight": w} for t, w in rows[:top] if w < 0]
    out["longs"] = [{"ticker": t, "weight": w} for t, w in reversed(rows[-top:]) if w > 0]
    return out


def collect(state_dir) -> dict:
    """Everything the dashboard shows, from the files in a state directory."""
    sd = Path(state_dir)
    rt = _read_json(sd / "realtime_state.json")
    ap = _read_json(sd / "autopilot_state.json")
    st = rt or ap or {}
    mode = "realtime" if rt else ("autopilot" if ap else "research")
    champs = st.get("champions") or []
    champ = champs[-1] if champs and champs[-1].get("spec") else None
    lib = _read_json(sd / "library.json") or []
    if not champ:
        pf = _read_json(sd / "portfolio.json")
        if pf:
            champ = {"version": None, "deployed_at": pf.get("fitted_through"), "spec": pf, "reason": "research run"}
    research = st.get("research") or {}
    return {
        "state_dir": str(sd),
        "mode": mode,
        "last_bar": st.get("last_ts") or st.get("last_data_date"),
        "bars": st.get("bars") if rt else st.get("cycle"),
        "risk_scale": (st.get("risk") or {}).get("scale"),
        "latency_ms": st.get("latency_ms") or {},
        "research": {"runs": research.get("runs"), "every": research.get("every"),
                     "running": bool(research.get("submitted")) and rt is not None and
                     (research.get("last_bar") or -1) < (research.get("submitted") or {}).get("bar", -1)},
        "portfolio": None if not champ else {
            "version": champ.get("version"), "since": champ.get("deployed_at"), "reason": champ.get("reason"),
            "factors": [{"expr": f, "weight": w} for f, w in zip(champ["spec"].get("factors", []),
                                                                champ["spec"].get("weights", []))],
            "risk": champ["spec"].get("risk")},
        "library": {"active": [r.get("expr") for r in lib if r.get("status") == "active"],
                    "retired": sum(r.get("status") == "retired" for r in lib)},
        "track": _track(sd),
        "positions": _positions(sd),
        "events": list(reversed((st.get("events") or [])[-25:])),
        "kill": kill_status(sd),
        "execution": _execution(sd),
        "limits_binding": (st.get("pretrade") or {}).get("binding") or [],
    }


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AlphaSwarm Live</title>
<style>
/* VOICE operations monitor: calm, dense, every number live
   IDEA the engineering datasheet of the explainer, now a control-room readout
   PICTURE the live equity curve, large, with positions and events beside it
   COLOUR cobalt status strip, white or night ground, one blue series, red only for drawdown
   TYPE Space Grotesk for figures, Inter for text, when installed locally (no font downloads: the page makes no third-party requests)
   LAYOUT strip; KPI row; chart + positions; portfolio, events, library */
:root{color-scheme:light dark;--bg:light-dark(#fff,#0a0d18);--ink:light-dark(#0b1020,#e8ecff);--muted:light-dark(#4a5170,#a3abc8);--line:light-dark(#d5dcf5,#2c386a);--zone:light-dark(#eef2ff,#111a36);--s1:light-dark(#257de0,#338ced);--neg:light-dark(#d33b3c,#eb6263);--cob:#1240e0}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 Inter,system-ui,sans-serif;overflow-x:clip}
.strip{background:var(--cob);color:#fff;padding:16px max(4vw,16px);display:flex;flex-wrap:wrap;gap:8px 24px;align-items:baseline}
.strip h1{font:700 26px "Space Grotesk",sans-serif;margin:0;letter-spacing:-.02em}
.strip span{color:#dfe6ff;font-size:14px}
.live{display:inline-block;width:9px;height:9px;border-radius:50%;background:#7dffb3;margin-right:6px}
.live.off{background:#ffb37d}
main{padding:16px max(4vw,16px) 40px;max-width:1300px;margin:0 auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(8.5em,1fr));gap:10px;margin-bottom:16px}
.kpis div{border-top:3px solid var(--cob);padding-top:6px}
.kpis b{display:block;font:700 26px "Space Grotesk",sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap}
.kpis span{font-size:13px;color:var(--muted)}
.grid{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(0,1fr);gap:16px}
.card{border:1px solid var(--line);border-radius:12px;padding:14px;background:var(--bg)}
.card h2{font:600 17px "Space Grotesk",sans-serif;margin:0 0 8px}
.chart{position:relative;height:320px}.chart svg{position:absolute;inset:0;width:100%;height:100%}
svg text{font:12px Inter,sans-serif;fill:var(--muted)}
.tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;padding:5px 8px;border-radius:7px;white-space:nowrap;opacity:0}
.pos{display:grid;grid-template-columns:6.5em minmax(0,1fr) 4.5em;gap:6px;align-items:center;font-size:13px;margin:3px 0}
.pos i{display:block;height:12px;border-radius:0 4px 4px 0;background:var(--s1)}
.pos i.s{background:var(--neg)}
.pos em{font-style:normal;text-align:right;font-variant-numeric:tabular-nums}
.three{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-top:16px}
ul{list-style:none;margin:0;padding:0;font-size:13px}
li{padding:5px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
code{font-size:12.5px;overflow-wrap:anywhere}
.muted{color:var(--muted);font-size:13px}
.halt{background:var(--neg);color:#fff;padding:10px max(4vw,16px);font-weight:600}
.halt code{color:#fff}
@media(max-width:900px){.grid,.three{grid-template-columns:minmax(0,1fr)}}
</style></head><body>
<header class="strip"><h1>AlphaSwarm live</h1><span id="hdr"><i class="live off"></i>connecting</span></header>
<div class="halt" id="halt" role="alert" hidden></div>
<main>
 <section class="kpis" id="kpis" aria-label="Key figures"></section>
 <div class="grid">
  <section class="card"><h2>Paper equity, net of costs</h2><div class="chart" id="eq"></div><p class="muted" id="eqnote"></p></section>
  <section class="card"><h2>Largest positions</h2><div id="pos"></div><p class="muted" id="orders"></p></section>
 </div>
 <div class="three">
  <section class="card"><h2>Portfolio in force</h2><div id="pf"></div></section>
  <section class="card"><h2>Events</h2><ul id="ev"></ul></section>
  <section class="card"><h2>Factor library</h2><ul id="lib"></ul></section>
 </div>
</main>
<script>
{
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = (x, d = 1) => x == null ? "–" : (x * 100).toFixed(d) + "%";
const num = (x, d = 2) => x == null ? "–" : Number(x).toFixed(d);
let data = window.__DATA__ || null, ok = !!data;
function kpis(d) {
 const s = d.track.stats || {}, l = d.latency_ms || {};
 const items = [[num(s.sharpe), "live net Sharpe"], [pct(s.total_return), "total return"], [pct(s.current_drawdown), "current drawdown"],
  [pct(s.max_drawdown), "max drawdown"], [s.bars ?? 0, "bars booked"], [l.p50 == null ? "–" : num(l.p50) + " ms", "decision p50"],
  [l.p99 == null ? "–" : num(l.p99) + " ms", "decision p99"], [d.risk_scale == null ? "–" : num(d.risk_scale, 2) + "×", "risk scale"]];
 $("#kpis").innerHTML = items.map(([v, t]) => `<div><b>${esc(v)}</b><span>${esc(t)}</span></div>`).join("");
}
function chart(d) {
 const el = $("#eq"), pts = d.track.points || [], W = el.clientWidth, H = el.clientHeight;
 if (pts.length < 2) { el.innerHTML = `<p class="muted">No booked bars yet. Positions are valued once the next prices arrive.</p>`; return; }
 const vals = pts.map(p => p[1]), lo = Math.min(...vals, 1), hi = Math.max(...vals, 1), m = {l: 48, r: 16, t: 12, b: 26};
 const x = i => m.l + i / (pts.length - 1) * (W - m.l - m.r), y = v => H - m.b - (v - lo) / ((hi - lo) || 1) * (H - m.t - m.b);
 let s = `<svg role="img" aria-label="Equity from 1.00 to ${vals[vals.length - 1].toFixed(3)}">`;
 for (let k = 0; k <= 4; k++) { const v = lo + (hi - lo) * k / 4; s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`; }
 s += `<text x="${m.l}" y="${H - 6}">${esc(pts[0][0])}</text><text x="${W - m.r}" y="${H - 6}" text-anchor="end">${esc(pts[pts.length - 1][0])}</text>`;
 const line = pts.map((p, i) => (i ? "L" : "M") + x(i).toFixed(1) + "," + y(p[1]).toFixed(1)).join("");
 s += `<path d="${line}L${x(pts.length - 1)},${H - m.b}L${m.l},${H - m.b}Z" fill="var(--s1)" opacity=".1"/><path d="${line}" fill="none" stroke="var(--s1)" stroke-width="2" stroke-linejoin="round"/>`;
 const e = pts[pts.length - 1]; s += `<circle cx="${x(pts.length - 1)}" cy="${y(e[1])}" r="4.5" fill="var(--s1)" stroke="var(--bg)" stroke-width="2"/><line id="cx" y1="${m.t}" y2="${H - m.b}" stroke="var(--muted)" opacity="0"/></svg><div class="tip" id="tip"></div>`;
 el.innerHTML = s;
 const sv = el.querySelector("svg"), cx = el.querySelector("#cx"), tip = el.querySelector("#tip");
 sv.onpointermove = ev => { const r = sv.getBoundingClientRect(), i = Math.max(0, Math.min(pts.length - 1, Math.round((ev.clientX - r.left - m.l) / (W - m.l - m.r) * (pts.length - 1))));
  cx.setAttribute("x1", x(i)); cx.setAttribute("x2", x(i)); cx.setAttribute("opacity", 1); tip.innerHTML = `<b>${pts[i][1].toFixed(3)}</b> · ${esc(pts[i][0])}`; tip.style.opacity = 1;
  tip.style.left = Math.min(W - tip.offsetWidth, Math.max(0, x(i) - tip.offsetWidth / 2)) + "px"; tip.style.top = Math.max(0, y(pts[i][1]) - 40) + "px"; };
 sv.onpointerleave = () => { cx.setAttribute("opacity", 0); tip.style.opacity = 0; };
 $("#eqnote").textContent = `Hit rate ${pct(d.track.stats.hit_rate, 0)}. Each position is valued only on prices that arrived after it was taken.`;
}
function positions(d) {
 const p = d.positions, all = [...p.longs, ...p.shorts], mx = Math.max(1e-9, ...all.map(r => Math.abs(r.weight)));
 const row = (r, cls) => `<div class="pos"><span>${esc(r.ticker)}</span><i class="${cls}" style="width:${(Math.abs(r.weight) / mx * 100).toFixed(1)}%"></i><em>${(r.weight * 100).toFixed(2)}%</em></div>`;
 $("#pos").innerHTML = all.length ? p.longs.map(r => row(r, "")).join("") + p.shorts.map(r => row(r, "s")).join("") : `<p class="muted">No orders yet.</p>`;
 const mf = p.manifest; $("#orders").textContent = mf ? `Orders as of ${mf.as_of}: ${mf.n_long} long / ${mf.n_short} short, gross ${num(mf.gross)}, execute ${mf.execute}.` : "";
 if (d.limits_binding && d.limits_binding.length) $("#orders").textContent += ` Limits binding: ${d.limits_binding.join(", ")}.`;
 const x = d.execution;
 if (x) $("#orders").textContent += ` Execution: ${x.fills} fills, slippage ${x.slippage_bps == null ? "–" : num(x.slippage_bps, 1) + " bps"}, reconciliation ${x.recon}${x.recon_gap == null ? "" : " (gap " + pct(x.recon_gap) + ")"}.`;
}
function portfolio(d) {
 const pf = d.portfolio;
 if (!pf) { $("#pf").innerHTML = `<p class="muted">Flat: no portfolio deployed yet.</p>`; return; }
 const r = pf.risk ? `<p class="muted">Risk: target vol ${pct(pf.risk.target_vol, 0)}${pf.risk.beta_neutral ? ", beta-neutral" : ""}${pf.risk.max_weight ? ", cap " + pct(pf.risk.max_weight) : ""}</p>` : "";
 $("#pf").innerHTML = `<p class="muted">Version ${esc(pf.version ?? "–")} since ${esc(pf.since)}: ${esc(pf.reason)}</p>` + r +
  `<ul>${pf.factors.map(f => `<li>${(f.weight * 100).toFixed(1)}% <code>${esc(f.expr)}</code></li>`).join("")}</ul>`;
}
function render() {
 if (!data) return;
 const d = data, live = !window.__DATA__;
 $("#hdr").innerHTML = `<i class="live${ok ? "" : " off"}"></i>${esc(d.mode)} · last bar ${esc(d.last_bar ?? "–")} · ${esc(d.bars ?? 0)} ${d.mode === "realtime" ? "bars" : "cycles"} · research ${d.research.running ? "running" : "idle"} (${esc(d.research.runs ?? 0)} runs)${live ? "" : " · snapshot"}`;
 const h = $("#halt"); h.hidden = !d.kill;
 if (d.kill) h.innerHTML = `Kill switch on (${esc(d.kill.action)}) since ${esc(d.kill.at ?? "–")}${d.kill.reason ? ": " + esc(d.kill.reason) : ""}. Trading is stopped; research continues. Resume with <code>alphaswarm resume --state ${esc(d.state_dir)}</code>.`;
 kpis(d); chart(d); positions(d); portfolio(d);
 $("#ev").innerHTML = d.events.length ? d.events.map(e => `<li><b>${esc(e.kind)}</b> ${esc(e.ts || e.date || "")} ${esc(e.reason || e.expr || (e.triggers || []).join(", ") || "")}</li>`).join("") : `<li class="muted">No events yet.</li>`;
 $("#lib").innerHTML = d.library.active.map(e => `<li><code>${esc(e)}</code></li>`).join("") + `<li class="muted">${d.library.active.length} active, ${d.library.retired} retired</li>`;
}
async function poll() { try { const r = await fetch("api/state", {cache: "no-store"}); data = await r.json(); ok = true; } catch { ok = false; } render(); }
const ro = new ResizeObserver(() => data && chart(data)); ro.observe($("#eq"));
if (window.__DATA__) render(); else { poll(); setInterval(poll, 2000); }
}
</script></body></html>
"""


def _script_json(obj) -> str:
    """JSON that is safe inside an HTML <script> block: no string in it can close the block or start a comment."""
    text = json.dumps(obj)
    for ch, esc in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("\u2028", "\\u2028"),
                    ("\u2029", "\\u2029")):
        text = text.replace(ch, esc)
    return text


def _script_hashes(html: str) -> str:
    bodies = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
    return " ".join("'sha256-" + base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() + "'" for b in bodies)


def _csp(html: str, connect: str, meta: bool = False) -> str:
    csp = (f"default-src 'none'; script-src {_script_hashes(html)}; style-src 'unsafe-inline'; img-src data:; "
           f"connect-src {connect}; base-uri 'none'; form-action 'none'")
    return csp if meta else csp + "; frame-ancestors 'none'"  # frame-ancestors only works as a header


PAGE_CSP = _csp(PAGE, "'self'")


def snapshot(state_dir, out_path) -> Path:
    html = PAGE.replace("<script>\n{", f"<script>window.__DATA__ = {_script_json(collect(state_dir))};</script>\n<script>\n{{", 1)
    csp = _csp(html, "'none'", meta=True)  # a file: no network access at all
    meta = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    html = html.replace('<meta charset="utf-8">', '<meta charset="utf-8">' + meta, 1)
    out = Path(out_path)
    out.write_text(html, encoding="utf-8")
    return out


_COOKIE = "alphaswarm_dashboard"
_LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1"}


def is_loopback(host: str) -> bool:
    host = host.strip("[]")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_name(header: str) -> str:
    """Host header without its port, lower case (``[::1]:8765`` -> ``::1``)."""
    h = header.strip().lower()
    if h.startswith("["):
        return h[1:h.index("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def make_server(state_dir, host: str = "127.0.0.1", port: int = 8765, token: str | None = None,
                allowed_hosts=(), tls_cert: str | None = None, tls_key: str | None = None,
                cache_seconds: float = 1.0) -> ThreadingHTTPServer:
    """The dashboard server. ``token``: required credential (None = no authentication, loopback only)."""
    sd = Path(state_dir)
    if token is None and not is_loopback(host):
        raise ValueError("a dashboard reachable from the network needs an access token")
    tls = bool(tls_cert)
    session = hmac.new(token.encode(), b"alphaswarm-dashboard-session", hashlib.sha256).hexdigest() if token else None
    wildcard = host in ("0.0.0.0", "::", "")
    allowed = {h.lower() for h in allowed_hosts} | _LOOPBACK_NAMES | ({host.strip("[]").lower()} if not wildcard else set())
    check_host = bool(allowed_hosts) or not wildcard  # bound to every interface and no names given: rely on the token
    cache = {"at": 0.0, "body": b""}
    lock = threading.Lock()

    def state_body() -> bytes:
        with lock:  # bounded work per second, however many clients poll
            if time.monotonic() - cache["at"] > cache_seconds:
                cache["body"] = json.dumps(collect(sd)).encode()
                cache["at"] = time.monotonic()
            return cache["body"]

    class Handler(BaseHTTPRequestHandler):
        server_version = "alphaswarm"
        sys_version = ""
        timeout = 15  # drop connections that stall (slowloris)

        def setup(self):
            super().setup()
            if isinstance(self.connection, ssl.SSLSocket):
                self.connection.do_handshake()  # in this connection's thread, not the accept loop

        def _headers(self, code: int, ctype: str, length: int, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy", PAGE_CSP)
            if tls:
                self.send_header("Strict-Transport-Security", "max-age=31536000")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def _send(self, code: int, body: bytes, ctype: str = "text/plain; charset=utf-8", extra=None) -> None:
            self._headers(code, ctype, len(body), extra)
            if self.command != "HEAD":
                self.wfile.write(body)

        def _authed(self) -> bool:
            if token is None:
                return True
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip().encode(), token.encode()):
                return True
            try:
                c = SimpleCookie(self.headers.get("Cookie", ""))
            except Exception:
                return False
            m = c.get(_COOKIE)
            return m is not None and hmac.compare_digest(m.value.encode(), session.encode())

        def do_GET(self):  # noqa: N802 - http.server API
            if check_host and _host_name(self.headers.get("Host", "")) not in allowed:
                return self._send(403, b"forbidden: unexpected Host header")
            url = urlsplit(self.path)
            route = url.path
            if token is not None and "token" in (q := parse_qs(url.query)):
                if route in ("/", "/index.html") and hmac.compare_digest(q["token"][0].encode(), token.encode()):
                    cookie = f"{_COOKIE}={session}; HttpOnly; SameSite=Strict; Path=/" + ("; Secure" if tls else "")
                    return self._send(303, b"", extra={"Location": "/", "Set-Cookie": cookie})  # token leaves the URL
                return self._send(401, b"unauthorized")
            if not self._authed():
                return self._send(401, b"unauthorized: open the link with ?token=... that the dashboard printed")
            if route in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif route == "/api/state":
                self._send(200, state_body(), "application/json")
            else:
                self._send(404, b"not found")

        do_HEAD = do_GET

        def log_message(self, *args):  # keep the console quiet
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):  # failed handshakes and resets: not worth a traceback
            pass

    httpd = Server((host, port), Handler)
    if tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(tls_cert, tls_key)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True, do_handshake_on_connect=False)
    return httpd


def serve(state_dir, host: str = "127.0.0.1", port: int = 8765, **kw) -> None:
    httpd = make_server(state_dir, host, port, **kw)
    scheme = "https" if kw.get("tls_cert") else "http"
    shown = f"[{host}]" if ":" in host else host
    link = f"{scheme}://{shown}:{httpd.server_address[1]}/" + (f"?token={kw['token']}" if kw.get("token") else "")
    print(f"dashboard for {state_dir} at {link}  (Ctrl-C to stop)", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


def serve_in_background(state_dir, host: str = "127.0.0.1", port: int = 0, **kw) -> ThreadingHTTPServer:
    httpd = make_server(state_dir, host, port, **kw)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd

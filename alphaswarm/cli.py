"""Command-line interface: ``alphaswarm <command> ...`` (or ``python -m alphaswarm``)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

from .config import RunConfig

log = logging.getLogger("alphaswarm")


def _load_cfg(args) -> RunConfig:
    cfg = RunConfig.load(args.config) if getattr(args, "config", None) else RunConfig()
    if getattr(args, "state", None):
        cfg.state_dir = args.state
    if getattr(args, "data", None):
        p = Path(args.data)
        cfg.data.source = "parquet" if ".parquet" in p.suffixes else "csv"
        cfg.data.path = str(p)
    if getattr(args, "sectors", None):
        cfg.data.sector_map = args.sectors
    if getattr(args, "rounds", None) is not None:
        cfg.search.rounds = args.rounds
    if getattr(args, "seed", None) is not None:
        cfg.search.seed = args.seed
    if getattr(args, "llm", False):
        cfg.llm.enabled = True
    if getattr(args, "cost_bps", None) is not None:
        cfg.backtest.cost_bps = args.cost_bps
    if getattr(args, "rebalance", None) is not None:
        cfg.backtest.rebalance = args.rebalance
    if getattr(args, "long_only", False):
        cfg.portfolio.long_only = True
    ap = cfg.autopilot
    if getattr(args, "replay", False):
        ap.replay = True
    if getattr(args, "replay_start", None) is not None:
        ap.replay_start_days = args.replay_start
    if getattr(args, "replay_step", None) is not None:
        ap.replay_step_days = args.replay_step
    if getattr(args, "interval", None) is not None:
        ap.interval_minutes = args.interval
    if getattr(args, "lookback", None) is not None:
        ap.lookback_days = args.lookback
        cfg.walkforward.lookback_days = args.lookback
    if getattr(args, "window_days", None) is not None:
        cfg.walkforward.window_days = args.window_days
    if getattr(args, "min_train_days", None) is not None:
        cfg.walkforward.min_train_days = args.min_train_days
    if getattr(args, "step_days", None) is not None:
        cfg.walkforward.step_days = args.step_days
    if getattr(args, "capital", None) is not None and hasattr(ap, "capital"):
        ap.capital = args.capital
    if getattr(args, "simulate_fills", None) is not None:
        cfg.execution.simulate_fills_bps = args.simulate_fills
    if getattr(args, "learn_costs", False):
        cfg.execution.learn_costs = True
    return cfg.validate()


def _panel_for(args, cfg: RunConfig):
    from .orchestrator import load_panel

    return load_panel(cfg.data)


def _progress(s: dict) -> None:
    bf = s["best_fitness"]
    pv = s["portfolio_val_sharpe"]
    print(
        f"round {s['round']:>3} | {s['seconds']:5.1f}s | evaluated {s['evaluated']:>3} | "
        f"best {('%.2f' % bf) if bf is not None else '  – '} | submitted {s['submitted']} "
        f"accepted {s['accepted']} | library {s['library_size']:>2} | "
        f"portfolio val SR {('%.2f' % pv) if pv is not None and math.isfinite(pv) else '–'}",
        flush=True,
    )


def cmd_run(args) -> int:
    from .orchestrator import Swarm
    from .report import write_report

    cfg = _load_cfg(args)
    Path(cfg.state_dir).mkdir(parents=True, exist_ok=True)
    cfg.save(Path(cfg.state_dir) / "config.json")
    t0 = time.time()
    swarm = Swarm(cfg)
    print(f"data: {swarm.full_panel.N} assets x {swarm.full_panel.T} days | state: {cfg.state_dir}")
    if swarm.retired_on_start:
        print(f"retired on re-validation: {swarm.retired_on_start}")
    swarm.run(progress=None if args.quiet else _progress)
    holdout = None
    if not args.no_holdout:
        holdout = swarm.evaluate_holdout()
    path = write_report(swarm, holdout)
    print(f"\nlibrary: {len(swarm.kb.active_factors())} active factors")
    for r in swarm.kb.active_factors():
        print(f"  {r.expr}   (val SR {r.validation.get('sharpe', float('nan')):.2f}, DSR {r.dsr:.3f}, {r.origin})")
    if holdout and holdout.get("portfolio"):
        p = holdout["portfolio"]
        print("portfolio net Sharpe  train {:.2f} | validation {:.2f} | test (holdout) {:.2f}".format(
            p["train"]["sharpe"], p["validation"]["sharpe"], p["test"]["sharpe"]))
    print(f"report: {path}   ({time.time() - t0:.0f}s)")
    return 0


def cmd_walkforward(args) -> int:
    from .walkforward import run_walkforward

    cfg = _load_cfg(args)
    t0 = time.time()

    def show(info: dict) -> None:
        pm, am = info["portfolio"], info["active"]
        sr = f"{pm['sharpe']:+.2f}" if math.isfinite(pm["sharpe"]) else "  –  "
        ret = f"{100 * pm['total_return']:+6.1f}%" if math.isfinite(pm["total_return"]) else "   –   "
        act = f"{100 * am['total_return']:+6.1f}%" if math.isfinite(am["total_return"]) else "   –   "
        print(
            f"fold {info['fold']:>2} | {info['test_start']} → {info['test_end']} | {info['label']:<20} | "
            f"net SR {sr} | ret {ret} | active {act} | {info['outcome']} ({info['seconds']:.1f}s)",
            flush=True,
        )

    res = run_walkforward(cfg, rounds=args.rounds, progress=None if args.quiet else show)
    cnt = res["counts"]
    print(
        f"\nwalk-forward: {cnt['total']} windows | positive active {cnt['positive_active']} | "
        f"no edge {cnt['no_edge']} | report: {res['report']} ({time.time() - t0:.0f}s)"
    )
    return 0


def cmd_library(args) -> int:
    from .memory import KnowledgeBase

    kb = KnowledgeBase(args.state)
    recs = list(kb.library.values()) if args.all else kb.active_factors()
    if args.json:
        print(json.dumps([r.to_dict() for r in recs], indent=2))
        return 0
    if not recs:
        print("library is empty")
    for r in recs:
        tag = "" if r.status == "active" else f" [retired: {r.retired_reason}]"
        print(f"{r.expr}\n    origin={r.origin} op={r.operator} round={r.round} "
              f"trainSR={r.train.get('sharpe')} valSR={r.validation.get('sharpe')} DSR={r.dsr}{tag}")
    print(f"\nledger: {kb.n_trials} hypotheses, {kb.n_validation_trials} validation trials, "
          f"holdout viewed {kb.meta.get('holdout_views', 0)}x")
    return 0


def cmd_signals(args) -> int:
    from .live import generate_targets

    cfg = _load_cfg(args)
    panel = _panel_for(args, cfg)
    df = generate_targets(args.state, panel, capital=args.capital, as_of=args.as_of)
    a = df.attrs
    rebal_flag = "yes" if a["rebalance_day"] else "no"
    print(
        f"targets as of {a['as_of']} (execute at {a['execute']}): {a['n_long']} long / {a['n_short']} short, "
        f"gross {a['gross']:.2f}, net {a['net']:+.3f}, turnover {a['turnover']:.2f}, "
        f"rebalance_day: {rebal_flag}, next_rebalance: {a['next_rebalance']}"
    )
    if not a["rebalance_day"]:
        print(f"not a rebalance day: hold your shares, no orders (next rebalance: {a['next_rebalance']})")
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"written to {args.out}")
    else:
        print(df.head(args.top).to_string(index=False))
    return 0


def cmd_health(args) -> int:
    from .live import factor_health

    cfg = _load_cfg(args)
    panel = _panel_for(args, cfg)
    df = factor_health(args.state, panel, window=args.window)
    print(df.to_string(index=False) if len(df) else "library is empty")
    broken = "status" in df and bool((df["status"] == "broken").any())
    return 2 if broken else 0


def cmd_evaluate(args) -> int:
    import numpy as np

    from .analytics.backtest import benchmark_run, long_only_factor_run, make_segments
    from .expr.nodes import parse
    from .orchestrator import _eval_stack, load_panel
    from .analytics.portfolio import factor_signal

    cfg = _load_cfg(args)
    panel = load_panel(cfg.data)
    _, _, ev, bt = _eval_stack(panel, cfg, cfg.cache_mb * 2**20)
    seg = make_segments(panel.T, cfg.split, cfg.backtest.delay, cfg.backtest.rebalance)
    bench = benchmark_run(bt) if cfg.portfolio.long_only else None
    for expr in args.expr:
        parse(expr, panel.fields, field_units=panel.field_units)
        sig = factor_signal(ev, expr)
        run = bt.run(sig)
        print(expr)
        for name in ("train", "validation", "test") if args.all_segments else ("train",):
            st = run.stats(getattr(seg, name))
            print(f"  {name:10s} net SR {st['sharpe']:6.2f} | gross {st['sharpe_gross']:6.2f} | IC {st['ic']:.4f} "
                  f"| turnover {st['turnover']:.2f} | maxDD {st['max_drawdown']:.1%}")
        if cfg.portfolio.long_only:
            # Orient in the direction the long-short test found profitable on train
            gross_tr = run.pnl_gross[seg.train]
            oriented_sig = -sig if (np.isfinite(gross_tr).any() and float(np.nanmean(gross_tr)) < 0) else sig
            lo_run, active = long_only_factor_run(bt, oriented_sig, cfg.portfolio.top_fraction, bench=bench)
            for name in ("train", "validation", "test") if args.all_segments else ("train",):
                ast = active.stats(getattr(seg, name))
                lst = lo_run.stats(getattr(seg, name))
                print(f"  {name + ' LO':10s} act SR {ast['sharpe']:6.2f} | actRet {ast['ann_return']:+6.1%} "
                      f"| LO SR {lst['sharpe']:6.2f} | turnover {lst['turnover']:.2f}")
    if args.all_segments:
        print("note: looking at validation/test outside the swarm spends their statistical value.")
    return 0


def _cycle_line(i: dict) -> None:
    r, o = i.get("research"), i.get("orders")
    if i["status"] != "ok":
        print(f"cycle {i['cycle']:>4} | {i['status']}", flush=True)
        return
    rtxt = "-" if not r else ("FAILED" if r.get("error") else f"{'+'.join(r['triggers'])}: +{r['accepted']}")
    lsr = i.get("live_sharpe")
    print(
        f"cycle {i['cycle']:>4} | {i.get('data_date')} | +{i.get('new_days', 0):>3}d | research {rtxt:<28} | "
        f"{(i.get('deployment') or '-'):<8} v{i.get('version', 0):<3} | "
        f"orders {('%d/%d' % (o['n_long'], o['n_short'])) if o else '-':>7} | "
        f"live SR {('%.2f' % lsr) if lsr is not None and math.isfinite(lsr) else '-':>5} over {i.get('live_days', 0)}d | "
        f"retired {i.get('retired', 0)} | {i['seconds']:.1f}s",
        flush=True,
    )


def cmd_autopilot(args) -> int:
    from .autopilot import Autopilot

    cfg = _load_cfg(args)
    cycles = 1 if args.once else args.cycles
    pilot = Autopilot(cfg)
    mode = "replay" if cfg.autopilot.replay else "live"
    print(f"autopilot ({mode}) | state {cfg.state_dir} | starting at cycle {pilot.state['cycle']}", flush=True)
    done = pilot.run(cycles=cycles, progress=None if args.quiet else _cycle_line)
    print(f"\n{len(done)} cycle(s) completed. Report: {Path(cfg.state_dir) / 'autopilot_report.md'}")
    return 0


def cmd_status(args) -> int:
    from .agents.operations import live_stats, read_track_record

    from .pretrade import kill_status

    sd = Path(args.state)
    rt_path, ap_path = sd / "realtime_state.json", sd / "autopilot_state.json"
    if not rt_path.exists() and not ap_path.exists():
        print(f"no autopilot or real-time state in {sd}")
        return 1
    realtime = rt_path.exists()
    st = json.loads((rt_path if realtime else ap_path).read_text())
    try:  # annualise like the book itself (minute bars are not 252 a year)
        from .analytics.metrics import set_periods_per_year

        saved = json.loads((sd / "config.json").read_text())
        set_periods_per_year(float(saved["backtest"]["bars_per_year"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    champ = st["champions"][-1] if st["champions"] else None
    live = live_stats(read_track_record(sd))
    kill = kill_status(sd)
    if kill:
        print(f"KILL SWITCH ON   : {kill['action']} since {kill['at']} - {kill['reason'] or 'no reason given'}"
              f"  (alphaswarm resume --state {sd})")
    if realtime:
        lat = st.get("latency_ms") or {}
        print(f"bars processed   : {st['bars']}   last bar: {st.get('last_ts')}   "
              f"decision p50 {lat.get('p50', float('nan')):.1f} ms, p99 {lat.get('p99', float('nan')):.1f} ms")
    else:
        print(f"cycles completed : {st['cycle']}   data through: {st.get('last_data_date')}")
    if champ and champ.get("spec"):
        print(f"portfolio        : v{champ['version']} deployed {champ['deployed_at']} - {champ['reason']}")
        for f, w in zip(champ["spec"]["factors"], champ["spec"]["weights"]):
            print(f"    {w:6.3f}  {f}")
    else:
        print("portfolio        : flat (none deployed)")
    print(f"risk scale       : {st['risk']['scale']}")
    binding = (st.get("pretrade") or {}).get("binding")
    if binding:
        print(f"limits binding   : {', '.join(binding)}")
    r = st["research"]
    if realtime:
        print(f"research         : {r['runs']} runs, every {r['every']} bars, last at bar {r.get('last_bar')}")
    else:
        print(f"research         : {r['runs']} runs, every {r['every']} cycles, last at cycle {r['last_cycle']}")
    if live.get("days"):
        print(f"live paper record: {live['days']} days | Sharpe {live['sharpe']:.2f} | total {live['total_return']:.2%} "
              f"| max DD {live['max_drawdown']:.2%} | current DD {live['current_drawdown']:.2%}")
    orders = sd / "outbox" / "latest_orders.json"
    if orders.exists():
        o = json.loads(orders.read_text())
        print(f"latest orders    : {o['as_of']} (execute {o['execute']}) {o['n_long']} long / {o['n_short']} short, "
              f"gross {o['gross']:.2f}, file outbox/{o.get('file', 'latest_targets.csv')}")
    return 0


def cmd_alert_test(args) -> int:
    from .alerts import Alerter, resolve_webhook

    cfg = _load_cfg(args)
    try:
        url = resolve_webhook(cfg.alerts)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    if not url:
        print(f"no webhook configured: set alerts.webhook_url_env (now {cfg.alerts.webhook_url_env!r}) or "
              "alerts.webhook_url; alerts are still logged to alerts.jsonl in the state directory")
        return 1
    Path(cfg.state_dir).mkdir(parents=True, exist_ok=True)
    al = Alerter(cfg.alerts, cfg.state_dir, "alert-test")
    al.notify("test", {"message": "AlphaSwarm can reach this channel"}, force=True)
    al.close(timeout=cfg.alerts.timeout_seconds * (cfg.alerts.retries + 1) + 15)
    if al.sent:
        print("test alert delivered")
        return 0
    print("test alert NOT delivered (see the log above); check the URL and the network")
    return 1


def cmd_verify(args) -> int:
    from .config import SecurityConfig
    from .security import load_key, verify_manifest, verify_state

    if not args.state and not args.orders:
        print("error: give --state DIR or --orders FILE", file=sys.stderr)
        return 2
    try:
        key = load_key(SecurityConfig(signing_key_env=args.key_env))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.orders:
        problems = verify_manifest(args.orders, key, args.min_seq)
        print("orders OK" if not problems else "\n".join(f"PROBLEM: {p}" for p in problems))
        return 0 if not problems else 3
    rep = verify_state(args.state, key)
    sig = "signed (HMAC-SHA256)" if rep["keyed"] else "hash-chained, unsigned (no signing key was set)"
    print(f"audit log        : {rep['entries']} entries, {sig}")
    if rep.get("unsigned_prefix") and rep["keyed"]:
        print(f"                   the first {rep['unsigned_prefix']} entries predate the signing key")
    print(f"track record     : {rep['track_rows']} rows checked against the log"
          + (f" ({rep['baseline_rows']} older rows against its baseline snapshot)" if rep.get("baseline_rows") else ""))
    for p in rep["problems"]:
        print(f"PROBLEM: {p}")
    print("integrity OK" if rep["ok"] else "INTEGRITY CHECK FAILED")
    return 0 if rep["ok"] else 3


def cmd_security_check(args) -> int:
    from .security import posture

    cfg = _load_cfg(args)
    findings = posture(cfg.state_dir, cfg, args.config)
    for level, msg in findings:
        print(f"{level:4s}  {msg}")
    fails = sum(level == "FAIL" for level, _ in findings)
    warns = sum(level == "WARN" for level, _ in findings)
    print(f"\n{fails} failure(s), {warns} warning(s). See SECURITY.md.")
    return 1 if fails else 0


def cmd_keygen(args) -> int:
    import secrets

    key = secrets.token_hex(32)
    print(key)
    print("\nSigning key (256 bits). Give it to the engine and to your OMS through the environment, never a file "
          "in the state directory:\n  export ALPHASWARM_SIGNING_KEY=<key>\nOn Google Cloud store it in Secret Manager "
          "and deploy with SIGNING_SECRET=<secret name>.", file=sys.stderr)
    return 0


def cmd_halt(args) -> int:
    from .pretrade import halt

    if not Path(args.state).is_dir():
        print(f"no state directory {args.state}")
        return 1
    action = "freeze" if args.freeze else "flatten"
    path = halt(args.state, args.reason or "", action)
    what = "send no new orders and keep current positions" if args.freeze else "send orders to close every position"
    print(f"kill switch set ({path}): on its next bar or cycle the engine will {what}. "
          f"Research continues. Undo with: alphaswarm resume --state {args.state}")
    return 0


def cmd_resume(args) -> int:
    from .pretrade import resume

    if resume(args.state):
        print("kill switch removed: trading resumes on the next bar or cycle")
    else:
        print("no kill switch was set")
    return 0


def cmd_realtime(args) -> int:
    from .orchestrator import load_panel
    from .realtime import RealtimeEngine
    from .streams import DirectoryStream, ReplayStream

    cfg = _load_cfg(args)
    rt = cfg.realtime
    if args.sync_research:
        rt.async_research = False
    if args.speed is not None:
        rt.replay_speed = args.speed
    if args.inbox:
        rt.inbox = args.inbox
    panel = load_panel(cfg.data)
    if args.replay:
        start = args.replay_start or rt.replay_start_bars
        if start >= panel.T:
            raise ValueError(f"--replay-start {start} must be below the {panel.T} bars of history")
        history, source = panel.slice(0, start), ReplayStream(panel, start, speed=rt.replay_speed)
        mode = f"replay from bar {start} at {'max speed' if not rt.replay_speed else f'{rt.replay_speed:g} bars/s'}"
    else:
        if not rt.inbox:
            raise ValueError("live mode needs --inbox DIR (or realtime.inbox): one CSV/Parquet file per bar")
        history, source = panel, DirectoryStream(rt.inbox, poll_seconds=rt.poll_seconds,
                                                 stale_after=rt.stale_after_seconds, max_file_mb=rt.max_bar_file_mb)
        mode = f"watching {rt.inbox}"
    engine = RealtimeEngine(cfg, history=history)
    print(f"real-time engine | {panel.N} assets | {mode} | state {cfg.state_dir}", flush=True)
    seen = {"events": len(engine.state["events"])}

    def progress(info):
        evs = engine.state["events"][seen["events"]:]
        seen["events"] = len(engine.state["events"])
        for e in evs:
            detail = ", ".join(f"{k}={v}" for k, v in e.items() if k in ("triggers", "accepted", "decision", "reason",
                                                                          "expr", "error", "seconds"))
            print(f"  [{e['ts']}] {e['kind']}: {detail}", flush=True)
        if engine.state["bars"] % args.every == 0 and not args.quiet:
            lat = engine.latency_stats()
            print(f"bar {engine.state['bars']:>6} {info['ts']} | decision {info.get('decision_ms', 0):6.2f} ms "
                  f"(p50 {lat['p50']:.2f}, p99 {lat['p99']:.2f}) | portfolio v{engine.version()} | "
                  f"research {'running' if info.get('research_running') else 'idle'}", flush=True)

    infos = engine.run(source, max_bars=args.max_bars, progress=progress, wait_for_research=args.replay)
    lat = engine.latency_stats()
    print(f"\n{len(infos)} bars | decision latency p50 {lat['p50']:.2f} ms, p99 {lat['p99']:.2f} ms | "
          f"report: {Path(cfg.state_dir) / 'realtime_report.md'}")
    return 0


def cmd_dashboard(args) -> int:
    import os
    import secrets

    from .dashboard import is_loopback, serve, snapshot

    if not Path(args.state).exists():
        raise FileNotFoundError(args.state)
    if args.snapshot:
        print(f"snapshot written to {snapshot(args.state, args.snapshot)}")
        return 0
    if bool(args.tls_cert) != bool(args.tls_key):
        print("error: --tls-cert and --tls-key go together", file=sys.stderr)
        return 2
    local = is_loopback(args.host)
    if args.no_token:
        if not local:
            print("error: --no-token is only allowed on a loopback address (127.0.0.1, ::1, localhost)",
                  file=sys.stderr)
            return 2
        token = None
    else:
        token = args.token or os.environ.get("ALPHASWARM_DASHBOARD_TOKEN") or secrets.token_urlsafe(24)
        if len(token) < 16:
            print("error: the access token must be at least 16 characters", file=sys.stderr)
            return 2
    if not local and not args.tls_cert:
        print("warning: serving to the network without TLS: the token and the data travel in clear text; "
              "use --tls-cert/--tls-key or an SSH tunnel", file=sys.stderr)
    serve(args.state, args.host, args.port, token=token, allowed_hosts=args.allow_host or (),
          tls_cert=args.tls_cert, tls_key=args.tls_key)
    return 0


def cmd_bench(args) -> int:
    from .bench import run_bench

    print(f"benchmark: {args.assets} assets x {args.days} bars, {args.hypotheses} random hypotheses")
    run_bench(args.assets, args.days, args.hypotheses)
    return 0


def _nse_universe_top_n(config_path: str | None = None) -> int:
    """Read ``[universe].top_n`` from ``config_path`` (or ``configs/nse.toml`` if present) for pre-filter checks."""
    if config_path:
        return int(RunConfig.load(config_path).universe.top_n)
    for candidate in (Path("configs/nse.toml"), Path(__file__).resolve().parent.parent / "configs" / "nse.toml"):
        if candidate.is_file():
            try:
                return int(RunConfig.load(candidate).universe.top_n)
            except (OSError, ValueError):
                return 0
    return 0


_VALID_EXTRAS = ("delivery", "fo", "participants", "ban")


def _parse_extras(text: str | None) -> set[str]:
    if not text or not text.strip():
        return set()
    parts = [x.strip().lower() for x in text.split(",") if x.strip()]
    if "all" in parts:
        return set(_VALID_EXTRAS)
    unknown = set(parts) - set(_VALID_EXTRAS)
    if unknown:
        raise ValueError(f"unknown --extras {sorted(unknown)}; valid: {', '.join(_VALID_EXTRAS)}, all")
    return set(parts)


def cmd_fetch_nse(args) -> int:
    import datetime as dt

    from .data.nse import import_nse
    from .data.nse_fetch import (
        fetch_bhavcopies,
        fetch_etf_list,
        fetch_fo_ban,
        fetch_fo_bhavcopies,
        fetch_monthly_isins,
        fetch_mto_delivery,
        fetch_participant_oi,
        fetch_sector_list,
    )

    extras = _parse_extras(args.extras)
    end = dt.date.fromisoformat(args.end) if args.end else dt.date.today()
    req_start = dt.date.fromisoformat(args.start) if args.start else end - dt.timedelta(days=round(365.25 * args.years))
    start = req_start - dt.timedelta(days=365)  # 1 extra warm-up year for min_history and trailing windows
    root = Path(args.dir)
    files = root / "bhavcopy"
    print(f"downloading NSE bhavcopies and corporate actions {start} to {end} into {root} "
          f"(requested {req_start} to {end} + 1-year warm-up for min_history/trailing windows; "
          f"official archive; days already downloaded are skipped; the first run takes ~1 minute per month)")
    state = {"n": 0}

    def progress(day, found):
        state["n"] += 1
        if state["n"] % 50 == 0:
            print(f"  ... {day}", flush=True)

    actions = root / "corporate_actions"
    r = fetch_bhavcopies(start, end, files, pause=args.pause, progress=progress, actions_dir=actions)
    print(f"downloaded {r['downloaded']} day(s), already had {r['already_had']}, "
          f"{len(r['holidays'])} weekday holiday(s) or unpublished day(s)")
    if r["days_without_a_usable_file"]:
        print(f"WARNING: {len(r['days_without_a_usable_file'])} trading day(s) had no usable file in the archive "
              f"(retried next run): {', '.join(r['days_without_a_usable_file'][:5])}")
    isin_dir = files / "isin"
    ri = fetch_monthly_isins(start, end, files, isin_dir, pause=args.pause)
    print(f"monthly ISIN snapshots ({isin_dir}): downloaded {ri['downloaded']}, already had {ri['already_had']}"
          + (f", missing {len(ri['missing_months'])}" if ri["missing_months"] else ""))

    mto_dir = fo_dir = part_dir = ban_dir = None
    if "delivery" in extras:
        mto_dir = root / "mto"
        rm = fetch_mto_delivery(start, end, mto_dir, bhavcopy_dir=files, only_missing_delivery=True, pause=args.pause)
        print(f"MTO delivery backfill ({mto_dir}): downloaded {rm['downloaded']}, already had {rm['already_had']}")
    if "fo" in extras:
        fo_dir = root / "fo"
        fo_state = {"n": 0}

        def fo_prog(day, found):
            fo_state["n"] += 1
            if fo_state["n"] % 100 == 0:
                print(f"  ... F&O {day}", flush=True)

        rf = fetch_fo_bhavcopies(start, end, fo_dir, bhavcopy_dir=files, pause=args.pause, progress=fo_prog)
        print(f"F&O bhavcopies ({fo_dir}): downloaded {rf['downloaded']}, already had {rf['already_had']}, "
              f"{len(rf['holidays'])} missing/holiday")
    if "participants" in extras:
        part_dir = root / "participants"
        p_state = {"n": 0}

        def p_prog(day, found):
            p_state["n"] += 1
            if p_state["n"] % 100 == 0:
                print(f"  ... participant OI {day}", flush=True)

        rp = fetch_participant_oi(start, end, part_dir, bhavcopy_dir=files, pause=args.pause, progress=p_prog)
        print(f"participant OI ({part_dir}): downloaded {rp['downloaded']}, already had {rp['already_had']}, "
              f"{len(rp['holidays'])} missing/holiday")
    if "ban" in extras:
        ban_dir = root / "fo_ban"
        b_state = {"n": 0}

        def b_prog(day, found):
            b_state["n"] += 1
            if b_state["n"] % 100 == 0:
                print(f"  ... F&O ban {day}", flush=True)

        rb = fetch_fo_ban(start, end, ban_dir, bhavcopy_dir=files, pause=args.pause, progress=b_prog)
        print(f"F&O ban lists ({ban_dir}): downloaded {rb['downloaded']}, already had {rb['already_had']}, "
              f"{len(rb['holidays'])} missing/holiday")

    sectors = None
    if args.sectors:
        try:
            sectors = fetch_sector_list(root, args.sectors)
            print(f"sector list: {sectors}")
        except Exception as exc:  # sectors improve the research but are not essential
            print(f"sector list not downloaded ({exc}): continuing without sectors")
    etfs = None
    try:
        etfs = fetch_etf_list(root)
        print(f"ETF list: {etfs}")
    except Exception as exc:
        cached_etfs = root / "eq_etfseclist.csv"
        if cached_etfs.exists():
            etfs = cached_etfs
            print(f"ETF list not refreshed ({exc}): using cached {etfs}")
        else:
            print(f"ETF list not downloaded ({exc}): continuing with INF* ISIN filtering only")
    if args.no_import:
        return 0
    s = import_nse([files], args.out, top=args.top, min_days=args.min_days, adv_window=args.adv_window,
                   sectors=sectors, actions=actions, etfs=etfs, isins=isin_dir,
                   delivery_value="delivery" in extras, mto=mto_dir, fo=fo_dir, participants=part_dir,
                   fo_ban=ban_dir, universe_top_n=_nse_universe_top_n(args.config))
    print(f"built {s['out']} ({s['out_mb']:.1f} MB, peak RAM {s['peak_mem_mb']:.0f} MB): "
          f"{s['stocks']} stocks x {s['days']} days ({s['first']} to {s['last']}), "
          f"{s['adjustments']} split/bonus adjustments, {s['etfs_dropped']} ETFs dropped "
          f"({len(s['etfs_dropped_by_list'])} from list, {len(s['etfs_dropped_by_isin'])} extra by INF ISIN)"
          + (f", {s['with_sector']} stocks with a sector" if sectors else "")
          + (f", extras: {', '.join(s['extras'])}" if s["extras"] else ""))
    print(f"next: alphaswarm run --data {s['out']} --config configs/nse.toml --state runs/nse")
    return 0


def cmd_import_nse(args) -> int:
    from .data.nse import import_nse

    series = tuple(x.strip().upper() for x in args.series.split(",") if x.strip())
    r = import_nse(args.paths, args.out, series=series, top=args.top, min_days=args.min_days,
                   adv_window=args.adv_window, sectors=args.sectors, actions=args.actions, etfs=args.etfs,
                   isins=args.isins, delivery_value=args.delivery_value, mto=args.mto, fo=args.fo,
                   participants=args.participants, fo_ban=args.fo_ban,
                   universe_top_n=_nse_universe_top_n(args.config))
    print(f"read {r['files']} file(s): {r['stocks']} stocks x {r['days']} days ({r['first']} to {r['last']}), "
          f"{r['rows']:,} rows")
    print(f"split/bonus adjustments applied: {r['adjustments']}")
    if r["etfs_dropped"] or args.etfs or args.isins:
        print(f"ETFs dropped: {r['etfs_dropped']} "
              f"({len(r['etfs_dropped_by_list'])} from list, {len(r['etfs_dropped_by_isin'])} extra by INF ISIN)")
    if r["extras"]:
        print(f"extra fields merged: {', '.join(r['extras'])}")
    if args.sectors:
        print(f"sectors: {r['with_sector']} of {r['stocks']} stocks matched (the rest are grouped as 'Other')")
    for msg in r["skipped"][:5]:
        print(f"  skipped {msg}")
    if len(r["skipped"]) > 5:
        print(f"  ... and {len(r['skipped']) - 5} more skipped")
    print(f"wrote {r['out']} ({r['out_mb']:.1f} MB, peak RAM {r['peak_mem_mb']:.0f} MB)\n"
          f"next: alphaswarm run --data {r['out']} --config configs/nse.toml --state runs/nse")
    return 0


def cmd_init_config(args) -> int:
    print(_to_toml(RunConfig().to_dict()))
    return 0


def _to_toml(d: dict, prefix: str = "") -> str:
    scalars, tables = [], []
    for k, v in d.items():
        if isinstance(v, dict):
            tables.append((k, v))
        else:
            scalars.append(f"{k} = {_toml_value(v)}")
    out = []
    if scalars:
        if prefix:
            out.append(f"[{prefix}]")
        out.extend(scalars)
        out.append("")
    for k, v in tables:
        out.append(_to_toml(v, f"{prefix}.{k}" if prefix else k))
    return "\n".join(out)


def _toml_value(v) -> str:
    if v is None:
        return '""  # unset'
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="alphaswarm", description="Self-improving multi-agent alpha research")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(p):
        p.add_argument("--config", help="TOML/JSON config file")
        p.add_argument("--long-only", action="store_true",
                       help="no shorts: hold the most attractive stocks, fully invested (portfolio.long_only)")
        p.add_argument("--data", help="CSV/Parquet long table (date,ticker,close,...); default: synthetic")
        p.add_argument("--sectors", help="CSV mapping ticker -> sector")

    p = sub.add_parser("run", help="run research rounds, evaluate the holdout, write a report")
    data_args(p)
    p.add_argument("--state", help="state directory (library, ledger, learned policy)")
    p.add_argument("--rounds", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--cost-bps", type=float)
    p.add_argument("--rebalance", choices=["daily", "weekly", "monthly"],
                   help="rebalance schedule: daily, weekly (first session of each week) or monthly")
    p.add_argument("--llm", action="store_true", help="enable the Claude research agent")
    p.add_argument("--no-holdout", action="store_true", help="skip the one-time test-set evaluation")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("walkforward", help="K-window sequential out-of-sample walk-forward evaluation")
    data_args(p)
    p.add_argument("--state", help="output directory for per-fold states and walkforward_report.md")
    p.add_argument("--rounds", type=int, help="research rounds per fold")
    p.add_argument("--seed", type=int)
    p.add_argument("--cost-bps", type=float)
    p.add_argument("--rebalance", choices=["daily", "weekly", "monthly"],
                   help="rebalance schedule: daily, weekly or monthly")
    p.add_argument("--window-days", type=int, help="trading sessions per out-of-sample window (default 252)")
    p.add_argument("--min-train-days", type=int, help="minimum sessions before the first window (default 750)")
    p.add_argument("--step-days", type=int, help="sessions between windows (0 = non-overlapping)")
    p.add_argument("--lookback", type=int, help="rolling research window in sessions (0 = expanding)")
    p.add_argument("--llm", action="store_true", help="enable the Claude research agent")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(fn=cmd_walkforward)

    p = sub.add_parser("library", help="show the factor library")
    p.add_argument("--state", required=True)
    p.add_argument("--all", action="store_true", help="include retired factors")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_library)

    p = sub.add_parser("signals", help="target positions for the latest date")
    data_args(p)
    p.add_argument("--state", required=True)
    p.add_argument("--capital", type=float, default=1_000_000.0)
    p.add_argument("--as-of", help="date (YYYY-MM-DD); default: last date in data")
    p.add_argument("--out", help="write CSV here")
    p.add_argument("--top", type=int, default=20)
    p.set_defaults(fn=cmd_signals)

    p = sub.add_parser("health", help="recent performance of library factors (exit 2 if any is broken)")
    data_args(p)
    p.add_argument("--state", required=True)
    p.add_argument("--window", type=int, default=126)
    p.set_defaults(fn=cmd_health)

    p = sub.add_parser("evaluate", help="backtest expressions directly")
    data_args(p)
    p.add_argument("--rebalance", choices=["daily", "weekly", "monthly"],
                   help="rebalance schedule: daily, weekly or monthly")
    p.add_argument("expr", nargs="+")
    p.add_argument("--all-segments", action="store_true")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("autopilot", help="closed loop: ingest -> monitor -> research -> deploy -> trade -> learn")
    data_args(p)
    p.add_argument("--state", help="state directory")
    p.add_argument("--cycles", type=int, help="cycles to run (default: config; replay runs to the end)")
    p.add_argument("--once", action="store_true", help="run a single cycle (for cron)")
    p.add_argument("--interval", type=float, help="minutes between cycles in live mode (service mode)")
    p.add_argument("--replay", action="store_true", help="walk-forward simulation over historical data")
    p.add_argument("--replay-start", type=int, help="days revealed before the first cycle")
    p.add_argument("--replay-step", type=int, help="days revealed per cycle")
    p.add_argument("--lookback", type=int, help="rolling research window in days (0 = all)")
    p.add_argument("--capital", type=float, help="capital for order sizing")
    p.add_argument("--seed", type=int)
    p.add_argument("--llm", action="store_true", help="enable the Claude research agent")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--simulate-fills", type=float, metavar="BPS",
                   help="a simulated broker fills every order at this slippage (demo of the execution feedback loop)")
    p.add_argument("--learn-costs", action="store_true", help="use measured trading costs in research")
    p.set_defaults(fn=cmd_autopilot)

    p = sub.add_parser("realtime", help="event-driven: trade every bar in ms, research in the background")
    data_args(p)
    p.add_argument("--state", help="state directory")
    p.add_argument("--inbox", help="live mode: directory receiving one bar file per update")
    p.add_argument("--replay", action="store_true", help="replay history as a live stream")
    p.add_argument("--replay-start", type=int, help="bars of history before the stream starts")
    p.add_argument("--speed", type=float, help="replay pace in bars per second (0 = max)")
    p.add_argument("--max-bars", type=int, help="stop after this many bars")
    p.add_argument("--sync-research", action="store_true", help="run research inline (deterministic)")
    p.add_argument("--every", type=int, default=25, help="print a status line every N bars")
    p.add_argument("--llm", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--simulate-fills", type=float, metavar="BPS",
                   help="a simulated broker fills every order at this slippage (demo of the execution feedback loop)")
    p.add_argument("--learn-costs", action="store_true", help="use measured trading costs in research")
    p.set_defaults(fn=cmd_realtime)

    p = sub.add_parser("alert-test", help="send a test alert to the configured webhook")
    p.add_argument("--config")
    p.add_argument("--state")
    p.set_defaults(fn=cmd_alert_test)

    p = sub.add_parser("verify", help="check the audit log, track record and orders have not been altered")
    p.add_argument("--state", help="state directory to verify")
    p.add_argument("--orders", help="verify only this order manifest (latest_orders.json), as an OMS would")
    p.add_argument("--min-seq", type=int, help="with --orders: last sequence number already executed")
    p.add_argument("--key-env", default="ALPHASWARM_SIGNING_KEY", help="environment variable holding the key")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("security-check", help="report on the security of a deployment (permissions, keys, audit)")
    p.add_argument("--state", required=True)
    p.add_argument("--config")
    p.set_defaults(fn=cmd_security_check)

    p = sub.add_parser("keygen", help="print a new random signing key")
    p.set_defaults(fn=cmd_keygen)

    p = sub.add_parser("halt", help="kill switch: stop trading a book on its next bar or cycle")
    p.add_argument("--state", required=True)
    p.add_argument("--reason", help="recorded in the events and shown on the dashboard")
    p.add_argument("--freeze", action="store_true", help="keep current positions instead of flattening them")
    p.set_defaults(fn=cmd_halt)

    p = sub.add_parser("resume", help="remove the kill switch")
    p.add_argument("--state", required=True)
    p.set_defaults(fn=cmd_resume)

    p = sub.add_parser("dashboard", help="live browser dashboard for a state directory")
    p.add_argument("--state", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--snapshot", help="write a self-contained HTML file instead of serving")
    p.add_argument("--token", help="access token (default: $ALPHASWARM_DASHBOARD_TOKEN, else a random one per start)")
    p.add_argument("--no-token", action="store_true", help="no access token (loopback addresses only)")
    p.add_argument("--allow-host", action="append", metavar="NAME",
                   help="host name the dashboard may be reached by (repeatable; loopback names are always allowed)")
    p.add_argument("--tls-cert", help="TLS certificate (PEM) to serve over https")
    p.add_argument("--tls-key", help="TLS private key (PEM)")
    p.set_defaults(fn=cmd_dashboard)

    p = sub.add_parser("bench", help="measure speed on this machine and recommend a compute backend")
    p.add_argument("--assets", type=int, default=300)
    p.add_argument("--days", type=int, default=2000)
    p.add_argument("--hypotheses", type=int, default=30)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("status", help="summary of an autopilot or real-time state directory")
    p.add_argument("--state", required=True)
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("fetch-nse", help="download NSE India daily data from the exchange's archive and build --data")
    p.add_argument("--years", type=float, default=5.0,
                   help="years of history to download (default 5; downloads 1 extra warm-up year before start so "
                        "min_history and trailing windows are full from the requested start)")
    p.add_argument("--start",
                   help="first requested date YYYY-MM-DD (overrides --years; downloads 1 extra warm-up year before it)")
    p.add_argument("--end", help="last date YYYY-MM-DD (default today)")
    p.add_argument("--dir", default="data/nse", help="where the downloaded files are kept (default data/nse)")
    p.add_argument("--out", default="data/nse.csv", help="the table built for --data (default data/nse.csv)")
    p.add_argument("--top", type=int, default=500,
                   help="keep every stock ever among the N most traded, measured point-in-time on trailing "
                        "volume * close (default 500, 0 = all)")
    p.add_argument("--min-days", type=int, default=20,
                   help="drop junk tickers with fewer trading days in total (default 20; use [universe].min_history "
                        "for tradability)")
    p.add_argument("--adv-window", type=int, default=63,
                   help="trailing sessions for the point-in-time --top pre-filter (default 63)")
    p.add_argument("--config", help="TOML/JSON config whose [universe].top_n is checked against --top "
                                    "(default: configs/nse.toml if present)")
    p.add_argument("--sectors", default="nifty500", help="index whose list gives industries (default nifty500; "
                                                         "'' to skip)")
    p.add_argument("--extras", default="",
                   help="comma-separated extra NSE datasets to fetch and merge: delivery,fo,participants,ban or all "
                        "(default: none, leaves output unchanged)")
    p.add_argument("--pause", type=float, default=0.6, help="seconds between requests to the archive")
    p.add_argument("--no-import", action="store_true", help="only download the files")
    p.set_defaults(fn=cmd_fetch_nse)

    p = sub.add_parser("import-nse", help="convert NSE India bhavcopy files (CSV/ZIP) into a --data table")
    p.add_argument("paths", nargs="+", help="bhavcopy files or folders")
    p.add_argument("--out", default="data/nse.csv", help="output CSV (default: data/nse.csv)")
    p.add_argument("--series", default="EQ,BE", help="series to keep, comma-separated (default: EQ,BE: stocks move between them, e.g. into trade-for-trade BE for months)")
    p.add_argument("--top", type=int, default=0,
                   help="keep every stock ever among the N most traded, measured point-in-time on trailing "
                        "volume * close (0 = all)")
    p.add_argument("--min-days", type=int, default=20,
                   help="drop junk tickers with fewer trading days in total (default 20; use [universe].min_history "
                        "for tradability)")
    p.add_argument("--adv-window", type=int, default=63,
                   help="trailing sessions for the point-in-time --top pre-filter (default 63)")
    p.add_argument("--config", help="TOML/JSON config whose [universe].top_n is checked against --top "
                                    "(default: configs/nse.toml if present)")
    p.add_argument("--sectors", help="NSE index list with industries (e.g. ind_nifty500list.csv): "
                                     "stocks are then compared within their sector")
    p.add_argument("--actions", help="folder of NSE corporate-action files (Bcddmmyy.csv) for split/bonus "
                                     "adjustment (fetch-nse downloads them)")
    p.add_argument("--etfs", help="NSE ETF list CSV with a Symbol column (e.g. eq_etfseclist.csv) to exclude ETFs "
                                  "(fetch-nse downloads it)")
    p.add_argument("--isins", help="folder of classic/UDiFF bhavcopies for symbol->ISIN lookup "
                                   "(default: <folder>/isin if present; fetch-nse populates it monthly)")
    p.add_argument("--delivery-value", action="store_true",
                   help="add derived delivery_value = turnover * delivery_pct / 100")
    p.add_argument("--mto", help="folder of MTO_DDMMYYYY.DAT files to backfill missing delivery_pct")
    p.add_argument("--fo", help="folder of NSE F&O bhavcopies (classic/UDiFF) for fo_oi, fo_oi_chg, fo_pcr")
    p.add_argument("--participants", help="folder of fao_participant_oi_*.csv files for mkt_* regime fields")
    p.add_argument("--fo-ban", help="folder of fo_secban_*.csv files for in_fo_ban (0/1)")
    p.set_defaults(fn=cmd_import_nse)

    p = sub.add_parser("init-config", help="print a default TOML config")
    p.set_defaults(fn=cmd_init_config)
    return ap


def _graceful_sigterm() -> None:
    """Containers and cloud VMs stop processes with SIGTERM; treat it like Ctrl-C so the
    engines checkpoint, write their reports and release their locks before exiting."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return

    def handler(signum, frame):
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, handler)
    except (ValueError, OSError):  # pragma: no cover - restricted environments
        pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _graceful_sigterm()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        if args.cmd in ("dashboard", "status", "verify", "security-check", "report", "explain"):
            print("stopped", file=sys.stderr)  # read-only commands: nothing to save
        else:
            print("interrupted: state was saved after the last completed cycle", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

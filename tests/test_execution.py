"""Execution feedback: fills in, reconciliation, transaction-cost analysis, a cost model that learns."""

import json

import numpy as np
import pytest

from alphaswarm.config import ExecutionConfig, RunConfig
from alphaswarm.execution import ExecutionTracker, read_fills


def _outbox(sd, as_of="2025-01-02", seq=1, targets=(("AAA", 100, 10.0), ("BBB", -50, 20.0))):
    out = sd / "outbox"
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest_orders.json").write_text(json.dumps({"as_of": as_of, "seq": seq}))
    lines = ["ticker,weight,target_value,target_shares,last_close"]
    lines += [f"{t},0,0,{s},{px}" for t, s, px in targets]
    (out / "latest_targets.csv").write_text("\n".join(lines) + "\n")


def test_fill_files_in_both_formats_and_bad_rows(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("ticker,shares,price,commission\nAAA,100,10.1,1\nBBB,-50,19.9,0\n=EVIL,5,1,0\nCCC,0,5,0\nDDD,5,-1,0\n")
    fills, dropped = read_fills(f)
    assert [x["ticker"] for x in fills] == ["AAA", "BBB"] and dropped == 3
    g = tmp_path / "b.csv"
    g.write_text("Ticker,Side,Quantity,Price\nAAA,BUY,10,10\nBBB,sell,5,20\nCCC,hold,5,20\n")
    fills, dropped = read_fills(g)
    assert [x["shares"] for x in fills] == [10.0, -5.0] and dropped == 1


def test_slippage_commission_and_reconciliation(tmp_path):
    events = []
    ex = ExecutionTracker(tmp_path, ExecutionConfig(recon_patience=2), capital=10_000, configured_cost_bps=5,
                          on_event=lambda k, **kw: events.append(k))
    assert ex.reconcile(tmp_path / "outbox")["status"] == "no_fills"
    _outbox(tmp_path)
    # buy 100 AAA at 10.10 vs decision 10.00 (+100 bps), sell 50 BBB at 19.80 vs 20.00 (+100 bps): both costs
    (ex.dir / "f1.csv").write_text("ticker,shares,price,commission,as_of\nAAA,100,10.1,0.505,2025-01-02\n"
                                   "BBB,-50,19.8,0.495,2025-01-02\n")
    ref = {"AAA": 10.0, "BBB": 20.0}
    new = ex.ingest(lambda as_of, t: ref[t])
    assert len(new) == 2 and all(r["slippage_bps"] == pytest.approx(100.0) for r in new)
    c = ex.costs()
    assert c["slippage_bps"] == pytest.approx(100.0) and c["commission_bps"] == pytest.approx(5.0)
    assert c["effective_bps"] == pytest.approx(105.0)
    assert ex.reconcile(tmp_path / "outbox")["status"] == "ok"
    assert (ex.dir / "processed" / "f1.csv").exists() and (tmp_path / "fills.csv").exists()

    # new orders: AAA to 300 shares; the OMS fills only 100 of the 200
    _outbox(tmp_path, as_of="2025-01-03", seq=2, targets=(("AAA", 300, 10.0), ("BBB", -50, 20.0)))
    assert ex.reconcile(tmp_path / "outbox")["status"] == "waiting", "no fills for the new orders yet"
    (ex.dir / "f2.csv").write_text("ticker,shares,price,as_of\nAAA,100,10,2025-01-03\n")
    ex.ingest(lambda as_of, t: ref[t])
    r = ex.reconcile(tmp_path / "outbox")
    assert r["gross_diff"] == pytest.approx(0.1) and r["names_off"] == 1 and r["status"] != "break"
    r = ex.reconcile(tmp_path / "outbox")
    assert r["status"] == "break" and events.count("reconciliation_break") == 1
    (ex.dir / "f3.csv").write_text("ticker,shares,price,as_of\nAAA,100,10,2025-01-03\n")
    ex.ingest(lambda as_of, t: ref[t])
    assert ex.reconcile(tmp_path / "outbox")["status"] == "ok" and "reconciliation_ok" in events

    (ex.dir / "garbage.csv").write_text("not,a\nfill,file\n")
    ex.ingest()
    assert (ex.dir / "rejected" / "garbage.csv").exists() and "fills_rejected" in events


def test_cost_model_blends_measured_and_assumed_costs(tmp_path):
    cfg = ExecutionConfig(learn_costs=True, min_fills=10, prior_fills=10, max_cost_multiple=3)
    ex = ExecutionTracker(tmp_path, cfg, capital=1e6, configured_cost_bps=5)
    assert ex.cost_bps() == 5, "nothing measured yet: the configured cost"
    rows = "\n".join(f"T{i:02d},100,10.2" for i in range(10))  # +200 bps each, against a decision price of 10
    (ex.dir / "f.csv").write_text("ticker,shares,price\n" + rows + "\n")
    ex.ingest(lambda as_of, t: 10.0)
    assert ex.costs()["effective_bps"] == pytest.approx(200.0)
    assert ex.cost_bps() == pytest.approx(15.0), "blend (102.5) capped at 3x the configured cost"
    ex2 = ExecutionTracker(tmp_path, ExecutionConfig(learn_costs=False), capital=1e6, configured_cost_bps=5)
    assert ex2.cost_bps() == 5, "measured but not learning: configured cost stays in use"


def _cfg(sd, slip=8.0, learn=True):
    cfg = RunConfig()
    cfg.state_dir = str(sd)
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    cfg.realtime.monitor_every_bars = 5
    cfg.execution.simulate_fills_bps = slip
    cfg.execution.learn_costs = learn
    cfg.execution.min_fills, cfg.execution.prior_fills = 200, 200
    return cfg


SPEC = {"factors": ["neg(ts_sum(returns, 5))"], "weights": [1.0], "method": "equal", "halflife": 0.0,
        "universe": {"min_history": 30}, "backtest": {"min_assets": 10}}


def test_realtime_closes_the_loop_with_a_simulated_broker(tmp_path):
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine
    from alphaswarm.security import verify_state
    from alphaswarm.streams import ReplayStream

    m = generate_market(SyntheticConfig(n_assets=80, n_days=500, seed=6))
    eng = RealtimeEngine(_cfg(tmp_path), history=m.slice(0, 440))
    eng.state["research"]["every"] = 10**6
    eng._deploy("promoted", SPEC, "test")
    eng.run(ReplayStream(m, 440, stop=480))
    s = eng.execution.summary()
    assert s["fills"] > 500 and s["recon"]["status"] == "ok" and s["recon"]["gross_diff"] < 0.01
    assert s["slippage_bps"] == pytest.approx(8.0, abs=1.5), "the measured cost is the broker's slippage"
    assert 5.0 < eng.cfg.backtest.cost_bps < 8.0, "learning moves the cost in use toward the measured one"
    report = (tmp_path / "realtime_report.md").read_text()
    assert "## Execution (fills from the OMS)" in report
    assert verify_state(tmp_path)["ok"], "fill files are in the audit log"
    assert any(e["kind"] == "cost_model_updated" for e in eng.state["events"])
    alerts = [json.loads(line) for line in (tmp_path / "alerts.jsonl").read_text().splitlines()]
    assert any(a["kind"] == "cost_model_updated" for a in alerts), "the alert is delivered, not lost"


def test_autopilot_reconciles_and_measures_costs(tmp_path):
    from alphaswarm.autopilot import Autopilot
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.memory import FactorRecord

    m = generate_market(SyntheticConfig(n_assets=60, n_days=700, seed=4))
    cfg = _cfg(tmp_path, slip=12.0, learn=False)
    a = cfg.autopilot
    a.replay, a.replay_start_days, a.replay_step_days, a.target_library = True, 500, 1, 1
    pilot = Autopilot(cfg, history=m)
    try:
        pilot.kb.add_factor(FactorRecord(expr=SPEC["factors"][0], key=SPEC["factors"][0], origin="t", operator="t",
                                         round=0, run_id="t", train={}, validation={"sharpe": 1.0}, dsr=0.99))
        pilot.state["research"].update(last_cycle=0, every=10**6)
        pilot.state["champions"].append({"version": 1, "deployed_at": "0000", "spec": SPEC, "reason": "test"})
        for _ in range(6):
            pilot.run_cycle()
        s = pilot.p.execution.summary()
        assert s["fills"] > 100 and s["recon"]["status"] == "ok"
        assert s["slippage_bps"] == pytest.approx(12.0, abs=2.5)
        assert pilot.cfg.backtest.cost_bps == 5.0, "not learning: the configured cost stays"
        assert "## Execution" in (tmp_path / "autopilot_report.md").read_text()
    finally:
        pilot.close()
    assert np.isfinite(s["effective_bps"])


def test_fill_parser_edge_cases(tmp_path):
    from alphaswarm.execution import FillFileError

    f = tmp_path / "bom.csv"  # Excel writes a byte-order mark; headers in any case and spacing
    f.write_bytes("﻿ Ticker , Shares ,PRICE,as_of,seq\nAAA,10,5,2025-01-02,7\n\nBBB,-3,2,,\n".encode())
    fills, dropped = read_fills(f)
    assert dropped == 0 and [(x["ticker"], x["as_of"], x["seq"]) for x in fills] == [
        ("AAA", "2025-01-02", 7), ("BBB", None, None)]
    for bad in ("ticker,shares,price\nAAA,1,2,3,4\n", "", "ticker,qty,price\nAAA,1,2\n"):
        (tmp_path / "x.csv").write_text(bad)
        with pytest.raises(FillFileError):
            read_fills(tmp_path / "x.csv")
    (tmp_path / "bin.csv").write_bytes(b"\xff\xfe\x00garbage\x9c")
    with pytest.raises(FillFileError):
        read_fills(tmp_path / "bin.csv")


def test_read_targets_sees_every_new_order_file(tmp_path):
    from alphaswarm.execution import read_targets

    for seq in range(1, 6):  # rewritten many times within one clock tick, same sizes: never a stale answer
        _outbox(tmp_path, seq=seq, targets=(("AAA", seq, 10.0),))
        m, shares, _ = read_targets(tmp_path / "outbox")
        assert m["seq"] == seq and shares == {"AAA": float(seq)}
    m["seq"], shares["AAA"] = -1, -1.0  # callers may modify what they get without corrupting the cache
    assert read_targets(tmp_path / "outbox")[0]["seq"] == 5


def test_orders_flushed_after_the_decision_and_state_flushes_throttled(tmp_path, monkeypatch):
    import os

    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine
    from alphaswarm.streams import ReplayStream

    m = generate_market(SyntheticConfig(n_assets=60, n_days=400, seed=3))
    cfg = _cfg(tmp_path, slip=-1.0)  # no simulated broker
    cfg.realtime.sync_seconds = 3600.0
    eng = RealtimeEngine(cfg, history=m.slice(0, 340))
    eng.state["research"]["every"] = 10**6
    eng._schedule_research = lambda: None
    eng._deploy("promoted", SPEC, "test")
    import threading

    synced = []  # (thread, path's fd) of every flush to disk
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(threading.current_thread().name), real_fsync(fd)))
    main = threading.current_thread().name
    during_bars = []
    eng.run(ReplayStream(m, 340, stop=360),
            progress=lambda info: during_bars.append(sum(t == main for t in synced)))
    n_orders = sum(1 for b in eng.bar_log if b.get("orders"))
    assert n_orders > 5
    # after the first bar (which saves the knowledge base once) the engine itself never waits for the disk
    assert during_bars[-1] == during_bars[0], "no flush on the engine's thread: state throttled, orders in background"
    assert synced.count("alphaswarm-fsync") >= 2, "the order files are flushed, by the background thread"
    assert sum(t == main for t in synced) > during_bars[-1], "closing the engine flushes the state"
    assert (tmp_path / "outbox" / "latest_orders.json").exists()

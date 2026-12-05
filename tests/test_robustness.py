"""Bug fixes found in review: config values validated, specs checked, annualisation, alert worker shutdown."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphaswarm.analytics.portfolio import PortfolioSpec
from alphaswarm.config import AlertsConfig, RunConfig


def test_config_values_are_validated_all_at_once():
    RunConfig().validate()
    with pytest.raises(ValueError) as e:
        RunConfig.from_dict({"portfolio": {"methods": [], "halflives": [-1]}, "backtest": {"cost_bps": -1},
                             "limits": {"max_turnover": -0.1}, "compute": {"cpu": "fpga"},
                             "risk": {"model_window": 3, "model_factors": 5}})
    msg = str(e.value)
    for part in ("portfolio.methods", "portfolio.halflives", "backtest.cost_bps", "limits.max_turnover",
                 "compute.cpu", "risk.model_window"):
        assert part in msg, part
    with pytest.raises(ValueError, match="unknown setting"):
        RunConfig.from_dict({"critic": {"min_dsr_typo": 0.5}})


def test_engines_refuse_invalid_settings_made_in_code(tmp_path):
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine

    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.poll_seconds = 0
    with pytest.raises(ValueError, match="poll_seconds"):
        RealtimeEngine(cfg, history=generate_market(SyntheticConfig(n_assets=20, n_days=100, seed=1)))
    assert not (tmp_path / ".autopilot.lock").exists() or open(tmp_path / ".autopilot.lock").read() == ""


def test_portfolio_spec_needs_one_weight_per_factor():
    with pytest.raises(ValueError, match="one weight per factor"):
        PortfolioSpec.from_dict({"factors": ["a", "b"], "weights": [1.0], "method": "equal", "halflife": 0})
    with pytest.raises(ValueError):
        PortfolioSpec(["a"], [float("nan")], "equal", 0.0)
    with pytest.raises(ValueError):
        PortfolioSpec([], [], "equal", 0.0)


def test_dashboard_annualises_with_the_books_own_bar_frequency(tmp_path):
    from alphaswarm.dashboard import collect

    rows = ["signal_date,realized_date,gross,cost,net,turnover,exposure,n_long,n_short,version,scale"]
    for i in range(100):
        net = 0.001 if i % 3 else -0.0005
        rows.append(f"t{i:03d},t{i + 1:03d},{net},0,{net},0.1,1,10,10,1,1")
    (tmp_path / "track_record.csv").write_text("\n".join(rows) + "\n")
    daily = collect(tmp_path)["track"]["stats"]["sharpe"]
    (tmp_path / "config.json").write_text(json.dumps({"backtest": {"bars_per_year": 98280}}))
    minute = collect(tmp_path)["track"]["stats"]["sharpe"]
    assert minute == pytest.approx(daily * (98280 / 252) ** 0.5)


def test_status_annualises_with_the_books_own_bar_frequency(tmp_path, capsys):
    from alphaswarm.analytics.metrics import periods_per_year, set_periods_per_year
    from alphaswarm.cli import main

    (tmp_path / "realtime_state.json").write_text(json.dumps({
        "bars": 1, "last_ts": "x", "champions": [], "risk": {"scale": 1.0},
        "research": {"runs": 0, "every": 20, "last_bar": None}, "latency_ms": {}}))
    (tmp_path / "config.json").write_text(json.dumps({"backtest": {"bars_per_year": 98280}}))
    try:
        assert main(["status", "--state", str(tmp_path)]) == 0
        assert periods_per_year() == 98280
    finally:
        set_periods_per_year(252)


def test_alert_worker_survives_a_close_that_times_out(tmp_path, monkeypatch):
    """close() gives up waiting on a slow webhook; the worker must still finish cleanly."""
    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: errors.append(args.exc_value))

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(0.6)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        from alphaswarm.alerts import Alerter

        al = Alerter(AlertsConfig(webhook_url=f"http://127.0.0.1:{srv.server_address[1]}/", events=("x", "y")),
                     tmp_path, "test")
        worker = al._worker
        al.notify("x", {})
        al.notify("y", {})
        al.close(timeout=0.1)  # gives up while the first post is still in flight
        worker.join(5)
        assert not worker.is_alive() and errors == [] and al.sent == 2
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# Windows: files held open by readers (dashboard, OMS, antivirus)
# ---------------------------------------------------------------------------


def test_replace_waits_out_a_brief_windows_lock(tmp_path, monkeypatch):
    import os

    from alphaswarm import fsutil
    from alphaswarm.memory import atomic_write_json

    monkeypatch.setattr(fsutil, "_WINDOWS", True)
    real, calls = os.replace, []

    def locked_twice(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError(13, "Access is denied")
        real(src, dst)

    monkeypatch.setattr(os, "replace", locked_twice)
    atomic_write_json(tmp_path / "state.json", {"a": 1})
    assert json.loads((tmp_path / "state.json").read_text()) == {"a": 1} and len(calls) == 3
    assert not list(tmp_path.glob("*.tmp")), "no temporary files left behind"

    monkeypatch.setattr(fsutil, "TIMEOUT", 0.05)
    monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError(13, "Access is denied")))
    with pytest.raises(PermissionError):
        atomic_write_json(tmp_path / "state.json", {"a": 2})
    assert not list(tmp_path.glob("*.tmp"))


def test_engine_keeps_trading_when_a_save_fails(tmp_path, monkeypatch):
    from alphaswarm import realtime as rt
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.streams import ReplayStream

    m = generate_market(SyntheticConfig(n_assets=40, n_days=400, seed=2))
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    eng = rt.RealtimeEngine(cfg, history=m.slice(0, 380))
    eng.state["research"]["every"] = 10**6
    real, n = rt.atomic_write_json, {"fails": 0}

    def flaky(path, obj, compact=False, durable=True):
        if path.name == "realtime_state.json" and n["fails"] < 5:
            n["fails"] += 1
            raise PermissionError(13, "Access is denied")
        real(path, obj, compact=compact, durable=durable)

    monkeypatch.setattr(rt, "atomic_write_json", flaky)
    infos = eng.run(ReplayStream(m, 380, stop=395))
    assert len(infos) == 15 and all(i["status"] == "ok" for i in infos), "trading carried on"
    kinds = [e["kind"] for e in eng.state["events"]]
    assert kinds.count("checkpoint_failed") == 1 and "checkpoint_recovered" in kinds
    assert json.loads((tmp_path / "realtime_state.json").read_text())["bars"] == 15, "state saved once it could"


def test_dated_order_files_have_portable_names():
    from alphaswarm.fsutil import safe_filename

    assert safe_filename("2026-12-04T15:30:00") == "2026-12-04T15-30-00"
    assert safe_filename("2026-12-04") == "2026-12-04"


def test_book_lock_uses_msvcrt_on_windows(tmp_path, monkeypatch):
    import builtins
    import sys
    import types

    from alphaswarm.autopilot import AutopilotLocked, _Lock

    held = set()
    calls = []

    def locking(fd, mode, n):
        calls.append(mode)
        key = "book"
        if mode == fake.LK_NBLCK:
            if key in held:
                raise OSError("locked")
            held.add(key)
        elif mode == fake.LK_UNLCK:
            held.discard(key)

    fake = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=locking)
    real_import = builtins.__import__

    def no_fcntl(name, *a, **kw):
        if name == "fcntl":
            raise ImportError(name)
        return real_import(name, *a, **kw)

    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.delitem(sys.modules, "fcntl", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_fcntl)

    a, b = _Lock(tmp_path / "autopilot.lock"), _Lock(tmp_path / "autopilot.lock")
    a.acquire()
    with pytest.raises(AutopilotLocked):
        b.acquire()
    a.release()
    b.acquire()
    b.release()
    assert calls == [2, 2, 0, 2, 0] and not held


def test_background_sync_flushes_coalesces_and_closes(tmp_path, monkeypatch):
    import os

    from alphaswarm import fsutil

    done = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (time.sleep(0.01), done.append(fd), real(fd)))
    files = [tmp_path / f"{i}.txt" for i in range(3)]
    for f in files:
        f.write_text("x")
    bg = fsutil.BackgroundSync()
    for _ in range(50):  # rewritten far faster than the disk flushes: coalesced, not queued 150 times
        bg.submit(*files)
    bg.flush()
    assert 3 <= len(done) < 150
    bg.submit(tmp_path / "missing.txt")  # a file that vanished is skipped, not an error
    bg.close()
    assert not bg._thread.is_alive()

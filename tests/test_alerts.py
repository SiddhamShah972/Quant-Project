"""Alerts: important events reach a webhook, never block or break trading, and are rate limited."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphaswarm.alerts import Alerter, format_text, resolve_webhook
from alphaswarm.config import AlertsConfig, RunConfig
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.pretrade import halt
from alphaswarm.realtime import RealtimeEngine
from alphaswarm.streams import ReplayStream


@pytest.fixture
def hook():
    """A local webhook that records every JSON body posted to it."""
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/hook", got
    srv.shutdown()
    srv.server_close()


def test_events_reach_the_webhook_and_the_local_log(tmp_path, hook):
    url, got = hook
    al = Alerter(AlertsConfig(webhook_url=url, events=("retired",)), tmp_path, "test")
    assert al.notify("retired", {"kind": "retired", "date": "2025-01-02", "expr": "neg(ts_sum(returns, 5))"})
    assert not al.notify("research", {"kind": "research"}), "kinds not listed are not alerts"
    al.close()
    assert al.sent == 1 and len(got) == 1
    assert got[0]["kind"] == "retired" and "neg(ts_sum(returns, 5))" in got[0]["text"]
    lines = (tmp_path / "alerts.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["kind"] == "retired"


def test_bursts_are_rate_limited_and_counted(tmp_path):
    now = [0.0]
    al = Alerter(AlertsConfig(events=("derisk",), min_interval_seconds=60), tmp_path, "test", clock=lambda: now[0])
    assert al.notify("derisk", {})
    now[0] = 10
    assert not al.notify("derisk", {}) and not al.notify("derisk", {})
    now[0] = 61
    assert al.notify("derisk", {})
    last = json.loads((tmp_path / "alerts.jsonl").read_text().splitlines()[-1])
    assert last["suppressed"] == 2 and "2 earlier" in last["text"]


def test_delivery_failures_never_raise(tmp_path, caplog):
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here
    al = Alerter(AlertsConfig(webhook_url=f"http://127.0.0.1:{port}/x", events=("halted",), retries=0,
                              timeout_seconds=1), tmp_path, "test")
    assert al.notify("halted", {"reason": "x"})
    al.close()
    assert al.sent == 0 and al.failed == 1
    assert f"127.0.0.1:{port}" not in caplog.text, "the webhook URL is a secret and must not be logged"


def test_webhook_url_rules(monkeypatch):
    assert resolve_webhook(AlertsConfig(webhook_url_env="NOPE_NOT_SET")) == ""
    monkeypatch.setenv("AS_TEST_HOOK", "https://hooks.example.com/abc")
    assert resolve_webhook(AlertsConfig(webhook_url_env="AS_TEST_HOOK")) == "https://hooks.example.com/abc"
    assert resolve_webhook(AlertsConfig(webhook_url="http://localhost:9/x")) == "http://localhost:9/x"
    with pytest.raises(ValueError):
        resolve_webhook(AlertsConfig(webhook_url="http://hooks.example.com/abc"))  # secrets over plain http
    with pytest.raises(ValueError):
        resolve_webhook(AlertsConfig(webhook_url="file:///etc/passwd"))
    al = Alerter(AlertsConfig(webhook_url="ftp://x/y"), "/tmp", "t")  # bad setting: alerts off, no crash
    assert al.url == ""


def test_format_text_is_readable():
    t = format_text("realtime", "kill_switch", {"bar": 3, "ts": "2025-01-02", "kind": "kill_switch",
                                                 "action": "flatten", "reason": "desk", "score": 0.123456})
    assert t == "AlphaSwarm [realtime] kill_switch at 2025-01-02: action=flatten, reason=desk, score=0.1235"


def test_engine_alerts_on_kill_switch_and_lifecycle(tmp_path, hook):
    url, got = hook
    m = generate_market(SyntheticConfig(n_assets=80, n_days=600, seed=5))
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    cfg.realtime.monitor_every_bars = 10**6
    cfg.alerts.webhook_url = url
    eng = RealtimeEngine(cfg, history=m.slice(0, 500))
    eng.state["research"]["every"] = 10**6
    eng._deploy("promoted", {"factors": ["neg(ts_sum(returns, 5))"], "weights": [1.0], "method": "equal",
                             "halflife": 0.0, "universe": {"min_history": 30}, "backtest": {"min_assets": 10}}, "test")
    halt(tmp_path, "test", "flatten")
    eng.run(ReplayStream(m, 500, stop=510))  # closes the engine, which flushes the alerts
    kinds = [g["kind"] for g in got]
    assert kinds[:1] == ["promoted"] and "engine_started" in kinds and "kill_switch" in kinds
    assert kinds[-1] == "engine_stopped"


def test_numpy_values_never_lose_an_alert(tmp_path):
    """Event values are often numpy scalars; formatting them once raised and silently dropped the alert."""
    import json

    import numpy as np

    t = format_text("realtime", "cost_model_updated", {"measured_bps": np.float64(8.1234), "fills": np.int64(12),
                                                       "flag": np.bool_(True), "reason": ""})
    assert t == "AlphaSwarm [realtime] cost_model_updated: measured_bps=8.123, fills=12, flag=True"
    al = Alerter(AlertsConfig(events=("cost_model_updated",)), tmp_path, "test")
    assert al.notify("cost_model_updated", {"measured_bps": np.float64(8.1)})
    rec = json.loads((tmp_path / "alerts.jsonl").read_text().splitlines()[-1])
    assert rec["kind"] == "cost_model_updated" and "8.1" in rec["text"]

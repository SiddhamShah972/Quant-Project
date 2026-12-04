"""Live dashboard: serves real engine state, nothing else; snapshots are self-contained."""

import json
import urllib.error
import urllib.request

import pytest

from alphaswarm.config import RunConfig
from alphaswarm.dashboard import collect, serve_in_background, snapshot
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.realtime import RealtimeEngine
from alphaswarm.streams import ReplayStream


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    d = tmp_path_factory.mktemp("dash")
    cfg = RunConfig()
    cfg.state_dir = str(d)
    cfg.search.batch_size, cfg.search.population = 24, 60
    cfg.autopilot.bootstrap_rounds, cfg.autopilot.research_rounds = 8, 3
    cfg.realtime.async_research = False
    m = generate_market(SyntheticConfig(n_assets=150, n_days=1000, seed=9))
    RealtimeEngine(cfg, history=m.slice(0, 700)).run(ReplayStream(m, 700, stop=800))
    return d


def test_collect_reads_engine_state(state):
    d = collect(state)
    assert d["mode"] == "realtime" and d["bars"] == 100
    assert d["track"]["points"] and d["track"]["stats"]["bars"] > 50
    assert d["portfolio"]["factors"], "a deployed portfolio"
    assert d["positions"]["longs"] and d["positions"]["shorts"]
    assert d["latency_ms"]["p50"] > 0
    assert d["kill"] is None
    json.dumps(d)  # strict JSON


def test_kill_switch_shows_on_the_dashboard(tmp_path):
    from alphaswarm.cli import main

    assert main(["halt", "--state", str(tmp_path), "--reason", "desk review", "--freeze"]) == 0
    k = collect(tmp_path)["kill"]
    assert k["action"] == "freeze" and k["reason"] == "desk review"
    assert main(["resume", "--state", str(tmp_path)]) == 0
    assert collect(tmp_path)["kill"] is None


def test_server_routes(state):
    httpd = serve_in_background(state)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "AlphaSwarm live" in page and "api/state" in page
        api = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert api["mode"] == "realtime"
        for bad in ("/library.json", "/../library.json", "/api/state/../../etc/passwd"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + bad)
            assert e.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_snapshot_is_self_contained(state, tmp_path):
    out = snapshot(state, tmp_path / "dash.html")
    html = out.read_text()
    assert "window.__DATA__ =" in html and '"mode": "realtime"' in html
    assert "</script><script>" not in html.split("window.__DATA__ =", 1)[1].split("</script>", 1)[0]


def test_empty_state_directory(tmp_path):
    d = collect(tmp_path)
    assert d["mode"] == "research" and d["track"]["points"] == [] and d["portfolio"] is None

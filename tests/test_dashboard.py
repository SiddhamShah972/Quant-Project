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


# ---------------------------------------------------------------------------
# security
# ---------------------------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **kw):
        return None


def _get(url, headers=None, opener=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        r = (opener or urllib.request.build_opener(_NoRedirect)).open(req)
        return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_access_token_is_required_and_swapped_for_a_cookie(state):
    token = "s3cret-token-for-tests-1234"
    httpd = serve_in_background(state, token=token)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert _get(base + "/")[0] == 401
        assert _get(base + "/api/state")[0] == 401
        assert _get(base + "/?token=wrong-token-xxxxxxxxxx")[0] == 401
        assert _get(base + f"/api/state?token={token}")[0] == 401, "tokens are only accepted on the page link"
        code, h, _ = _get(base + f"/?token={token}")
        assert code == 303 and h["Location"] == "/", "the token is removed from the address bar"
        cookie = h["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and token not in cookie
        session = cookie.split(";", 1)[0]
        code, _, body = _get(base + "/api/state", {"Cookie": session})
        assert code == 200 and json.loads(body)["mode"] == "realtime"
        assert _get(base + "/api/state", {"Authorization": f"Bearer {token}"})[0] == 200
        assert _get(base + "/api/state", {"Cookie": "alphaswarm_dashboard=forged"})[0] == 401
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_dns_rebinding_and_security_headers(state):
    httpd = serve_in_background(state)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        # a web page that re-points its own domain at 127.0.0.1 still sends its own name as Host
        assert _get(base + "/api/state", {"Host": "evil.example"})[0] == 403
        assert _get(base + "/api/state", {"Host": f"localhost:{httpd.server_address[1]}"})[0] == 200
        code, h, page = _get(base + "/")
        assert code == 200
        csp = h["Content-Security-Policy"]
        assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp and "'sha256-" in csp
        assert "unsafe-inline" not in csp.split("script-src", 1)[1].split(";", 1)[0]
        assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "DENY"
        assert h["Cache-Control"] == "no-store" and "Python" not in h.get("Server", "")
        assert b"https://" not in page and b"http://" not in page, "no third-party requests"
        req = urllib.request.Request(base + "/api/state", method="POST", data=b"x")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code in (405, 501)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_network_dashboard_requires_a_token(state):
    from alphaswarm.cli import main
    from alphaswarm.dashboard import make_server

    with pytest.raises(ValueError):
        make_server(state, host="0.0.0.0", port=0)
    assert main(["dashboard", "--state", str(state), "--host", "0.0.0.0", "--no-token"]) == 2
    assert main(["dashboard", "--state", str(state), "--token", "short"]) == 2


def test_snapshot_cannot_be_broken_out_of(tmp_path):
    """Ticker names come from data files: a hostile one must stay data, not become script."""
    (tmp_path / "outbox").mkdir()
    evil = '</script><script>alert(1)</script><!--'
    (tmp_path / "outbox" / "latest_targets.csv").write_text(f"ticker,weight\n\"{evil}\",0.5\nB,-0.5\n")
    html = snapshot(tmp_path, tmp_path / "s.html").read_text()
    assert evil not in html and "<!--" not in html.split("window.__DATA__", 1)[1].split("</script>", 1)[0]
    assert html.count("<script>") == 2 and 'http-equiv="Content-Security-Policy"' in html
    data = html.split("window.__DATA__ = ", 1)[1].split(";</script>", 1)[0]
    assert json.loads(data)["positions"]["longs"][0]["ticker"] == evil, "the value itself is preserved"


def test_dashboard_over_tls(state, tmp_path):
    import shutil
    import ssl
    import subprocess

    if not shutil.which("openssl"):
        pytest.skip("openssl not available")
    cert, key = tmp_path / "c.pem", tmp_path / "k.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
                    "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"],
                   check=True, capture_output=True)
    httpd = serve_in_background(state, token="tls-token-0123456789abcdef", tls_cert=str(cert), tls_key=str(key))
    ctx = ssl.create_default_context(cafile=str(cert))
    opener = urllib.request.build_opener(_NoRedirect, urllib.request.HTTPSHandler(context=ctx))
    base = f"https://127.0.0.1:{httpd.server_address[1]}"
    try:
        code, h, _ = _get(base + "/?token=tls-token-0123456789abcdef", opener=opener)
        assert code == 303 and "Secure" in h["Set-Cookie"]
        code, h, body = _get(base + "/api/state", {"Authorization": "Bearer tls-token-0123456789abcdef"}, opener)
        assert code == 200 and "max-age" in h["Strict-Transport-Security"]
        with pytest.raises(Exception):  # plain http on the TLS port fails
            urllib.request.urlopen(base.replace("https", "http") + "/api/state", timeout=5)
    finally:
        httpd.shutdown()
        httpd.server_close()

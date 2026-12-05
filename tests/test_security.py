"""Security: untrusted inputs stay data, outputs are signed, the audit trail is tamper-evident."""

import numpy as np
import pandas as pd
import pytest

from alphaswarm.data.loaders import from_long_frame, read_parquet, safe_ticker
from alphaswarm.expr.nodes import MAX_NESTING, ParseError, parse
from alphaswarm.streams import DirectoryStream


def _long(tickers, days=80, extra=None):
    rows = []
    rng = np.random.default_rng(0)
    for t in tickers:
        px = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        for i, d in enumerate(pd.bdate_range("2024-01-01", periods=days)):
            rows.append({"date": d, "ticker": t, "close": px[i], "volume": 1e6, "sector": "Tech\x1b[31m", **(extra or {})})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def test_unsafe_tickers_columns_and_sectors_are_neutralised():
    good = [f"T{i:02d}" for i in range(25)] + ["BRK.B", "^GSPC"]
    bad = ["=HYPERLINK(\"http://x\")", "+cmd", "@SUM(A1)", "-1", "a,b", "bell\x07"]
    df = _long(good + bad, extra={"EPS-Growth": 1.0, "12m mom": 2.0})
    panel = from_long_frame(df)
    assert set(panel.assets) == set(good), "formula-like or control-character tickers are dropped"
    assert panel.quality["unsafe_tickers_dropped"] == len(bad)
    assert {"eps_growth", "f_12m_mom"} <= set(panel.fields), "column names become plain identifiers"
    assert all("\x1b" not in g for g in panel.group_names), "control characters stripped from sector names"
    assert all(safe_ticker(t) for t in panel.assets)


def test_expression_size_and_nesting_are_bounded():
    f = {"close", "returns"}
    assert str(parse("neg(ts_sum(returns, 5))", f)) == "neg(ts_sum(returns, 5))"
    with pytest.raises(ParseError, match="nested"):
        parse("neg(" * (MAX_NESTING + 1) + "close" + ")" * (MAX_NESTING + 1), f)
    with pytest.raises(ParseError, match="longer"):
        parse("add(close, close)" * 500, f)


def test_old_pyarrow_is_refused(monkeypatch, tmp_path):
    pa = pytest.importorskip("pyarrow")
    monkeypatch.setattr(pa, "__version__", "13.0.0")
    with pytest.raises(RuntimeError, match="CVE-2023-47248"):
        read_parquet(tmp_path / "x.parquet")


def test_inbox_rejects_links_and_oversized_files_without_reading_them(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("ticker,close,timestamp\nAAA,1,2024-01-02\n")
    (inbox / "a_link.csv").symlink_to(secret)
    (inbox / "b_big.csv").write_text("ticker,close,timestamp\n" + "AAA,1,2024-01-02\n" * 70000)  # > 1 MB
    (inbox / "c_ok.csv").write_text("ticker,close,timestamp\nAAA,1,2024-01-03\n")
    seen = []
    got = list(DirectoryStream(inbox, poll_seconds=0.01, idle_timeout=0.3, settle_seconds=0.05, max_file_mb=1,
                               on_status=lambda k, **kw: seen.append((k, kw))))
    assert len(got) == 1 and str(got[0][0])[:10] == "2024-01-03"
    assert sorted(p.name for p in (inbox / "rejected").iterdir()) == ["a_link.csv", "b_big.csv"]
    assert secret.exists() and (inbox / "rejected" / "a_link.csv").is_symlink(), "the link moved, its target untouched"
    reasons = {kw["file"]: kw["error"] for k, kw in seen if k == "bar_rejected"}
    assert "symbolic" in reasons["a_link.csv"] and "limit" in reasons["b_big.csv"]


def test_text_in_a_numeric_column_cannot_crash_the_engine(tmp_path):
    from alphaswarm.config import RunConfig
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine

    m = generate_market(SyntheticConfig(n_assets=60, n_days=400, seed=2))
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    eng = RealtimeEngine(cfg, history=m.slice(0, 399))
    try:
        eng.state["research"]["every"] = 10**6
        close = m.close[399].astype(object)
        close[3] = "not a number"
        bar = pd.DataFrame({"ticker": m.assets, "close": close, "volume": m.fields["volume"][399]})
        info = eng.on_bar(m.dates[399], bar)
        assert info["status"] == "ok" and np.isnan(eng.hist.fields["close"][eng.hist.T - 1][3])
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# signed orders and the audit log
# ---------------------------------------------------------------------------

KEY = b"k" * 40


def _orders(tmp_path, key=KEY, seq=7):
    import json

    from alphaswarm.security import seal_manifest

    out = tmp_path / "outbox"
    out.mkdir(exist_ok=True)
    (out / "latest_targets.csv").write_text("ticker,weight\nAAA,0.5\nBBB,-0.5\n")
    m = seal_manifest({"as_of": "2025-01-02", "gross": 1.0}, out / "latest_targets.csv", key, seq)
    (out / "latest_orders.json").write_text(json.dumps(m))
    return out / "latest_orders.json"


def test_signed_orders_detect_tampering_forgery_and_replay(tmp_path):
    import json

    from alphaswarm.security import verify_manifest

    path = _orders(tmp_path)
    assert verify_manifest(path, KEY) == [] and verify_manifest(path, KEY, min_seq=6) == []
    assert "replayed" in verify_manifest(path, KEY, min_seq=7)[0]
    assert "bad signature" in verify_manifest(path, b"x" * 40)[0], "a different key is a forgery"
    m = json.loads(path.read_text())
    m["gross"] = 3.0  # someone edits the manifest
    path.write_text(json.dumps(m))
    assert any("bad signature" in p for p in verify_manifest(path, KEY))
    path = _orders(tmp_path)
    (path.parent / "latest_targets.csv").write_text("ticker,weight\nAAA,5.0\nBBB,-0.5\n")  # someone edits the orders
    assert any("does not match" in p for p in verify_manifest(path, KEY))
    unsigned = _orders(tmp_path, key=None)
    assert verify_manifest(unsigned) == [] and "not signed" in verify_manifest(unsigned, KEY)[0]


def test_audit_chain_detects_edits_deletions_and_downgrades(tmp_path):
    import json

    from alphaswarm.security import AuditLog, verify_audit

    path = tmp_path / "audit.log"
    a = AuditLog(path, KEY)
    for i in range(5):
        a.append("pnl", {"net": f"{0.001 * i:.10f}"})
    a.close()
    assert verify_audit(path, KEY)["ok"] and verify_audit(path, KEY)["entries"] == 5
    assert not verify_audit(path)["ok"], "a signed log needs the key"
    lines = path.read_text().splitlines()

    def check(new_lines):
        path.write_text("\n".join(new_lines) + "\n")
        return verify_audit(path, KEY)

    edited = json.loads(lines[2])
    edited["data"]["net"] = "0.5000000000"
    assert not check(lines[:2] + [json.dumps(edited)] + lines[3:])["ok"], "edited entry"
    assert not check(lines[:2] + lines[3:])["ok"], "deleted entry"
    assert not check([lines[1], lines[0]] + lines[2:])["ok"], "re-ordered entries"
    # forge: rewrite the whole log without the key, as a consistent plain-hash chain
    path.unlink()
    forged = AuditLog(path, None)
    for i in range(5):
        forged.append("pnl", {"net": "0.9000000000"})
    forged.close()
    rep = verify_audit(path, KEY)
    assert not rep["ok"] and "no entry is signed" in rep["problems"][-1]


def test_audit_log_survives_a_torn_last_line(tmp_path):
    from alphaswarm.security import AuditLog, verify_audit

    path = tmp_path / "audit.log"
    a = AuditLog(path, KEY)
    a.append("event", {"kind": "x"})
    a.close()
    with open(path, "a") as fh:
        fh.write('{"seq": 2, "half')  # crash mid-write
    b = AuditLog(path, KEY)  # repairs: the half line was never a complete entry
    b.append("event", {"kind": "y"})
    b.close()
    rep = verify_audit(path, KEY)
    assert rep["ok"] and rep["entries"] == 2


def _engine_cfg(tmp_path):
    from alphaswarm.config import RunConfig

    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    cfg.realtime.monitor_every_bars = 10**6
    return cfg


SPEC = {"factors": ["neg(ts_sum(returns, 5))"], "weights": [1.0], "method": "equal", "halflife": 0.0,
        "universe": {"min_history": 30}, "backtest": {"min_assets": 10}}


def test_realtime_engine_signs_orders_and_audits_its_track_record(tmp_path, monkeypatch):
    import csv

    from alphaswarm.cli import main
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine
    from alphaswarm.security import verify_manifest, verify_state
    from alphaswarm.streams import ReplayStream

    monkeypatch.setenv("ALPHASWARM_SIGNING_KEY", KEY.decode())
    m = generate_market(SyntheticConfig(n_assets=60, n_days=500, seed=3))
    eng = RealtimeEngine(_engine_cfg(tmp_path), history=m.slice(0, 450))
    eng.state["research"]["every"] = 10**6
    eng._deploy("promoted", SPEC, "test")
    eng.run(ReplayStream(m, 450, stop=480))
    rep = verify_state(tmp_path, KEY)
    assert rep["ok"], rep["problems"]
    assert rep["keyed"] and rep["track_rows"] > 20
    assert verify_manifest(tmp_path / "outbox" / "latest_orders.json", KEY) == []
    assert main(["verify", "--state", str(tmp_path)]) == 0

    # resume: the chain continues across restarts
    eng = RealtimeEngine(_engine_cfg(tmp_path), history=m.slice(0, 480))
    eng.run(ReplayStream(m, 480, stop=490))
    assert verify_state(tmp_path, KEY)["ok"]

    # someone improves the track record by hand
    track = tmp_path / "track_record.csv"
    rows = list(csv.DictReader(open(track)))
    rows[5]["net"] = "0.0500000000"
    with open(track, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rep = verify_state(tmp_path, KEY)
    assert not rep["ok"] and any("row 6" in p for p in rep["problems"])
    assert main(["verify", "--state", str(tmp_path)]) == 3


def test_weak_or_missing_required_key_refuses_to_start(tmp_path, monkeypatch):
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine

    m = generate_market(SyntheticConfig(n_assets=40, n_days=300, seed=1))
    monkeypatch.setenv("ALPHASWARM_SIGNING_KEY", "short")
    with pytest.raises(ValueError, match="shorter"):
        RealtimeEngine(_engine_cfg(tmp_path), history=m)
    monkeypatch.delenv("ALPHASWARM_SIGNING_KEY")
    cfg = _engine_cfg(tmp_path)
    cfg.security.require_signing = True
    with pytest.raises(ValueError, match="require_signing"):
        RealtimeEngine(cfg, history=m)
    RealtimeEngine(_engine_cfg(tmp_path), history=m).close()  # the lock was released on the failures


def test_autopilot_signs_orders_and_audits(tmp_path, monkeypatch):
    from alphaswarm.autopilot import Autopilot
    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.memory import FactorRecord
    from alphaswarm.security import verify_state

    monkeypatch.setenv("ALPHASWARM_SIGNING_KEY", KEY.decode())
    m = generate_market(SyntheticConfig(n_assets=60, n_days=700, seed=4))
    cfg = _engine_cfg(tmp_path)
    a = cfg.autopilot
    a.replay, a.replay_start_days, a.replay_step_days, a.target_library = True, 500, 20, 1
    pilot = Autopilot(cfg, history=m)
    try:
        pilot.kb.add_factor(FactorRecord(expr=SPEC["factors"][0], key=SPEC["factors"][0], origin="t", operator="t",
                                         round=0, run_id="t", train={}, validation={"sharpe": 1.0}, dsr=0.99))
        pilot.state["research"].update(last_cycle=0, every=10**6)
        pilot.state["champions"].append({"version": 1, "deployed_at": "0000", "spec": SPEC, "reason": "test"})
        for _ in range(3):
            pilot.run_cycle()
    finally:
        pilot.close()
    rep = verify_state(tmp_path, KEY)
    assert rep["ok"], rep["problems"]
    assert rep["track_rows"] > 20 and rep["last_orders"]["signed"]


# ---------------------------------------------------------------------------
# secure defaults
# ---------------------------------------------------------------------------


def test_state_directory_is_private_and_posture_is_reported(tmp_path, monkeypatch):
    import os
    import stat

    from alphaswarm.config import RunConfig
    from alphaswarm.security import posture, secure_state_dir

    d = tmp_path / "book"
    d.mkdir()
    os.chmod(d, 0o777)
    cfg = RunConfig()
    cfg.state_dir = str(d)
    monkeypatch.delenv("ALPHASWARM_SIGNING_KEY", raising=False)
    levels = {lvl for lvl, msg in posture(d, cfg) if str(d) in msg}
    assert "FAIL" in levels, "a world-writable book is a failure"
    secure_state_dir(d)
    mode = stat.S_IMODE(d.stat().st_mode)
    assert mode & 0o027 == 0 and mode & 0o700 == 0o700, oct(mode)
    findings = posture(d, cfg)
    assert ("OK", f"{d}: no access for other users") in findings
    assert any(lvl == "WARN" and "no signing key" in msg for lvl, msg in findings)
    cfg.alerts.webhook_url = "https://hooks.slack.com/services/x"
    assert any("secret" in msg for lvl, msg in posture(d, cfg) if lvl == "WARN")
    monkeypatch.setenv("ALPHASWARM_SIGNING_KEY", "short")
    assert any(lvl == "FAIL" for lvl, _ in posture(d, cfg))


def test_engines_create_private_state(tmp_path):
    import stat

    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine

    cfg = _engine_cfg(tmp_path / "new_book")
    RealtimeEngine(cfg, history=generate_market(SyntheticConfig(n_assets=30, n_days=300, seed=1))).close()
    assert stat.S_IMODE((tmp_path / "new_book").stat().st_mode) & 0o027 == 0


def test_read_only_numba_cache_falls_back_to_a_private_temp_dir(tmp_path, monkeypatch):
    import os
    import stat

    numba_config = pytest.importorskip("numba.core.config")
    from alphaswarm.expr.kernels import _ensure_writable_cache

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "kernel.nbi").write_text("cached")
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(numba_config, "CACHE_DIR", str(blocker / "cache"))  # cannot be created, even by root
    _ensure_writable_cache()
    new = numba_config.CACHE_DIR
    assert new != str(blocker / "cache") and os.path.isdir(new)
    assert stat.S_IMODE(os.stat(new).st_mode) == 0o700, "private, never a predictable shared path"
    monkeypatch.setattr(numba_config, "CACHE_DIR", str(seed))
    os.chmod(seed, 0o500)
    try:
        if os.access(seed, os.W_OK):  # root ignores permission bits: the read-only case is covered above
            return
        _ensure_writable_cache()
        assert (numba_config.CACHE_DIR != str(seed)
                and open(os.path.join(numba_config.CACHE_DIR, "kernel.nbi")).read() == "cached"), "seeded copy"
    finally:
        os.chmod(seed, 0o700)


def test_audit_log_resumes_large_logs_from_the_tail(tmp_path):
    from alphaswarm.security import AuditLog, verify_audit

    path = tmp_path / "audit.log"
    a = AuditLog(path, KEY)
    for i in range(3000):  # several hundred KB: more than one read window
        a.append("pnl", {"net": f"{i:.10f}", "pad": "x" * 60})
    a.close()
    b = AuditLog(path, KEY)
    assert b.seq == 3000
    b.append("event", {"kind": "resumed"})
    b.close()
    with open(path, "a") as fh:
        fh.write('{"seq": 3002, "partial": "' + "y" * 100000)  # a torn line longer than the read window
    c = AuditLog(path, KEY)
    assert c.seq == 3001
    c.close()
    rep = verify_audit(path, KEY)
    assert rep["ok"] and rep["entries"] == 3001


def test_books_that_predate_the_audit_log_verify_and_stay_protected(tmp_path, monkeypatch):
    """Upgrading: existing history is pinned by a baseline entry instead of failing verification forever."""
    import csv

    from alphaswarm.data.synthetic import SyntheticConfig, generate_market
    from alphaswarm.realtime import RealtimeEngine
    from alphaswarm.security import verify_state
    from alphaswarm.streams import ReplayStream

    monkeypatch.setenv("ALPHASWARM_SIGNING_KEY", KEY.decode())
    m = generate_market(SyntheticConfig(n_assets=60, n_days=500, seed=3))
    cfg = _engine_cfg(tmp_path)
    cfg.security.audit_log = False  # an older version: no audit log
    eng = RealtimeEngine(cfg, history=m.slice(0, 450))
    eng.state["research"]["every"] = 10**6
    eng._deploy("promoted", SPEC, "test")
    eng.run(ReplayStream(m, 450, stop=470))
    old_rows = len(list(csv.DictReader(open(tmp_path / "track_record.csv"))))
    assert old_rows > 10 and not (tmp_path / "audit.log").exists()

    eng = RealtimeEngine(_engine_cfg(tmp_path), history=m.slice(0, 470))  # upgraded
    eng.run(ReplayStream(m, 470, stop=480))
    rep = verify_state(tmp_path, KEY)
    assert rep["ok"], rep["problems"]
    assert rep["baseline_rows"] == old_rows and rep["track_rows"] > old_rows

    track = tmp_path / "track_record.csv"
    rows = list(csv.DictReader(open(track)))
    rows[2]["net"] = "0.0900000000"  # doctor a row from before the upgrade
    with open(track, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rep = verify_state(tmp_path, KEY)
    assert not rep["ok"] and any("predate" in p for p in rep["problems"])

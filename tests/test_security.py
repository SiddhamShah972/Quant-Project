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

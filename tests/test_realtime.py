"""Real-time engine: streaming == batch, forward-only P&L, background research, bar sources."""

import threading
import time

import numpy as np
import pandas as pd
import pytest

from alphaswarm.agents.operations import read_track_record
from alphaswarm.config import RunConfig
from alphaswarm.data.panel import MarketPanel
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.expr.evaluator import Evaluator
from alphaswarm.expr.grammar import Grammar, GrammarLimits
from alphaswarm.expr.nodes import lookback
from alphaswarm.expr.ops import EvalContext
from alphaswarm.live import build_stack, spec_weights
from alphaswarm.realtime import GrowingPanel, RealtimeEngine, StreamingScorer
from alphaswarm.streams import DirectoryStream, QueueStream, ReplayStream

FACTORS = ["neg(ts_sum(returns, 5))", "neg(ts_std(returns, 20))", "ts_mean(ts_min(ts_mean(returns, 10), 20), 10)"]


def spec_dict(halflife=0.0):
    return {"factors": FACTORS, "weights": [0.5, 0.3, 0.2], "method": "equal", "halflife": halflife,
            "universe": {"min_price": 1.0, "min_history": 30, "top_n": 120}, "backtest": {"min_assets": 10}}


@pytest.fixture(scope="module")
def market():
    return generate_market(SyntheticConfig(n_assets=150, n_days=1000, seed=9))


def test_lookback_window_reproduces_full_history(market):
    """The latest value of any expression only depends on its look-back window."""
    g = Grammar(field_units=dict(market.field_units), limits=GrammarLimits(max_depth=5, max_size=15), has_groups=True)
    rng = np.random.default_rng(3)
    full = Evaluator(market.fields, EvalContext(groups=market.groups, min_assets=5))
    for _ in range(80):
        node = g.random_tree(rng)
        n = lookback(node) + 1
        win = {k: v[-n:] for k, v in market.fields.items()}
        a = full.evaluate(node)[-1]
        b = Evaluator(win, EvalContext(groups=market.groups, min_assets=5)).evaluate(node)[-1]
        assert np.array_equal(np.isnan(a), np.isnan(b)), node
        m = np.isfinite(a)
        assert np.allclose(a[m], b[m], rtol=1e-7, atol=1e-9), node


@pytest.mark.parametrize("halflife", [0.0, 3.0])
def test_streaming_scorer_equals_batch_backtest(market, halflife):
    start = 500
    spec_d = spec_dict(halflife)
    spec, _, _, ev, bt = build_stack(spec_d, market)
    _, batch = spec_weights(spec, ev, bt)  # whole history at once
    hist = GrowingPanel(market.slice(0, start))
    scorer = StreamingScorer(spec_d, hist)
    scorer.warm(hist)
    fields = [k for k in market.fields if k != "returns"]
    for t in range(start, start + 60):
        hist.append(market.dates[t], {k: market.fields[k][t] for k in fields})
        w, _ = scorer.score(hist)
        np.testing.assert_allclose(w, batch[t], atol=1e-9, err_msg=f"bar {t}")
    assert scorer.window < 120, "scoring cost must not grow with history"


def test_streaming_cross_sectional_ops_see_the_batch_universe(market):
    """A rank deep under time-series windows must rank within the same liquidity universe as the batch run.

    The top-N universe needs ``adv_window`` bars of traded value, so the trailing window must reach far
    enough back that every row a cross-sectional operator touches has its full liquidity history.
    """
    start = 500
    spec_d = {"factors": ["ts_mean(ts_mean(cs_rank(ts_sum(returns, 5)), 30), 30)"], "weights": [1.0],
              "method": "equal", "halflife": 0.0,
              "universe": {"min_price": 1.0, "min_history": 30, "top_n": 60, "adv_window": 20},
              "backtest": {"min_assets": 10}}
    spec, _, _, ev, bt = build_stack(spec_d, market)
    _, batch = spec_weights(spec, ev, bt)
    hist = GrowingPanel(market.slice(0, start))
    scorer = StreamingScorer(spec_d, hist)
    fields = [k for k in market.fields if k != "returns"]
    for t in range(start, start + 30):
        hist.append(market.dates[t], {k: market.fields[k][t] for k in fields})
        w, _ = scorer.score(hist)
        np.testing.assert_allclose(w, batch[t], atol=1e-9, err_msg=f"bar {t}")


def test_history_cap_never_starves_the_scorer(tmp_path, market):
    """A memory cap smaller than what the deployed book reads is raised instead of silently truncating."""
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.max_history_bars = 40
    eng = RealtimeEngine(cfg, history=market.slice(0, 300))
    try:
        spec = spec_dict()
        spec["risk"] = {"beta_neutral": True, "model_window": 120, "model_refresh": 10}
        eng._install(spec)
        need = eng.scorer.bars_needed
        assert need >= 130 and eng.hist.max_bars > need
        fields = [k for k in market.fields if k != "returns"]
        for t in range(300, 500):
            eng.hist.append(market.dates[t], {k: market.fields[k][t] for k in fields})
            assert eng.hist.T >= need
        w, _ = eng.scorer.score(eng.hist)
        assert np.abs(w).sum() > 0 and abs(w.sum()) < 1e-9
    finally:
        eng.close()


def rt_cfg(state_dir, async_research=False) -> RunConfig:
    cfg = RunConfig()
    cfg.state_dir = str(state_dir)
    cfg.search.batch_size, cfg.search.population = 24, 60
    cfg.autopilot.bootstrap_rounds, cfg.autopilot.research_rounds = 10, 4
    cfg.realtime.async_research = async_research
    cfg.realtime.research_every_bars = 40
    return cfg


@pytest.fixture(scope="module")
def replay_run(tmp_path_factory, market):
    d = tmp_path_factory.mktemp("rt")
    eng = RealtimeEngine(rt_cfg(d), history=market.slice(0, 700))
    infos = eng.run(ReplayStream(market, 700, stop=900))
    return eng, infos


def test_replay_trades_every_bar_forward_only(replay_run, market):
    eng, infos = replay_run
    assert len(infos) == 200 and all(i["status"] == "ok" for i in infos)
    assert eng.state["champions"], "research should have deployed a portfolio"
    rows = read_track_record(eng.state_dir)
    assert len(rows) > 150
    dates = [str(d) for d in market.dates]
    r = market.returns()
    for row in rows[:60]:
        i, k = dates.index(row["signal_date"]), dates.index(row["realized_date"])
        assert k == i + 1 + eng.delay, "position decided at t earns the return of t+1+delay"
    sig = [x["signal_date"] for x in rows]
    assert sig == sorted(sig) and len(set(sig)) == len(sig)
    lat = eng.latency_stats()
    assert lat["bars"] == 200 and lat["p50"] < 250
    assert (eng.state_dir / "outbox" / "latest_targets.csv").exists()
    assert (eng.state_dir / "realtime_report.md").read_text().count("Latency") >= 1


def test_paper_pnl_matches_recomputation(replay_run, market):
    """Rebuild every booked position from the portfolio version that took it; recompute its P&L."""
    eng, _ = replay_run
    rows = read_track_record(eng.state_dir)
    by_version = {c["version"]: c for c in eng.state["champions"]}
    dates = [str(d) for d in market.dates]
    r = market.returns()
    cache = {}
    checked = 0
    for row in rows:
        ch = by_version[row["version"]]
        if ch["version"] not in cache:  # full-history batch weights == streaming weights (tested above)
            spec, _, _, ev, bt = build_stack(ch["spec"], market)
            cache[ch["version"]] = spec_weights(spec, ev, bt)[1]
        i, k = dates.index(row["signal_date"]), dates.index(row["realized_date"])
        if row["signal_date"] <= ch["deployed_at"]:
            continue  # first bars after a swap carry the smoothing state handed over at deployment
        w = cache[ch["version"]][i] * row["scale"]
        assert abs(float(np.nansum(w * np.nan_to_num(r[k]))) - row["gross"]) < 1e-9, row
        assert abs(row["net"] - (row["gross"] - row["cost"])) < 1e-9  # CSV keeps 10 decimals
        checked += 1
    assert checked > 100


def test_resume_rejects_replayed_bars_and_continues(replay_run, market):
    eng, _ = replay_run
    n_rows = len(read_track_record(eng.state_dir))
    eng2 = RealtimeEngine(eng.cfg, history=market.slice(0, 900))
    assert eng2.on_bar(market.dates[890], {"close": market.close[890]})["status"] == "stale"
    infos = eng2.run(ReplayStream(market, 900, stop=920))
    assert all(i["status"] == "ok" for i in infos)
    rows = read_track_record(eng.state_dir)
    sig = [x["signal_date"] for x in rows]
    assert len(rows) > n_rows and len(set(sig)) == len(sig)


def test_incomplete_bar_is_rejected(tmp_path, market):
    eng = RealtimeEngine(rt_cfg(tmp_path), history=market.slice(0, 450))
    close = market.close[450].copy()
    close[20:] = np.nan
    assert eng.on_bar(market.dates[450], {"close": close})["status"].startswith("rejected")
    assert eng.hist.T == 450
    eng.close()


def test_background_research_hot_swaps_without_blocking(tmp_path, market):
    cfg = rt_cfg(tmp_path, async_research=True)
    eng = RealtimeEngine(cfg, history=market.slice(0, 700))
    infos = eng.run(ReplayStream(market, 700, stop=760, speed=25), wait_for_research=True)
    kinds = [e["kind"] for e in eng.state["events"]]
    assert "research_submitted" in kinds and "research" in kinds, kinds
    assert eng.champion() is not None
    assert max(i["decision_ms"] for i in infos) < 1000, "decisions never wait for research"


def test_research_failure_never_stops_trading(tmp_path, market, monkeypatch):
    import alphaswarm.realtime as rt

    def boom(*a, **k):
        raise RuntimeError("simulated research crash")

    monkeypatch.setattr(rt, "research_job", boom)
    eng = RealtimeEngine(rt_cfg(tmp_path), history=market.slice(0, 450))
    infos = eng.run(ReplayStream(market, 450, stop=470))
    assert all(i["status"] == "ok" for i in infos)
    assert any(e["kind"] == "research_failed" for e in eng.state["events"])


def test_directory_and_queue_streams(tmp_path, market):
    inbox = tmp_path / "inbox"
    src = DirectoryStream(inbox, poll_seconds=0.01, idle_timeout=2.0)
    for t in range(450, 455):
        df = pd.DataFrame({"ticker": market.assets, "close": market.close[t], "volume": market.fields["volume"][t]})
        df["timestamp"] = str(market.dates[t])
        df.to_csv(inbox / f"bar_{t}.csv", index=False)
    (inbox / "STOP").touch()
    got = list(src)
    assert len(got) == 0  # STOP is checked first: nothing is processed after a stop request
    (inbox / "STOP").unlink()
    got = list(DirectoryStream(inbox, poll_seconds=0.01, idle_timeout=0.3))
    assert [str(ts)[:10] for ts, _ in got] == [str(market.dates[t]) for t in range(450, 455)]
    assert len(list((inbox / "processed").iterdir())) == 5

    eng = RealtimeEngine(rt_cfg(tmp_path / "state"), history=market.slice(0, 450))
    q = QueueStream()

    def feed():
        for ts, df in got:
            q.push(ts, df)
            time.sleep(0.01)
        q.close()

    threading.Thread(target=feed).start()
    infos = eng.run(q)
    assert [i["status"] for i in infos] == ["ok"] * 5


def test_intraday_minute_bars(tmp_path):
    p = generate_market(SyntheticConfig(n_assets=60, n_days=400, seed=4))
    minutes = np.datetime64("2026-03-02T09:30:00") + np.arange(400).astype("timedelta64[m]")
    intraday = MarketPanel(dates=minutes, assets=p.assets, fields={k: v for k, v in p.fields.items()},
                           groups=p.groups)
    assert intraday.dates.dtype == np.dtype("datetime64[s]")
    cfg = rt_cfg(tmp_path)
    cfg.backtest.bars_per_year = 252 * 390
    cfg.universe.min_history = 30
    eng = RealtimeEngine(cfg, history=intraday.slice(0, 300))
    infos = eng.run(ReplayStream(intraday, 300, stop=330))
    assert all(i["status"] == "ok" for i in infos)
    assert eng.state["last_ts"].startswith("2026-03-02T")


def test_paper_book_pays_borrow_on_its_shorts(tmp_path, market):
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    cfg.realtime.monitor_every_bars = 10**6
    cfg.backtest.borrow_bps = 50.0
    eng = RealtimeEngine(cfg, history=market.slice(0, 600))
    try:
        eng.state["research"]["every"] = 10**6
        eng._deploy("promoted", spec_dict(), "test")
        eng.run(ReplayStream(market, 600, stop=640))
    finally:
        eng.close()
    rows = read_track_record(tmp_path)
    assert len(rows) > 30
    rate = 50.0 / 1e4 / 252
    for r in rows:  # dollar-neutral book: the short side is half the gross
        expect = r["turnover"] * cfg.backtest.cost_bps / 1e4 + r["exposure"] / 2 * rate
        assert abs(r["cost"] - expect) < 1e-9


def test_directory_stream_quarantines_bad_files_and_reports_a_stale_feed(tmp_path, market):
    """One corrupt file never blocks later bars or crashes the engine; a silent feed is reported."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "a_latest.csv").write_text("ticker,close\nAAA,1.0\n")  # no timestamp anywhere
    (inbox / "b_garbage.csv").write_text("\x00\x01 not a csv")
    (inbox / "c_noclose.csv").write_text("ticker,price,timestamp\nAAA,1.0,2020-01-01\n")
    for t in (450, 451):
        df = pd.DataFrame({"ticker": market.assets, "close": market.close[t]})
        df["timestamp"] = str(market.dates[t])
        df.to_csv(inbox / f"d_bar_{t}.csv", index=False)
    seen = []
    src = DirectoryStream(inbox, poll_seconds=0.01, idle_timeout=0.6, stale_after=0.2, settle_seconds=0.05,
                          on_status=lambda kind, **kw: seen.append((kind, kw)))
    got = list(src)
    assert [str(ts)[:10] for ts, _ in got] == [str(market.dates[t]) for t in (450, 451)]
    rejected = sorted(p.name for p in (inbox / "rejected").iterdir())
    assert rejected == ["a_latest.csv", "b_garbage.csv", "c_noclose.csv"]
    kinds = [k for k, _ in seen]
    assert kinds.count("bar_rejected") == 3 and kinds[-1] == "feed_stale"

    # the engine wires itself to the stream: feed problems become events (and alerts)
    (inbox / "e_bad.csv").write_text("nope")
    eng = RealtimeEngine(rt_cfg(tmp_path / "state"), history=market.slice(0, 450))
    stream = DirectoryStream(inbox, poll_seconds=0.01, idle_timeout=0.5, settle_seconds=0.05)
    eng.run(stream)
    assert any(e["kind"] == "bar_rejected" and e["file"] == "e_bad.csv" for e in eng.state["events"])

"""Pre-trade controls: hard limits always hold, the kill switch works in both engines, orders match the book."""

import csv
import json

import numpy as np
import pytest

from alphaswarm.agents.operations import read_track_record
from alphaswarm.autopilot import Autopilot
from alphaswarm.config import LimitsConfig, RunConfig
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.memory import FactorRecord
from alphaswarm.pretrade import KILL_FILE, apply_limits, halt, kill_status, resume
from alphaswarm.realtime import RealtimeEngine
from alphaswarm.streams import ReplayStream

EPS = 1e-9


def _book(rng, n, gross=1.0):
    x = rng.standard_normal(n) * rng.choice([1.0, 5.0], n, p=[0.9, 0.1])
    x -= x.mean()
    return gross * x / np.abs(x).sum()


def test_limits_always_hold_and_only_move_toward_the_target():
    rng = np.random.default_rng(0)
    n, capital = 60, 1e7
    for trial in range(400):
        cfg = LimitsConfig(max_weight=rng.choice([0.0, 0.04, 0.08]), max_gross=rng.choice([0.0, 0.8, 1.2]),
                           max_participation=rng.choice([0.0, 0.05, 0.2]), max_turnover=rng.choice([0.0, 0.1, 0.5]))
        adv = rng.lognormal(13, 1.5, n)
        adv[rng.random(n) < 0.1] = np.nan  # unknown liquidity
        held = np.zeros(n)
        for _ in range(4):  # a few rebalances: held always comes from the previous approved book
            target = _book(rng, n, rng.uniform(0.5, 2.0))
            target[rng.random(n) < 0.05] = np.nan
            sent, rep = apply_limits(target, held, cfg, capital, adv)
            trade = sent - held
            if cfg.max_weight:
                assert np.abs(sent).max() <= cfg.max_weight + EPS, trial
            if cfg.max_gross:
                assert np.abs(sent).sum() <= cfg.max_gross + EPS, trial
            if cfg.max_participation:
                lim = np.where(np.isfinite(adv), cfg.max_participation * adv / capital, 0.0)
                assert (np.abs(trade) <= lim + EPS).all(), trial
            if cfg.max_turnover:
                assert np.abs(trade).sum() <= cfg.max_turnover + EPS, trial
            # every trade goes the way the (capped) target asks, and never past it
            goal = np.clip(np.nan_to_num(target), -cfg.max_weight, cfg.max_weight) if cfg.max_weight else np.nan_to_num(target)
            if cfg.max_gross and np.abs(goal).sum() > cfg.max_gross:
                goal = goal * cfg.max_gross / np.abs(goal).sum()
            want = goal - held
            assert (trade * want >= -EPS).all(), trial
            assert (np.abs(trade) <= np.abs(want) + EPS).all(), trial
            assert rep["status"] == "ok"
            held = sent


def test_no_limits_sends_the_target_and_kill_overrides_everything():
    t = np.array([0.3, -0.2, np.nan, -0.1])
    held = np.array([0.1, 0.1, 0.0, -0.2])
    sent, rep = apply_limits(t, held, LimitsConfig())
    assert np.array_equal(sent, [0.3, -0.2, 0.0, -0.1]) and rep["binding"] == []
    tight = LimitsConfig(max_turnover=0.01)
    flat, rep = apply_limits(t, held, tight, kill={"action": "flatten", "reason": "x"})
    assert not flat.any() and rep["status"] == "halted"
    frozen, _ = apply_limits(t, held, tight, kill={"action": "freeze", "reason": "x"})
    assert np.array_equal(frozen, held)


def test_kill_file_lifecycle(tmp_path):
    assert kill_status(tmp_path) is None
    halt(tmp_path, "risk desk", "freeze")
    st = kill_status(tmp_path)
    assert st["action"] == "freeze" and st["reason"] == "risk desk" and st["at"]
    (tmp_path / KILL_FILE).write_text("not json {")
    assert kill_status(tmp_path)["action"] == "flatten", "an unreadable kill file must still halt"
    assert resume(tmp_path) and kill_status(tmp_path) is None and not resume(tmp_path)
    with pytest.raises(ValueError):
        halt(tmp_path, action="sell everything")


# ---------------------------------------------------------------------------
# engines
# ---------------------------------------------------------------------------

SPEC = {"factors": ["neg(ts_sum(returns, 5))", "neg(ts_std(returns, 20))"], "weights": [0.6, 0.4],
        "method": "equal", "halflife": 0.0, "universe": {"min_price": 1.0, "min_history": 30},
        "backtest": {"min_assets": 10}}


@pytest.fixture(scope="module")
def market():
    return generate_market(SyntheticConfig(n_assets=100, n_days=700, seed=4))


def _targets(state_dir):
    with open(state_dir / "outbox" / "latest_targets.csv") as fh:
        return np.array([float(r["weight"]) for r in csv.DictReader(fh)])


def test_realtime_engine_obeys_limits_and_kill_switch(tmp_path, market):
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    cfg.realtime.research_every_bars = cfg.realtime.max_research_every_bars = 10**6
    cfg.realtime.monitor_every_bars = 10**6
    cfg.limits.max_turnover, cfg.limits.max_weight = 0.15, 0.03
    eng = RealtimeEngine(cfg, history=market.slice(0, 500))
    try:
        eng.state["research"]["every"] = 10**6
        eng._deploy("promoted", SPEC, "test")
        bars = list(ReplayStream(market, 500, stop=560))

        for ts, bar in bars[:30]:
            eng.on_bar(ts, bar)
        rows = read_track_record(tmp_path)
        assert rows and max(r["turnover"] for r in rows) <= 0.15 + EPS
        assert np.abs(_targets(tmp_path)).max() <= 0.03 + EPS
        assert any(e["kind"] == "limits_binding" for e in eng.state["events"])

        halt(tmp_path, "test halt", "flatten")
        for ts, bar in bars[30:40]:
            info = eng.on_bar(ts, bar)
            assert info["pretrade"]["status"] == "halted"
        assert not _targets(tmp_path).any(), "flatten sends zero targets"
        manifest = json.loads((tmp_path / "outbox" / "latest_orders.json").read_text())
        assert manifest["pretrade"]["status"] == "halted"
        assert read_track_record(tmp_path)[-1]["exposure"] == 0.0, "the paper book is flat too"

        resume(tmp_path)
        for ts, bar in bars[40:]:
            eng.on_bar(ts, bar)
        kinds = [e["kind"] for e in eng.state["events"]]
        assert kinds.index("kill_switch") < kinds.index("kill_switch_released")
        rows = read_track_record(tmp_path)
        assert rows[-1]["exposure"] > 0
        # the cap holds on every bar except the flatten itself: a kill switch overrides limits on purpose
        assert max(r["turnover"] for r in rows if r["exposure"] > 0) <= 0.15 + EPS
        assert sum(r["exposure"] == 0 and r["turnover"] > 0.15 for r in rows) == 1
    finally:
        eng.close()
    assert "## Pre-trade controls" in (tmp_path / "realtime_report.md").read_text()


def test_autopilot_kill_switch_and_flat_book_reach_the_outbox(tmp_path, market):
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path)
    a = cfg.autopilot
    a.replay, a.replay_start_days, a.replay_step_days = True, 500, 20
    a.target_library = 1
    pilot = Autopilot(cfg, history=market)
    try:
        for e in SPEC["factors"]:  # the deployed factors are live library members
            pilot.kb.add_factor(FactorRecord(expr=e, key=e, origin="t", operator="t", round=0, run_id="t",
                                             train={}, validation={"sharpe": 1.0}, dsr=0.99))
        pilot.state["research"].update(last_cycle=0, every=10**6)  # no research: only execution is tested
        pilot.state["champions"].append({"version": 1, "deployed_at": "0000", "spec": SPEC, "reason": "test"})
        for _ in range(2):
            pilot.run_cycle()
        assert np.abs(_targets(tmp_path)).sum() > 0.5

        halt(tmp_path, "test", "flatten")
        pilot.run_cycle()
        assert not _targets(tmp_path).any(), "the kill switch flattens the orders"
        assert json.loads((tmp_path / "outbox" / "latest_orders.json").read_text())["pretrade"]["status"] == "halted"

        resume(tmp_path)
        pilot.run_cycle()
        assert np.abs(_targets(tmp_path)).sum() > 0.5

        # the deployment agent halting the book (all factors retired) must also reach the OMS
        pilot.state["champions"].append({"version": 2, "deployed_at": pilot.p.last_date, "spec": None,
                                         "reason": "all factors retired"})
        pilot.run_cycle()
        assert not _targets(tmp_path).any(), "a halted book must send flatten orders"
        kinds = [e["kind"] for e in pilot.state["events"]]
        assert "kill_switch" in kinds and "kill_switch_released" in kinds
    finally:
        pilot.close()

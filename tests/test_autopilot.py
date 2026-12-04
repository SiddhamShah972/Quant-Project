"""Closed-loop autopilot: ingest -> monitor -> research -> deploy -> trade -> learn."""

import csv
import json

import numpy as np
import pytest

from alphaswarm.agents.operations import PTopics, ResearchDirector, read_track_record
from alphaswarm.autopilot import Autopilot, AutopilotLocked
from alphaswarm.cli import main
from alphaswarm.config import RunConfig
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.feeds import ReplayFeed
from alphaswarm.live import build_stack, spec_weights
from alphaswarm.memory import FactorRecord


def replay_cfg(state_dir, start=700, step=30, n_days=1000, seed=21) -> RunConfig:
    cfg = RunConfig()
    cfg.state_dir = str(state_dir)
    s = cfg.data.synthetic
    s.n_assets, s.n_days, s.seed = 120, n_days, seed
    cfg.search.batch_size, cfg.search.population = 24, 60
    a = cfg.autopilot
    a.replay, a.replay_start_days, a.replay_step_days = True, start, step
    a.research_every, a.research_rounds, a.bootstrap_rounds = 4, 3, 6
    return cfg


@pytest.fixture(scope="module")
def history():
    return generate_market(SyntheticConfig(n_assets=120, n_days=1000, seed=21))


@pytest.fixture(scope="module")
def full_replay(tmp_path_factory, history):
    d = tmp_path_factory.mktemp("replay")
    pilot = Autopilot(replay_cfg(d), history=history)
    infos = pilot.run()
    return pilot, infos, history


def test_replay_runs_the_whole_loop_to_the_end(full_replay):
    pilot, infos, history = full_replay
    assert infos and infos[-1]["status"] in ("ok", "exhausted")
    assert pilot.state["last_data_date"] == str(history.dates[-1])
    assert pilot.state["champions"], "a portfolio should have been deployed"
    assert pilot.bus.errors == []
    assert all(i["errors"] == 0 for i in infos)


def test_paper_track_record_is_forward_only(full_replay):
    pilot, _, _ = full_replay
    rows = read_track_record(pilot.state_dir)
    assert len(rows) > 100
    first_deploy = pilot.state["champions"][0]["deployed_at"]
    sig = [r["signal_date"] for r in rows]
    assert sig == sorted(sig) and len(set(sig)) == len(sig), "no duplicates, chronological"
    assert sig[0] >= first_deploy, "never backfilled before the first deployment"
    assert all(r["realized_date"] > r["signal_date"] for r in rows)
    for r in rows:  # every position was taken with the portfolio in force at that date
        in_force = [c for c in pilot.state["champions"] if c["deployed_at"] <= r["signal_date"]][-1]
        assert int(r["version"]) == in_force["version"]


def test_paper_pnl_matches_independent_recomputation(full_replay):
    pilot, _, history = full_replay
    rows = read_track_record(pilot.state_dir)
    dates = [str(d) for d in history.dates]
    ret = history.returns()
    checked = 0
    for r in rows[5:40]:
        ch = [c for c in pilot.state["champions"] if c["deployed_at"] <= r["signal_date"]][-1]
        spec, bcfg, uni, ev, bt = build_stack(ch["spec"], history)  # full history: no look-ahead => same weights
        _, w = spec_weights(spec, ev, bt)
        i = dates.index(r["signal_date"])
        k = i + 1 + bcfg.delay
        assert dates[k] == r["realized_date"]
        gross = float(np.nansum(w[i] * float(r["scale"]) * np.nan_to_num(ret[k])))
        assert abs(gross - r["gross"]) < 1e-9
        checked += 1
    assert checked > 10


def test_orders_reports_and_audit_trail(full_replay):
    pilot, _, history = full_replay
    sd = pilot.state_dir
    manifest = json.loads((sd / "outbox" / "latest_orders.json").read_text())
    if pilot.p.champion():
        assert manifest["as_of"] == str(history.dates[-1])
        with open(sd / "outbox" / "latest_targets.csv") as fh:
            tgt = list(csv.DictReader(fh))
        w = np.array([float(t["weight"]) for t in tgt])
        assert abs(w.sum()) < 1e-6 and 0.4 < np.abs(w).sum() <= 1.0 + 1e-9
    report = (sd / "autopilot_report.md").read_text()
    assert "## Live paper track record" in report and "## Portfolio in force" in report
    msgs = [json.loads(line) for line in (sd / "pipeline.jsonl").read_text().splitlines()]
    first_cycle = [m["topic"] for m in msgs if m["round"] == 0]
    chain = [PTopics.CYCLE_START, PTopics.DATA_UPDATED, PTopics.MONITOR_REPORT, PTopics.RESEARCH_COMPLETED,
             PTopics.DEPLOYMENT_READY, PTopics.PNL_UPDATED, PTopics.CYCLE_COMPLETED]
    pos = [first_cycle.index(t) for t in chain]
    assert pos == sorted(pos), f"agents must hand off in order: {first_cycle}"
    assert any((sd / "research").glob("cycle_*/report.md"))


def test_resume_after_stop_continues_without_duplication(tmp_path, history):
    cfg = replay_cfg(tmp_path)
    a = Autopilot(cfg, history=history)
    a.run(cycles=3)
    cursor, n_rows = a.feed.cursor, len(read_track_record(tmp_path))
    b = Autopilot(cfg, history=history)
    assert b.state["cycle"] == 3 and b.feed.cursor == cursor
    b.run(cycles=2)
    rows = read_track_record(tmp_path)
    sig = [r["signal_date"] for r in rows]
    assert len(rows) > n_rows and len(set(sig)) == len(sig) and sig == sorted(sig)


def test_lock_prevents_two_autopilots_on_one_book(tmp_path, history):
    cfg = replay_cfg(tmp_path)
    a = Autopilot(cfg, history=history)
    with pytest.raises(AutopilotLocked):
        Autopilot(cfg, history=history)
    a.close()
    Autopilot(cfg, history=history).close()  # free again after release


def test_broken_factor_is_retired_and_research_learns_from_it(tmp_path, history):
    cfg = replay_cfg(tmp_path, start=800, step=40)
    pilot = Autopilot(cfg, history=history)
    pilot.run_cycle()  # bootstrap a portfolio
    # inject a factor that "validated" well but is the exact opposite of the planted reversal
    bad = FactorRecord(expr="ts_sum(returns, 5)", key="ts_sum(returns, 5)", origin="test", operator="test", round=0,
                       run_id="t", train={"sharpe": 3.0}, validation={"sharpe": 3.0}, dsr=0.99,
                       accepted_through=str(history.dates[500]))  # "accepted" long ago, failing ever since
    pilot.kb.add_factor(bad)
    pilot.run_cycle()
    rec = pilot.kb.library[bad.key]
    assert rec.status == "retired" and rec.retired_reason.startswith("live")
    events = [e for e in pilot.state["events"] if e["kind"] == "research"]
    assert "factor_retired" in events[-1]["triggers"]
    assert bad.key in set(pilot.kb.agent_state["researcher"]["penalized"])
    pilot.close()


def test_research_failure_does_not_stop_trading(tmp_path, history, monkeypatch):
    cfg = replay_cfg(tmp_path)
    pilot = Autopilot(cfg, history=history)
    pilot.run_cycle()
    version = pilot.p.version()

    def boom(self, rounds):
        raise RuntimeError("simulated research crash")

    monkeypatch.setattr(ResearchDirector, "research", boom)
    pilot.state["research"]["every"] = 1  # force research to be due
    info = pilot.run_cycle()
    assert info["research"]["error"] == "simulated research crash"
    assert pilot.p.version() == version  # champion unchanged
    if pilot.p.champion():
        assert info["orders"] is not None  # still trading
    pilot.close()


def test_deployment_rules(tmp_path, history):
    cfg = replay_cfg(tmp_path)
    pilot = Autopilot(cfg, history=history)
    p = pilot.p
    p.panel = ReplayFeed(cfg, history).latest()
    p.cycle = 0
    lib = [FactorRecord(expr=e, key=e, origin="t", operator="t", round=0, run_id="t", train={}, validation={"sharpe": 2},
                        dsr=0.99) for e in ("neg(ts_sum(returns, 5))", "neg(ts_std(returns, 20))")]
    for r in lib:
        pilot.kb.add_factor(r)
    spec = lambda fs: {"factors": fs, "weights": [1 / len(fs)] * len(fs), "method": "equal", "halflife": 0.0,  # noqa
                       "universe": {}, "backtest": {}}
    dep = next(a for a in pilot.agents if a.name == "deployment")

    def research(chal_sr, champ_sr, fs=("neg(ts_sum(returns, 5))",)):
        pilot.bus.publish(PTopics.RESEARCH_COMPLETED, "test", {
            "challenger": {"spec": spec(list(fs)), "test": {"sharpe": chal_sr}},
            "champion_test": None if champ_sr is None else {"sharpe": champ_sr}})
        return p.info["deployment"]

    assert research(1.5, None) == "promoted"  # first portfolio
    assert research(0.2, 2.0) == "kept"  # challenger below bar
    assert research(1.0, 2.0) == "kept"  # trails champion by more than tolerance
    assert research(1.9, 2.0) == "promoted"  # within tolerance: fresher model wins
    p.state["champions"][-1]["spec"] = spec([r.expr for r in lib])
    pilot.kb.retire(lib[1].key, "live decay: test")
    assert research(0.1, 2.0) == "pruned"  # challenger too weak, champion loses its retired factor
    assert p.champion()["spec"]["factors"] == [lib[0].expr]
    pilot.kb.retire(lib[0].key, "live decay: test")
    assert research(0.1, 2.0) == "halted"  # nothing left: go flat rather than trade dead factors
    assert p.champion() is None and pilot.kb.portfolio_spec is None
    pilot.close()


def test_incomplete_latest_bar_is_not_traded(tmp_path, history):
    cfg = replay_cfg(tmp_path)
    cfg.autopilot.replay = False
    partial = history.slice(0, 800)
    partial.fields["close"][-1, 10:] = np.nan  # vendor delivered only 10 names so far
    pilot = Autopilot(cfg, history=partial)
    info = pilot.run_cycle()
    assert info["data_date"] == str(history.dates[798])
    pilot.close()


def test_stale_data_does_nothing(tmp_path, history):
    cfg = replay_cfg(tmp_path)
    cfg.autopilot.replay = False
    panel = history.slice(0, 800)
    pilot = Autopilot(cfg, history=panel)
    first = pilot.run_cycle()
    second = pilot.run_cycle()
    assert first["status"] == "ok" and second["status"] == "stale"
    assert "orders" not in second and "research" not in second
    pilot.close()


def test_cli_autopilot_and_status(tmp_path, capsys):
    cfg = replay_cfg(tmp_path / "s", start=800, step=50)
    path = tmp_path / "cfg.json"
    cfg.save(path)
    assert main(["autopilot", "--config", str(path), "--cycles", "2"]) == 0
    out = capsys.readouterr().out
    assert "cycle    0" in out and "cycle    1" in out
    assert main(["status", "--state", cfg.state_dir]) == 0
    assert "cycles completed : 2" in capsys.readouterr().out

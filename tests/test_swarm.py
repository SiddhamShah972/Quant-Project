"""End-to-end tests of the multi-agent research loop."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from alphaswarm.bus import Topics
from alphaswarm.cli import main
from alphaswarm.config import RunConfig
from alphaswarm.live import factor_health, generate_targets
from alphaswarm.orchestrator import Swarm
from alphaswarm.report import write_report


def small_cfg(state_dir, alpha=1.0, seed=11, rounds=6) -> RunConfig:
    cfg = RunConfig()
    cfg.state_dir = str(state_dir)
    s = cfg.data.synthetic
    s.n_assets, s.n_days, s.seed, s.alpha_scale = 150, 1000, seed, alpha
    cfg.search.rounds, cfg.search.batch_size, cfg.search.population = rounds, 32, 80
    return cfg


@pytest.fixture(scope="module")
def planted_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("planted")
    sw = Swarm(small_cfg(d))
    sw.run()
    holdout = sw.evaluate_holdout()
    report = write_report(sw, holdout)
    return sw, holdout, report


def test_finds_real_alpha_that_survives_the_holdout(planted_run):
    sw, holdout, _ = planted_run
    assert len(sw.kb.active_factors()) >= 1
    p = holdout["portfolio"]
    assert p["validation"]["sharpe"] > 1.0
    assert p["test"]["sharpe"] > 1.0, "accepted factors should hold up on untouched data"
    assert max(abs(v["rank_corr"]) for v in holdout["planted_recovery"].values()) > 0.5
    assert sw.bus.errors == []


def test_accepts_nothing_on_pure_noise(tmp_path):
    for seed in (11, 12):
        sw = Swarm(small_cfg(tmp_path / str(seed), alpha=0.0, seed=seed))
        sw.run()
        assert sw.kb.n_trials > 100  # it really searched
        assert sw.kb.active_factors() == [], [r.expr for r in sw.kb.active_factors()]


def test_agents_communicate_through_the_bus(planted_run):
    sw, _, _ = planted_run
    counts = sw.bus.stats()["messages"]
    for topic in (Topics.ROUND_START, Topics.HYPOTHESIS_PROPOSED, Topics.EVALUATION_COMPLETED,
                  Topics.VALIDATION_REQUESTED, Topics.FACTOR_ACCEPTED, Topics.LIBRARY_UPDATED,
                  Topics.PORTFOLIO_UPDATED, Topics.ROUND_COMPLETED):
        assert counts.get(topic, 0) > 0, topic
    log = (sw.state_dir / "messages.jsonl").read_text().splitlines()
    msgs = [json.loads(line) for line in log]  # strict JSON throughout
    assert len(msgs) == sum(counts.values())
    # the research agent never receives validation statistics
    for m in msgs:
        if m["topic"] == Topics.EVALUATION_COMPLETED:
            for r in m["payload"]["results"]:
                assert "validation" not in r


def test_report_and_artifacts(planted_run):
    sw, _, report = planted_run
    text = report.read_text()
    for section in ("## Portfolio", "## Factor library", "## Self-improvement", "## Agent communication",
                    "## Capacity", "## Style exposure and residual alpha", "## Alpha decay"):
        assert section in text
    assert (sw.state_dir / "summary.json").exists()
    assert (sw.state_dir / "portfolio_returns.csv").exists()
    assert json.loads((sw.state_dir / "portfolio.json").read_text())["factors"]


def test_state_persists_and_second_run_builds_on_first(planted_run):
    sw, _, _ = planted_run
    kb_trials = sw.kb.n_trials
    bandit = {k: list(v) for k, v in sw.researcher.bandit.items()}
    policy = sw.ctx.policy.as_dict()
    sw2 = Swarm(sw.cfg)
    assert sw2.kb.n_trials == kb_trials
    assert {k: list(v) for k, v in sw2.researcher.bandit.items()} == bandit
    base = sw2.meta.base  # learned policy is restored halfway between what was learned and the defaults
    for k in ("complexity_penalty", "submit_threshold", "immigrant_frac", "novelty_penalty"):
        assert abs(getattr(sw2.ctx.policy, k) - (0.5 * policy[k] + 0.5 * base[k])) < 1e-9, k
    assert sw2.researcher.seeds, "best hypotheses carry over to the next run"
    assert [r.expr for r in sw2.kb.active_factors()] == [r.expr for r in sw.kb.active_factors()]
    assert sw2.round_offset == sw.cfg.search.rounds
    # already-tested hypotheses are not paid for twice
    old = next(iter(sw2.kb.ledger.values()))["expr"]
    res = sw2.evaluator.evaluate({"expr": old, "origin": "test"})
    assert res["status"] == "duplicate"
    sw2.bus.close()


def test_live_targets_and_health(planted_run):
    sw, _, _ = planted_run
    df = generate_targets(sw.state_dir, sw.full_panel, capital=1e6)
    assert abs(df["weight"].sum()) < 1e-9  # dollar neutral
    assert abs(df["weight"].abs().sum() - 1.0) < 1e-9  # gross 1
    assert df.attrs["n_long"] > 0 and df.attrs["n_short"] > 0
    assert set(df["ticker"]) <= set(sw.full_panel.assets)
    health = factor_health(sw.state_dir, sw.full_panel)
    assert len(health) == len(sw.kb.active_factors())
    assert set(health["status"]) <= {"ok", "weak", "decaying", "broken"}


class _FakeClient:
    """Stands in for anthropic.Anthropic(): returns canned structured output."""

    def __init__(self, hypotheses=None, fail=False):
        self.hyp = hypotheses or []
        self.fail = fail
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise ConnectionError("network down")
        text = json.dumps({"hypotheses": self.hyp})
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


def test_llm_researcher_proposals_flow_through_the_same_gates(tmp_path):
    cfg = small_cfg(tmp_path, rounds=2)
    cfg.llm.enabled, cfg.llm.every_n_rounds = True, 1
    fake = _FakeClient([
        {"expression": "cs_rank(neg(ts_sum(returns, 5)))", "rationale": "short-term reversal"},
        {"expression": "add(close, volume)", "rationale": "nonsense units"},
        {"expression": "ts_mean(close", "rationale": "syntax error"},
    ])
    sw = Swarm(cfg, llm_client=fake)
    sw.run()
    assert fake.calls, "LLM agent should have been asked"
    req = fake.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["format"]["type"] == "json_schema"
    errors = list(sw.llm.recent_errors)
    assert any("unit mismatch" in e["error"] for e in errors)
    assert any("unterminated" in e["error"] for e in errors)
    llm_trials = [v for v in sw.kb.ledger.values() if v.get("origin") == "llm"]
    assert llm_trials, "valid LLM proposals must be evaluated"


def test_llm_failures_degrade_gracefully(tmp_path):
    cfg = small_cfg(tmp_path, rounds=2)
    cfg.llm.enabled, cfg.llm.every_n_rounds = True, 1
    sw = Swarm(cfg, llm_client=_FakeClient(fail=True))
    hist = sw.run()
    assert len(hist) == 2 and all(h["evaluated"] > 0 for h in hist)
    assert sw.llm.failures == 2


def test_cli_end_to_end(tmp_path, capsys):
    cfg = small_cfg(tmp_path / "state", rounds=3)
    cfg_path = tmp_path / "cfg.json"
    cfg.save(cfg_path)
    assert main(["run", "--config", str(cfg_path), "--quiet"]) == 0
    assert "report:" in capsys.readouterr().out
    assert main(["library", "--state", cfg.state_dir]) == 0
    out_csv = tmp_path / "targets.csv"
    if json.loads((tmp_path / "state" / "library.json").read_text()):
        assert main(["signals", "--config", str(cfg_path), "--state", cfg.state_dir, "--out", str(out_csv)]) == 0
        assert out_csv.exists()
        assert main(["health", "--config", str(cfg_path), "--state", cfg.state_dir]) in (0, 2)
    assert main(["evaluate", "--config", str(cfg_path), "neg(ts_sum(returns, 5))"]) == 0
    assert main(["init-config"]) == 0
    assert "[search]" in capsys.readouterr().out
    assert main(["library", "--state", str(tmp_path / "nothing_here")]) == 0


def test_bad_config_is_rejected():
    with pytest.raises(ValueError, match="unknown setting"):
        RunConfig.from_dict({"critic": {"min_dsr_typo": 0.5}})


def test_universe_too_small_is_reported(tmp_path):
    cfg = small_cfg(tmp_path)
    cfg.universe.min_price = 1e9
    with pytest.raises(ValueError, match="tradable"):
        Swarm(cfg)


def test_deterministic_given_seed(tmp_path):
    a = Swarm(small_cfg(tmp_path / "a", rounds=2))
    b = Swarm(small_cfg(tmp_path / "b", rounds=2))
    ha, hb = a.run(), b.run()
    strip = lambda h: [{k: v for k, v in r.items() if k != "seconds"} for r in h]  # noqa: E731
    assert strip(ha) == strip(hb)
    assert np.array_equal(sorted(a.kb.ledger), sorted(b.kb.ledger))


def test_release_frees_a_swarm_without_waiting_for_the_garbage_collector(tmp_path):
    import gc
    import weakref

    sw = Swarm(small_cfg(tmp_path, rounds=1))
    sw.run()
    ref_ev = weakref.ref(sw.ctx.evaluator)
    ref_researcher = weakref.ref(sw.researcher)
    gc.disable()
    try:
        sw.release()
        del sw
        assert ref_researcher() is None, "agents must be freed by reference counting alone"
        assert ref_ev() is None, "the sub-expression cache must be freed immediately"
    finally:
        gc.enable()


def test_style_clone_gate_rejects_known_styles(tmp_path):
    cfg = small_cfg(tmp_path, rounds=3)
    cfg.critic.max_style_r2 = 0.0  # every factor explains some variance with styles: all are clones
    sw = Swarm(cfg)
    sw.run()
    assert sw.critic.decisions, "something should have been submitted"
    assert all("style_clone" in d["reasons"] for d in sw.critic.decisions)
    assert sw.kb.active_factors() == []

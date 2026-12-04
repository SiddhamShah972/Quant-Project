import json

import numpy as np
import pytest

from alphaswarm.analytics.backtest import FactorRun, Segments
from alphaswarm.bus import MessageBus, Topics
from alphaswarm.memory import FactorRecord, KnowledgeBase, ResultStore


def test_bus_fifo_wildcards_and_audit_log(tmp_path):
    bus = MessageBus(tmp_path / "log.jsonl")
    seen = []
    bus.subscribe("a.x", lambda m: (seen.append(("exact", m.topic)), bus.publish("b.y", "t", {"v": float("nan")})))
    bus.subscribe("a.*", lambda m: seen.append(("prefix", m.topic)))
    bus.subscribe("*", lambda m: seen.append(("all", m.topic)))
    bus.publish("a.x", "test", {"n": np.float64(1.5), "i": np.int64(3)})
    assert seen == [("exact", "a.x"), ("prefix", "a.x"), ("all", "a.x"), ("all", "b.y")]
    bus.close()
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [m["topic"] for m in lines] == ["a.x", "b.y"]
    assert lines[0]["payload"] == {"n": 1.5, "i": 3}
    assert lines[1]["payload"] == {"v": None}  # strict JSON, no NaN


def test_bus_isolates_failing_agents():
    bus = MessageBus()
    errors, ok = [], []

    def boom(m):
        raise ValueError("kaboom")

    bus.subscribe("t", boom, name="bad_agent")
    bus.subscribe("t", lambda m: ok.append(1))
    bus.subscribe(Topics.AGENT_ERROR, lambda m: errors.append(m.payload))
    bus.publish("t", "x", {})
    assert ok == [1]
    assert errors and errors[0]["handler"] == "bad_agent" and "kaboom" in errors[0]["error"]


def test_bus_detects_message_storms():
    bus = MessageBus(max_messages_per_drain=50)
    bus.subscribe("loop", lambda m: bus.publish("loop", "x", {}))
    with pytest.raises(RuntimeError, match="storm"):
        bus.publish("loop", "x", {})


def test_knowledge_base_roundtrip_and_crash_tolerance(tmp_path):
    kb = KnowledgeBase(tmp_path)
    kb.record_trial({"key": "k1", "expr": "close", "fitness": float("nan")})
    kb.record_validation("k1", "rejected", ["weak_oos"], 0.05)
    kb.add_factor(FactorRecord(expr="neg(close)", key="close", origin="gp", operator="random", round=0,
                               run_id="r", train={"sharpe": 1.0}, validation={"sharpe": float("inf")}, dsr=0.97))
    kb.agent_state["researcher"] = {"x": 1}
    kb.save()
    with open(tmp_path / "ledger.jsonl", "a") as fh:
        fh.write('{"key": "torn')  # simulated crash mid-write
    kb2 = KnowledgeBase(tmp_path)
    assert kb2.seen("k1") and kb2.ledger["k1"]["verdict"] == "rejected"
    assert kb2.n_validation_trials == 1
    assert kb2.library["close"].expr == "neg(close)"
    assert kb2.library["close"].validation["sharpe"] is None
    assert kb2.agent_state["researcher"] == {"x": 1}
    kb2.retire("close", "test")
    assert not kb2.active_factors()


def test_result_store_enforces_information_barrier():
    seg = Segments(train=slice(0, 100), validation=slice(110, 160), test=slice(170, 200))
    store = ResultStore(seg, capacity=2)
    T = 160
    run = FactorRun(np.arange(T, dtype=float), np.zeros(T), np.zeros(T), np.zeros(T), np.ones(T))
    store.put("a", "close", run, fitness=1.0)
    assert len(store.train_view("a").pnl_gross) == 100
    assert len(store.train_pnl("a")) == 100
    assert len(store.sealed("a").pnl_gross) == 160
    store.protect("a")
    store.put("b", "open", run, fitness=5.0)
    store.put("c", "high", run, fitness=3.0)
    assert "a" in store and "b" in store and "c" not in store  # protected survives, worst evicted

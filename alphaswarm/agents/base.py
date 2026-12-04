"""Agent base class, shared run context and the meta-controlled policy."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

import numpy as np

from ..analytics.backtest import Backtester, Segments
from ..bus import Message, MessageBus
from ..config import RunConfig
from ..data.panel import MarketPanel
from ..expr.evaluator import Evaluator
from ..memory import KnowledgeBase, ResultStore

__all__ = ["Policy", "SwarmContext", "Agent"]


@dataclass
class Policy:
    """Search knobs owned by the meta agent and read by the other agents."""

    batch_size: int = 48
    complexity_penalty: float = 0.04
    novelty_penalty: float = 1.0
    submit_threshold: float = 1.0
    max_submissions: int = 3
    immigrant_frac: float = 0.15
    max_depth: int = 5
    llm_share: float = 0.0  # share of the proposal budget given to the LLM researcher

    def as_dict(self) -> dict:
        return asdict(self)

    def update(self, changes: dict) -> None:
        for k, v in changes.items():
            if hasattr(self, k):
                setattr(self, k, type(getattr(self, k))(v))


@dataclass
class SwarmContext:
    cfg: RunConfig
    panel: MarketPanel  # search panel: train + validation only (test rows removed)
    segments: Segments
    universe: np.ndarray
    evaluator: Evaluator
    backtester: Backtester
    store: ResultStore
    kb: KnowledgeBase
    policy: Policy
    run_id: str
    rng: np.random.Generator
    round: int = 0
    # screening stack: training rows only (+ the rows forward returns need). Research
    # agents only ever use training statistics, so this is ~40% less work per hypothesis.
    screen_evaluator: Evaluator | None = None
    screen_backtester: Backtester | None = None
    extras: dict = field(default_factory=dict)


class Agent:
    name = "agent"

    def __init__(self, bus: MessageBus, ctx: SwarmContext):
        self.bus = bus
        self.ctx = ctx
        self.log = logging.getLogger(f"alphaswarm.{self.name}")
        self.rng = np.random.default_rng(ctx.rng.integers(2**63))

    def subscribe(self, topic: str, fn) -> None:
        self.bus.subscribe(topic, fn, name=f"{self.name}.{fn.__name__}")

    def publish(self, topic: str, payload: dict | None = None) -> Message:
        return self.bus.publish(topic, self.name, payload or {})

    # learned state persisted in the knowledge base between runs
    def state(self) -> dict:
        return {}

    def load_state(self, state: dict) -> None:
        pass

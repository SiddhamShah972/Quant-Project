"""In-process publish/subscribe message bus with a durable audit trail.

Agents never call each other directly; they publish typed messages on topics
and react to the topics they subscribe to. This keeps agents independent,
makes every decision traceable (the JSONL log can be replayed or audited by a
risk/compliance reviewer), and means a failing agent cannot take the whole
system down: handler exceptions are caught, logged and re-published on
``agent.error``.

Dispatch is synchronous and FIFO, so runs are fully deterministic for a given
seed. Payloads must be JSON-serialisable; large arrays live in shared stores,
not in messages.
"""

from __future__ import annotations

import json
import logging
import math
import time
import traceback
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

__all__ = ["Message", "MessageBus", "Topics"]


class Topics:
    ROUND_START = "round.start"
    ROUND_COMPLETED = "round.completed"
    HYPOTHESIS_PROPOSED = "hypothesis.proposed"
    EVALUATION_COMPLETED = "evaluation.completed"
    VALIDATION_REQUESTED = "validation.requested"
    FACTOR_ACCEPTED = "factor.accepted"
    FACTOR_REJECTED = "factor.rejected"
    FACTOR_RETIRED = "factor.retired"
    LIBRARY_UPDATED = "library.updated"
    PORTFOLIO_UPDATED = "portfolio.updated"
    POLICY_UPDATE = "meta.policy"
    DATA_REPORT = "data.report"
    AGENT_ERROR = "agent.error"


@dataclass
class Message:
    id: int
    topic: str
    sender: str
    payload: dict
    round: int
    ts: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {"id": self.id, "ts": round(self.ts, 4), "round": self.round, "topic": self.topic,
             "sender": self.sender, "payload": self.payload},
            default=_json_default,
            allow_nan=False,
        )


def _json_default(o: Any):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return {"__array__": list(o.shape)}
    except ImportError:  # pragma: no cover
        pass
    return str(o)


def _sanitise(o):
    """Replace NaN/inf with None so the audit log is strict JSON."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _sanitise(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitise(v) for v in o]
    try:
        import numpy as np

        if isinstance(o, np.floating):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, np.integer):
            return int(o)
    except ImportError:  # pragma: no cover
        pass
    return o


Handler = Callable[[Message], None]


class MessageBus:
    def __init__(self, log_path: str | Path | None = None, max_messages_per_drain: int = 100_000):
        self._subs: dict[str, list[tuple[str, Handler]]] = defaultdict(list)
        self._queue: deque[Message] = deque()
        self._next_id = 1
        self.round = 0
        self.counts: Counter[str] = Counter()
        self.errors: list[dict] = []
        self.max_messages_per_drain = max_messages_per_drain
        self._log_path = Path(log_path) if log_path else None
        self._log_fh = None
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self._log_path, "a", encoding="utf-8")
        self._draining = False

    # ------------------------------------------------------------------
    def subscribe(self, topic: str, handler: Handler, name: str | None = None) -> None:
        """Subscribe to an exact topic, a prefix (``"factor.*"``) or everything (``"*"``)."""
        self._subs[topic].append((name or getattr(handler, "__qualname__", "handler"), handler))

    def publish(self, topic: str, sender: str, payload: dict | None = None) -> Message:
        msg = Message(self._next_id, topic, sender, _sanitise(payload or {}), self.round)
        self._next_id += 1
        self.counts[topic] += 1
        self._queue.append(msg)
        if self._log_fh:
            try:
                self._log_fh.write(msg.to_json() + "\n")
            except (TypeError, ValueError) as exc:  # never let logging kill research
                log.warning("could not serialise message %s: %s", topic, exc)
        if not self._draining:
            self.drain()
        return msg

    def _handlers(self, topic: str):
        out = list(self._subs.get(topic, ()))
        parts = topic.split(".")
        for i in range(len(parts) - 1, 0, -1):
            out.extend(self._subs.get(".".join(parts[:i]) + ".*", ()))
        out.extend(self._subs.get("*", ()))
        return out

    def drain(self) -> int:
        """Deliver queued messages until the system is quiet."""
        if self._draining:
            return 0
        self._draining = True
        delivered = 0
        try:
            while self._queue:
                if delivered >= self.max_messages_per_drain:
                    raise RuntimeError(
                        f"message storm: >{self.max_messages_per_drain} messages in one drain; "
                        "an agent is probably re-publishing in a loop"
                    )
                msg = self._queue.popleft()
                delivered += 1
                for name, handler in self._handlers(msg.topic):
                    try:
                        handler(msg)
                    except Exception as exc:  # isolate faulty agents
                        err = {
                            "handler": name,
                            "topic": msg.topic,
                            "message_id": msg.id,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(limit=6),
                        }
                        self.errors.append(err)
                        log.error("agent handler %s failed on %s: %s", name, msg.topic, exc)
                        if msg.topic != Topics.AGENT_ERROR:
                            self._queue.append(
                                Message(self._next_id, Topics.AGENT_ERROR, "bus",
                                        _sanitise({k: v for k, v in err.items() if k != "traceback"}), self.round)
                            )
                            self._next_id += 1
                            self.counts[Topics.AGENT_ERROR] += 1
        finally:
            self._draining = False
            if self._log_fh:
                self._log_fh.flush()
        return delivered

    def close(self) -> None:
        if self._log_fh:
            self._log_fh.close()
            self._log_fh = None

    def stats(self) -> dict:
        return {"messages": dict(self.counts), "errors": len(self.errors)}

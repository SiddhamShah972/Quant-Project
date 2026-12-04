"""Data feeds for closed-loop operation.

``SourceFeed``
    Reloads the configured source every cycle (a CSV/Parquet file that your
    data pipeline refreshes, Yahoo Finance, ...). This is the live mode.

``ReplayFeed``
    Loads history once and reveals it progressively, ``step`` days per cycle.
    The whole autonomous system (research, deployment, trading, monitoring)
    then runs walk-forward exactly as it would have in real time, and the paper
    track record it produces is genuinely out-of-sample. Use it to evaluate the
    *process*, not just individual strategies.

Both apply an optional rolling look-back window so research always uses the
most recent ``lookback_days`` of data.
"""

from __future__ import annotations

from .config import RunConfig
from .data.panel import MarketPanel

__all__ = ["Feed", "SourceFeed", "ReplayFeed", "make_feed", "FeedExhausted"]


class FeedExhausted(Exception):
    """The replay has revealed all available history."""


class Feed:
    def latest(self) -> MarketPanel:
        raise NotImplementedError

    def advance(self) -> None:
        """Move to the next cycle (no-op for live feeds)."""

    @property
    def exhausted(self) -> bool:
        return False

    def state(self) -> dict:
        return {}

    def load_state(self, state: dict) -> None:
        pass


def _window(panel: MarketPanel, lookback: int) -> MarketPanel:
    if lookback and panel.T > lookback:
        return panel.slice(panel.T - lookback, None)
    return panel


class SourceFeed(Feed):
    def __init__(self, cfg: RunConfig, loader=None):
        from .orchestrator import load_panel

        self.cfg = cfg
        self._load = loader or (lambda: load_panel(cfg.data))

    def latest(self) -> MarketPanel:
        return _window(self._load(), self.cfg.autopilot.lookback_days)


class ReplayFeed(Feed):
    def __init__(self, cfg: RunConfig, history: MarketPanel | None = None):
        from .orchestrator import load_panel

        self.cfg = cfg
        self.history = history if history is not None else load_panel(cfg.data)
        ap = cfg.autopilot
        if ap.replay_start_days >= self.history.T:
            raise ValueError(
                f"replay_start_days ({ap.replay_start_days}) must be smaller than the history ({self.history.T} days)"
            )
        self.cursor = int(ap.replay_start_days)
        self.step = max(1, int(ap.replay_step_days))

    def latest(self) -> MarketPanel:
        if self.cursor > self.history.T:
            raise FeedExhausted()
        return _window(self.history.slice(0, self.cursor), self.cfg.autopilot.lookback_days)

    def advance(self) -> None:
        if self.cursor >= self.history.T:
            self.cursor = self.history.T + 1  # mark exhausted
        else:
            self.cursor = min(self.history.T, self.cursor + self.step)

    @property
    def exhausted(self) -> bool:
        return self.cursor > self.history.T

    def state(self) -> dict:
        return {"cursor": self.cursor, "history_days": self.history.T}

    def load_state(self, state: dict) -> None:
        if "cursor" in state:
            self.cursor = int(state["cursor"])


def make_feed(cfg: RunConfig, history: MarketPanel | None = None, loader=None) -> Feed:
    if cfg.autopilot.replay:
        return ReplayFeed(cfg, history)
    if history is not None:
        return SourceFeed(cfg, loader=lambda: history)
    return SourceFeed(cfg, loader=loader)

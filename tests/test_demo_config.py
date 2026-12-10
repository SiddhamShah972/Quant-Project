"""The public demo (scripts/build_demo.py) must run in the owner's trading style: long-only, weekly."""

from __future__ import annotations

from pathlib import Path

from alphaswarm.config import RunConfig

DEMO = Path(__file__).resolve().parents[1] / "configs" / "demo.toml"


def test_demo_config_is_long_only_weekly_and_valid():
    cfg = RunConfig.load(DEMO).validate()
    assert cfg.portfolio.long_only is True
    assert cfg.backtest.rebalance == "weekly"
    assert cfg.split.embargo >= 1 + 5  # delay + holding days of a weekly book

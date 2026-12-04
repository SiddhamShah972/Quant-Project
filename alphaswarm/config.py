"""Typed run configuration, loadable from TOML or JSON.

Unknown keys raise an error instead of being silently ignored: a typo in a
risk limit should never go unnoticed.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analytics.backtest import BacktestConfig, SplitConfig
from .data.panel import UniverseConfig
from .data.synthetic import SyntheticConfig

__all__ = [
    "DataConfig",
    "SearchConfig",
    "CriticConfig",
    "PortfolioConfig",
    "LLMConfig",
    "RunConfig",
]


@dataclass
class DataConfig:
    source: str = "synthetic"  # synthetic | csv | parquet | yfinance
    path: str | None = None
    sector_map: str | None = None
    tickers: list[str] = field(default_factory=list)
    start: str | None = None
    end: str | None = None
    max_abs_return: float = 0.8
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


@dataclass
class SearchConfig:
    rounds: int = 25
    batch_size: int = 48
    population: int = 120
    max_depth: int = 5
    max_size: int = 15
    windows: list[int] = field(default_factory=lambda: [3, 5, 10, 20, 40, 60])
    min_coverage: float = 0.5
    max_submissions_per_round: int = 3
    submit_threshold: float = 1.0  # minimum train fitness (~net Sharpe) to request validation
    complexity_penalty: float = 0.04
    novelty_penalty: float = 1.0
    workers: int = 1  # backtest threads; >1 only helps on machines with many cores
    seed: int = 7


@dataclass
class CriticConfig:
    min_val_sharpe: float = 0.75  # annualised net Sharpe on validation
    min_dsr: float = 0.90  # deflated Sharpe ratio (probability of real skill)
    dsr_variance: str = "null"  # "null": SR sampling variance 1/T; "empirical": dispersion across trials (stricter)
    max_corr: float = 0.65  # max |corr| of returns with any library factor
    max_cost_drag: float = 0.6  # max share of gross Sharpe lost to costs
    min_decay_ratio: float = 0.25  # validation Sharpe must keep this share of train Sharpe
    min_positive_quarters: float = 0.55  # share of 63-day blocks with positive net P&L
    min_val_days: int = 60
    replace_margin: float = 0.25  # Sharpe improvement needed to replace a correlated factor
    max_library: int = 30


@dataclass
class PortfolioConfig:
    methods: list[str] = field(default_factory=lambda: ["equal", "icir", "mvo"])
    halflives: list[float] = field(default_factory=lambda: [0, 2, 5])
    shrinkage: float = 0.5


@dataclass
class LLMConfig:
    enabled: bool = False
    model: str = "claude-opus-5-5"
    effort: str = "high"
    proposals_per_round: int = 6
    every_n_rounds: int = 2
    max_tokens: int = 16000
    use_fallbacks: bool = True


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    state_dir: str = "runs/default"
    cache_mb: int = 768

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return _build(cls, d, "config")

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".toml":
            import tomllib

            data = tomllib.loads(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _build(cls, d: Any, where: str):
    if not isinstance(d, dict):
        raise ValueError(f"{where}: expected a table/object, got {type(d).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(fields)
    if unknown:
        raise ValueError(f"{where}: unknown setting(s) {sorted(unknown)}; valid: {sorted(fields)}")
    kwargs = {}
    for k, v in d.items():
        f = fields[k]
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        if dataclasses.is_dataclass(default):
            kwargs[k] = _build(type(default), v, f"{where}.{k}")
        elif isinstance(default, tuple) and isinstance(v, list):
            kwargs[k] = tuple(v)
        else:
            kwargs[k] = v
    return cls(**kwargs)

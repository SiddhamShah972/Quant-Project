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
    "RiskConfig",
    "LLMConfig",
    "AutopilotConfig",
    "RealtimeConfig",
    "ComputeConfig",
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
    max_style_r2: float = 1.0  # reject factors whose returns are this much explained by known styles (1.0 = off)


@dataclass
class PortfolioConfig:
    methods: list[str] = field(default_factory=lambda: ["equal", "icir", "mvo"])
    halflives: list[float] = field(default_factory=lambda: [0, 2, 5])
    shrinkage: float = 0.5


@dataclass
class RiskConfig:
    """Risk overlay applied to the deployed book in backtests, the autopilot and real time."""

    target_vol: float = 0.0  # annualised ex-ante volatility target (e.g. 0.10); 0 = keep gross at 1
    max_gross: float = 4.0  # leverage cap when volatility targeting
    beta_neutral: bool = False  # remove exposure to the equal-weighted market
    max_weight: float = 0.0  # per-name cap as a share of gross (e.g. 0.02); 0 = off
    model_window: int = 252  # bars of returns for the statistical risk model
    model_factors: int = 5  # PCA factors
    model_refresh: int = 21  # re-estimate every N bars


@dataclass
class LimitsConfig:
    """Hard pre-trade limits on every order batch (see alphaswarm/pretrade.py). All off by default."""

    max_weight: float = 0.0  # per-name |weight| cap, fraction of capital (0 = off)
    max_gross: float = 0.0  # gross exposure cap (0 = off)
    max_participation: float = 0.0  # max trade per name as a fraction of its average traded value (0 = off)
    max_turnover: float = 0.0  # max sum of |trades| per rebalance (0 = off)
    adv_window: int = 20  # bars in the traded-value average used by max_participation


@dataclass
class AlertsConfig:
    """Notifications for unattended operation (see alphaswarm/alerts.py)."""

    webhook_url: str = ""  # prefer webhook_url_env: the URL is a secret
    webhook_url_env: str = "ALPHASWARM_WEBHOOK_URL"  # environment variable holding the webhook URL
    events: tuple = ("kill_switch", "kill_switch_released", "halted", "promoted", "pruned", "retired", "derisk",
                     "rerisk", "research_failed", "execution_error", "agent_error", "engine_error",
                     "engine_started", "engine_stopped", "limits_binding", "feed_stale", "feed_resumed",
                     "bar_rejected", "incomplete_bar")
    min_interval_seconds: float = 300.0  # per event kind: at most one alert in this many seconds
    timeout_seconds: float = 5.0
    retries: int = 2


@dataclass
class SecurityConfig:
    """Integrity and secure defaults (see alphaswarm/security.py)."""

    signing_key_env: str = "ALPHASWARM_SIGNING_KEY"  # HMAC key for orders and the audit log (>= 32 characters)
    require_signing: bool = False  # refuse to start without a signing key
    audit_log: bool = True  # hash-chained audit.log of orders, P&L rows, deployments and events
    private_state: bool = True  # state directory readable by its owner only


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
class AutopilotConfig:
    """Closed-loop operation: ingest -> monitor -> research -> deploy -> trade -> learn."""

    cycles: int = 0  # cycles per invocation (0 = until the feed is exhausted, or forever when live)
    interval_minutes: float = 0.0  # pause between cycles in live operation
    lookback_days: int = 0  # rolling research window (0 = all history)
    # replay: reveal history progressively to simulate (and test) the whole system walk-forward
    replay: bool = False
    replay_start_days: int = 1000
    replay_step_days: int = 5
    # research scheduling (adaptive)
    research_every: int = 5  # cycles between scheduled research runs
    max_research_every: int = 40  # back-off ceiling when research keeps finding nothing
    research_rounds: int = 8
    bootstrap_rounds: int = 20
    target_library: int = 5  # research early whenever the library is smaller than this
    # monitoring
    health_window: int = 126  # days of recent performance tested against each factor's validated Sharpe
    broken_sharpe: float = -1.0  # retire at once if recent Sharpe is below this AND z < -3 vs expectation
    decay_patience: int = 3  # retire after this many consecutive cycles with z < -2 and negative Sharpe
    # deployment (champion / challenger)
    min_deploy_sharpe: float = 0.5  # challenger's holdout net Sharpe must reach this
    switch_tolerance: float = 0.25  # challenger may trail the champion by at most this to replace it
    # risk
    max_drawdown: float = 0.10  # paper-book drawdown that triggers de-risking and research
    derisk_scale: float = 0.5  # gross exposure multiplier while de-risked
    capital: float = 1_000_000.0


@dataclass
class RealtimeConfig:
    """Event-driven operation: every incoming bar is scored and traded within milliseconds;
    research runs in a background process and hot-swaps the portfolio when it finds better."""

    async_research: bool = True  # research in a separate process (never blocks trading)
    research_every_bars: int = 20
    max_research_every_bars: int = 640  # back-off ceiling when research keeps finding nothing
    monitor_every_bars: int = 5
    rebalance_threshold: float = 0.0  # emit new orders only if turnover vs. the last orders exceeds this
    max_history_bars: int = 0  # bars kept in memory (0 = unlimited)
    research_window_bars: int = 0  # bars given to each research run (0 = autopilot.lookback_days or all)
    replay_start_bars: int = 1000  # replay mode: bars of history before streaming starts
    replay_speed: float = 0.0  # replay mode: bars per second (0 = as fast as possible)
    inbox: str = ""  # directory watched for new bar files (live mode)
    poll_seconds: float = 0.2
    stale_after_seconds: float = 0.0  # inbox mode: alert if no bar arrives for this long (0 = off)
    max_bar_file_mb: float = 64.0  # inbox mode: larger files are rejected unread
    checkpoint_every_bars: int = 1
    live_threads: int = 1  # compute threads for the live decision path (research gets the remaining cores)


@dataclass
class ComputeConfig:
    cpu: str = "auto"  # auto (compiled numba kernels when installed) | numba | numpy
    gpu: str = "auto"  # auto: calibrate and use only if correct and faster | on | off
    gpu_dtype: str = "float32"  # consumer GPUs (e.g. GTX 1650) run float64 at 1/32 speed
    gpu_min_cells: int = 2_000_000  # below dates x assets of this, CPU kernels win on launch overhead
    gpu_min_speedup: float = 1.3
    gpu_min_agreement: float = 0.85  # share of calibration hypotheses whose GPU backtest must match the CPU
    gpu_cache_mb: int = 1024  # GPU memory for cached intermediate results
    gpu_calibration_hypotheses: int = 8


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    autopilot: AutopilotConfig = field(default_factory=AutopilotConfig)
    realtime: RealtimeConfig = field(default_factory=RealtimeConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    state_dir: str = "runs/default"
    cache_mb: int = 512  # sub-expression cache budget per evaluator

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

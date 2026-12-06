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

from .analytics.backtest import BacktestConfig, REBALANCE_HOLDING_DAYS, SplitConfig, rebalance_holding_days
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
    "WalkForwardConfig",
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
    min_long_only_val_sharpe: float = 0.0  # when portfolio.long_only is on, require factor long-only active val SR > 0 (>= if > 0)


@dataclass
class PortfolioConfig:
    methods: list[str] = field(default_factory=lambda: ["equal", "icir", "mvo"])
    halflives: list[float] = field(default_factory=lambda: [0, 2, 5])
    shrinkage: float = 0.5
    long_only: bool = False  # no shorts: hold the most attractive names, fully invested (e.g. an Indian demat account)
    top_fraction: float = 0.3  # long-only: share of the universe held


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
                     "bar_rejected", "incomplete_bar", "reconciliation_break", "reconciliation_ok",
                     "fills_overdue", "fills_rejected", "cost_model_updated", "checkpoint_failed",
                     "orders_failed")
    min_interval_seconds: float = 300.0  # per event kind: at most one alert in this many seconds
    timeout_seconds: float = 5.0
    retries: int = 2


@dataclass
class ExecutionConfig:
    """Execution feedback from your OMS: fills, reconciliation, cost analysis (see alphaswarm/execution.py)."""

    fills_dir: str = ""  # where the OMS drops fill files (default: <state_dir>/fills)
    recon_tolerance: float = 0.05  # |actual - target| summed over names, as a share of capital, that is a break
    recon_patience: int = 3  # consecutive checks before alerting (fills take time to arrive)
    learn_costs: bool = False  # use the measured trading cost in research and the paper book
    min_fills: int = 50  # fills needed before a measured cost is used
    prior_fills: int = 200  # weight of the configured cost, in fills, when blending with the measured one
    max_cost_multiple: float = 5.0  # the learned cost stays within [configured / m, configured * m]
    simulate_fills_bps: float = -1.0  # >= 0: a simulated broker fills every order at this slippage (demo, tests)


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
    sync_seconds: float = 2.0  # per-bar state is flushed to disk at most this often (fsync is slow on Windows)
    live_threads: int = 1  # compute threads for the live decision path (research gets the remaining cores)


@dataclass
class WalkForwardConfig:
    """Sequential out-of-sample walk-forward evaluation (see alphaswarm/walkforward.py)."""

    window_days: int = 252  # trading sessions per sequential out-of-sample test window (~1 year)
    min_train_days: int = 750  # minimum sessions before the first test window (~3 years)
    step_days: int = 0  # sessions between window starts (0 = non-overlapping, equal to window_days)
    lookback_days: int = 0  # rolling research window in sessions (0 = expanding from start of history)
    min_window_days: int = 60  # minimum sessions required to keep a trailing final window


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
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    autopilot: AutopilotConfig = field(default_factory=AutopilotConfig)
    realtime: RealtimeConfig = field(default_factory=RealtimeConfig)
    walkforward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    state_dir: str = "runs/default"
    cache_mb: int = 512  # sub-expression cache budget per evaluator

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        cfg = _build(cls, d, "config")
        cfg.validate()
        return cfg

    def validate(self) -> "RunConfig":
        """Reject settings that cannot be meant (negative costs, empty method lists, ...), all at once."""
        problems = _problems(self)
        if problems:
            raise ValueError("invalid configuration:\n  " + "\n  ".join(problems))
        return self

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


def _problems(c: "RunConfig") -> list[str]:
    out: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            out.append(msg)

    def one_of(value, name: str, allowed) -> None:
        need(value in allowed, f"{name} = {value!r}: must be one of {sorted(allowed)}")

    def at_least(value, name: str, lo) -> None:
        need(isinstance(value, (int, float)) and not isinstance(value, bool) and value >= lo,
             f"{name} = {value!r}: must be a number >= {lo}")

    def between(value, name: str, lo, hi) -> None:
        need(isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi,
             f"{name} = {value!r}: must be between {lo} and {hi}")

    one_of(c.data.source, "data.source", {"synthetic", "csv", "parquet", "yfinance"})
    at_least(c.data.max_abs_return, "data.max_abs_return", 1e-9)
    b = c.backtest
    at_least(b.delay, "backtest.delay", 0)
    for name in ("cost_bps", "borrow_bps", "impact_coef", "aum"):
        at_least(getattr(b, name), f"backtest.{name}", 0)
    at_least(b.min_assets, "backtest.min_assets", 2)
    at_least(b.bars_per_year, "backtest.bars_per_year", 1)
    one_of(b.neutralize, "backtest.neutralize", {"none", "market", "sector"})
    one_of(b.rebalance, "backtest.rebalance", set(REBALANCE_HOLDING_DAYS))
    at_least(c.split.embargo, "split.embargo", 0)
    if b.rebalance in REBALANCE_HOLDING_DAYS and isinstance(b.delay, (int, float)) and not isinstance(b.delay, bool):
        hold = rebalance_holding_days(b.rebalance)
        need(
            isinstance(c.split.embargo, (int, float)) and not isinstance(c.split.embargo, bool)
            and c.split.embargo >= b.delay + hold,
            f"split.embargo = {c.split.embargo!r}: must be >= backtest.delay ({b.delay}) + holding period "
            f"({hold} sessions for rebalance={b.rebalance!r})",
        )
    u = c.universe
    for name in ("min_price", "min_dollar_volume", "top_n", "min_history"):
        at_least(getattr(u, name), f"universe.{name}", 0)
    at_least(u.adv_window, "universe.adv_window", 1)
    se = c.search
    at_least(se.rounds, "search.rounds", 0)
    for name in ("batch_size", "population", "max_depth", "max_size", "workers", "max_submissions_per_round"):
        at_least(getattr(se, name), f"search.{name}", 1)
    need(bool(se.windows) and all(isinstance(w, int) and 1 <= w <= 252 for w in se.windows),
         f"search.windows = {se.windows!r}: needs integers between 1 and 252")
    between(se.min_coverage, "search.min_coverage", 0, 1)
    cr = c.critic
    between(cr.max_corr, "critic.max_corr", 0, 1)
    between(cr.max_style_r2, "critic.max_style_r2", 0, 1)
    between(cr.min_dsr, "critic.min_dsr", 0, 1)
    at_least(cr.min_val_days, "critic.min_val_days", 1)
    at_least(cr.max_library, "critic.max_library", 1)
    at_least(cr.min_long_only_val_sharpe, "critic.min_long_only_val_sharpe", 0)
    one_of(cr.dsr_variance, "critic.dsr_variance", {"null", "empirical"})
    pf = c.portfolio
    need(bool(pf.methods) and set(pf.methods) <= {"equal", "icir", "mvo"},
         f"portfolio.methods = {pf.methods!r}: needs one or more of equal, icir, mvo")
    need(bool(pf.halflives) and all(isinstance(h, (int, float)) and h >= 0 for h in pf.halflives),
         f"portfolio.halflives = {pf.halflives!r}: needs one or more numbers >= 0")
    between(pf.shrinkage, "portfolio.shrinkage", 0, 1)
    r = c.risk
    at_least(r.target_vol, "risk.target_vol", 0)
    at_least(r.max_gross, "risk.max_gross", 1e-9)
    between(r.max_weight, "risk.max_weight", 0, 1)
    at_least(r.model_factors, "risk.model_factors", 1)
    at_least(r.model_refresh, "risk.model_refresh", 1)
    need(isinstance(r.model_window, int) and r.model_window > max(r.model_factors, 1),
         f"risk.model_window = {r.model_window!r}: must exceed risk.model_factors")
    for name in ("max_weight", "max_gross", "max_participation", "max_turnover"):
        at_least(getattr(c.limits, name), f"limits.{name}", 0)
    at_least(c.limits.adv_window, "limits.adv_window", 1)
    a = c.autopilot
    for name in ("cycles", "interval_minutes", "lookback_days", "research_rounds", "bootstrap_rounds",
                 "target_library"):
        at_least(getattr(a, name), f"autopilot.{name}", 0)
    for name in ("replay_start_days", "replay_step_days", "research_every", "decay_patience"):
        at_least(getattr(a, name), f"autopilot.{name}", 1)
    need(a.max_research_every >= a.research_every, "autopilot.max_research_every must be >= research_every")
    at_least(a.health_window, "autopilot.health_window", 2)
    between(a.max_drawdown, "autopilot.max_drawdown", 1e-9, 1)
    between(a.derisk_scale, "autopilot.derisk_scale", 0, 1)
    at_least(a.capital, "autopilot.capital", 1e-9)
    rt = c.realtime
    for name in ("research_every_bars", "max_research_every_bars", "monitor_every_bars", "replay_start_bars",
                 "checkpoint_every_bars", "live_threads"):
        at_least(getattr(rt, name), f"realtime.{name}", 1)
    for name in ("rebalance_threshold", "max_history_bars", "research_window_bars", "replay_speed",
                 "stale_after_seconds"):
        at_least(getattr(rt, name), f"realtime.{name}", 0)
    at_least(rt.poll_seconds, "realtime.poll_seconds", 1e-3)
    at_least(rt.max_bar_file_mb, "realtime.max_bar_file_mb", 1e-3)
    wf = c.walkforward
    at_least(wf.window_days, "walkforward.window_days", 60)
    at_least(wf.min_train_days, "walkforward.min_train_days", 200)
    at_least(wf.step_days, "walkforward.step_days", 0)
    at_least(wf.lookback_days, "walkforward.lookback_days", 0)
    at_least(wf.min_window_days, "walkforward.min_window_days", 20)
    need(wf.min_window_days <= wf.window_days, "walkforward.min_window_days must be <= walkforward.window_days")
    al = c.alerts
    at_least(al.min_interval_seconds, "alerts.min_interval_seconds", 0)
    at_least(al.timeout_seconds, "alerts.timeout_seconds", 1e-3)
    at_least(al.retries, "alerts.retries", 0)
    need(all(isinstance(e, str) for e in al.events), "alerts.events must be a list of event names")
    cp = c.compute
    one_of(cp.cpu, "compute.cpu", {"auto", "numba", "numpy"})
    one_of(cp.gpu, "compute.gpu", {"auto", "on", "off"})
    one_of(cp.gpu_dtype, "compute.gpu_dtype", {"float32", "float64"})
    ex = c.execution
    at_least(ex.recon_tolerance, "execution.recon_tolerance", 0)
    at_least(ex.recon_patience, "execution.recon_patience", 1)
    at_least(ex.min_fills, "execution.min_fills", 1)
    at_least(ex.prior_fills, "execution.prior_fills", 0)
    at_least(ex.max_cost_multiple, "execution.max_cost_multiple", 1)
    at_least(ex.simulate_fills_bps, "execution.simulate_fills_bps", -1)
    at_least(c.llm.every_n_rounds, "llm.every_n_rounds", 1)
    at_least(c.llm.proposals_per_round, "llm.proposals_per_round", 0)
    return out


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

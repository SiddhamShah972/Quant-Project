"""AlphaSwarm: a self-improving multi-agent system for systematic alpha research.

Research agents (research, LLM research, evaluation, critic, portfolio, meta)
discover equity factors, test them out-of-sample with multiple-testing control
and combine survivors into a tradable portfolio. Operational agents (data,
monitor, research director, deployment, execution) close the loop: ingest new
data, retire decaying factors, decide when to research, deploy only portfolios
that beat the incumbent, generate orders and paper-trade them, and feed the
live results back into research.
"""

from .autopilot import Autopilot
from .config import RunConfig
from .data.loaders import from_long_frame, load_table, load_yfinance
from .data.panel import MarketPanel, UniverseConfig
from .data.synthetic import SyntheticConfig, generate_market
from .orchestrator import Swarm, load_panel

__all__ = [
    "Autopilot",
    "RunConfig",
    "Swarm",
    "MarketPanel",
    "UniverseConfig",
    "SyntheticConfig",
    "generate_market",
    "load_panel",
    "load_table",
    "load_yfinance",
    "from_long_frame",
]

__version__ = "0.1.0"

"""AlphaSwarm: a self-improving multi-agent system for systematic alpha research.

Agents (research, LLM research, evaluation, critic, portfolio, meta) cooperate
over a message bus to discover equity factors, test them out-of-sample with
multiple-testing control, combine survivors into a tradable portfolio, and
adapt their own search policy from the results.
"""

from .config import RunConfig
from .data.loaders import from_long_frame, load_table, load_yfinance
from .data.panel import MarketPanel, UniverseConfig
from .data.synthetic import SyntheticConfig, generate_market
from .orchestrator import Swarm, load_panel

__all__ = [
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

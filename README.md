# AlphaSwarm

**A self-improving multi-agent system for systematic equity alpha research, with false-discovery control built in.**

Quant teams spend most of their research time on one loop: come up with a signal idea, backtest it, check whether it is real, and combine the survivors into a book. The loop is slow, and its most expensive failure is quiet: *backtest overfitting*. Search through enough ideas and some will look great by pure luck. They then lose money live.

AlphaSwarm automates that loop with a team of cooperating agents and puts the statistical safeguards inside the loop itself, so research throughput goes up without the false-discovery rate going up with it.

* On a synthetic market with **planted** alphas it finds them, and its portfolio holds up on data it never saw.
* On a market of **pure noise** it accepts **nothing**, even after testing hundreds of hypotheses (see [Validation](#validation)).

---

## How it works

```mermaid
flowchart LR
    O[Orchestrator] -- round.start --> R[Research agent<br/>genetic search]
    O -- round.start --> L[LLM research agent<br/>Claude, optional]
    R -- hypothesis.proposed --> E[Evaluation agent]
    L -- hypothesis.proposed --> E
    E -- "evaluation.completed<br/>(training stats only)" --> R
    R -- validation.requested --> C[Critic agent<br/>risk and statistics]
    C -- "factor.accepted / factor.rejected + reasons" --> R
    C -- library.updated --> P[Portfolio agent]
    P -- portfolio.updated --> M
    M[Meta agent<br/>watches every message] -- meta.policy --> R
    E & C & P & R -. read/write .- KB[(Knowledge base<br/>library, trial ledger,<br/>learned policy)]
```

All agents talk only through a publish/subscribe **message bus**. Every message is written to a strict-JSON audit log (`messages.jsonl`), so any decision can be traced and replayed.

| Agent | Role | Learns / adapts |
|---|---|---|
| **Research** | Evolves factor expressions (mutation, crossover, wrapping, combination with library factors) | Thompson-sampling bandit over its search operators; priors over operators, fields and windows; reacts to critic reasons (e.g. `cost_drag` leads to more smoothing and longer windows) |
| **LLM research** *(optional)* | Asks Claude for economically motivated factors, given the grammar, the library, recent rejections and its own past syntax errors | Self-corrects from parse and unit errors; its share of the proposal budget follows its measured hit rate |
| **Evaluation** | Vectorised backtest of every hypothesis on the **training** period: net Sharpe after costs, IC, turnover, novelty vs. the library | Fitness uses the meta agent's current complexity and novelty penalties |
| **Critic** | The only agent that sees **validation** data. Accepts or rejects with machine-readable reasons | Its bar rises automatically with the number of validation trials (Deflated Sharpe Ratio) |
| **Portfolio** | Combines the library (equal / ICIR / shrunk mean-variance) with turnover smoothing; picks the configuration on validation | Refits whenever the library changes |
| **Meta** | Watches all traffic and re-tunes the swarm with a logged rationale: explore on stagnation, simplify on overfitting, push novelty on redundancy | Policy persists across runs |

### Self-improvement, concretely

1. **Within a run.** Operators that produce better children get chosen more often (discounted Beta-Bernoulli bandit). Primitives found in strong factors are up-weighted, and those in rejected factors are down-weighted. The meta agent changes search pressure from what the critic reports.
2. **Across runs.** The knowledge base keeps the factor library, every hypothesis ever tested, validation statistics and all learned agent state. A second run on the same state directory starts with the learned priors and policy, never re-tests an old idea, and re-validates the library against the current data. Factors that no longer hold are retired.
3. **Library curation.** A new factor that is highly correlated with an existing one replaces it only if it is clearly better on validation. Otherwise it is rejected as `redundant`.

---

## Reliability: why the numbers can be trusted

| Safeguard | What it prevents |
|---|---|
| **Three-way time split with embargo.** The test segment is *physically removed* from the data the swarm sees, and is evaluated once at the end. | Tuning on the test set |
| **Information barrier.** Research agents only receive training statistics. Validation results stay in a sealed store that only the critic reads (enforced by tests). | The search silently optimising on validation |
| **Deflated Sharpe Ratio** with the number of *effective* trials across **all runs** (trial ledger) | "Best of N" luck passing as skill |
| **Validation rationing.** At most a few submissions per round, and redundant candidates are filtered out before they spend a trial. | Burning statistical power |
| Overfit diagnostics: sign flip, decay vs. training, unstable P&L, cost drag | Fragile or untradable signals |
| **No-lookahead property test.** 150 random expressions are recomputed with the future replaced by garbage, and the past must be bit-for-bit identical. | Look-ahead bias |
| Point-in-time universe (price, liquidity and history filters use data up to *t* only) | Survivorship and liquidity bias inside the backtest |
| Execution delay (default: trade at the next close) and transaction costs on every unit traded | Untradable paper alpha |
| Holdout-view counter, with a warning in the report when the test set has been looked at more than once | Quiet repeated peeking |
| Crash-safe state (atomic writes, tolerant ledger reader), fault-isolated agents (a failing agent publishes `agent.error` and the swarm continues), message-storm guard | Lost work, cascading failures |
| Strict config validation (unknown keys are errors), deterministic runs for a given seed | Silent misconfiguration, irreproducible results |

---

## Quick start

```bash
pip install -e ".[dev]"          # numpy + pandas; extras: [llm] [yahoo] [parquet]
pytest                           # 59 tests, ~25 s

# 1) Demo on a synthetic market with planted alphas
alphaswarm run --state runs/demo --rounds 25
#    then open runs/demo/report.md

# 2) Your data (CSV or Parquet, long format, see below)
alphaswarm run --data prices.parquet --sectors sectors.csv --state runs/us_equities --rounds 40

# 3) Daily production use
alphaswarm health  --data prices.parquet --state runs/us_equities        # exit code 2 if a factor broke
alphaswarm signals --data prices.parquet --state runs/us_equities \
                   --capital 10000000 --out targets.csv                  # target weights, $ and shares

# Utilities
alphaswarm library  --state runs/us_equities
alphaswarm evaluate --data prices.parquet "cs_rank(neg(ts_sum(returns, 5)))"
alphaswarm init-config > my_config.toml && alphaswarm run --config my_config.toml
```

### Data format

One row per `(date, ticker)`. Column names are case-insensitive, and common aliases are recognised (`symbol`, `permno`, `Adj Close`, ...).

| Column | Required | Notes |
|---|---|---|
| `date`, `ticker` | yes | |
| `close` | yes | Must be split- and dividend-adjusted, or supply `adj_close` and OHLC/volume are adjusted for you |
| `open, high, low, volume, vwap` | no | Volume enables liquidity filters |
| `sector` | no | Enables sector-neutral portfolios (or pass `--sectors map.csv`) |
| *anything numeric* | no | Becomes a field the agents can use (fundamentals, estimates, sentiment). It **must be point-in-time** (stamped when it became known). |

Loading cleans the data and records a quality report: duplicates, non-positive prices, inconsistent OHLC, extreme returns and unparseable dates. `load_yfinance()` is available for quick experiments (`pip install yfinance`), but Yahoo data is survivorship-biased. Use vendor data for real decisions.

### Production workflow

```text
nightly   update data -> alphaswarm health (alert on exit 2) -> alphaswarm signals -> OMS / risk checks
weekly    alphaswarm run --state <same dir>   # library re-validated, learned policy reused, trials counted honestly
```

---

## The factor language

Expressions are small trees, e.g. `neg(ts_decay(returns, 5))`. A higher value means buy, but the direction is learned, so a factor and its negation are the same hypothesis.

| Kind | Operators |
|---|---|
| Element-wise | `add sub mul div neg abs sign slog` |
| Time series (trailing window `d`) | `ts_delay ts_delta ts_sum ts_mean ts_decay ts_std ts_zscore ts_rank ts_min ts_max ts_corr` |
| Cross-sectional (within the tradable universe) | `cs_rank cs_zscore cs_demean grp_demean` |

Before anything is computed, the engine applies:

* **Unit checking**, so it never adds a price to a volume.
* **Canonicalisation**: `cs_rank(slog(x))` becomes `cs_rank(x)`, `neg` is pulled outward, commutative arguments are sorted, and so on.
* **Ledger lookup**, so duplicates cost nothing.

All operators are vectorised O(T·N) or O(T·N·log d), NaN-aware and verified against pandas reference implementations. Sub-expressions are cached (LRU, byte budget).

---

## Validation

Measured on this repository's synthetic markets (300 stocks, 2,000 days, 5 bps costs, one-day execution delay, sector-neutral). The test segment was never seen during research.

**Planted alphas.** Out of four planted signals, the swarm recovered the 5-day reversal (rank correlation about 0.9 with the true signal) and a low-volatility proxy, and built a portfolio whose holdout Sharpe stays close to its validation Sharpe. The two it missed, the high-turnover volume signal and the weak momentum signal, are too weak after costs and multiple-testing deflation. Exact numbers from your own run are in `runs/demo/report.md`.

**Pure noise (`alpha_scale = 0`).** The swarm tested about 720 hypotheses and sent the 9 best on training data to the critic. All 9 failed out of sample and **0 were accepted**. The integration tests repeat this check on every `pytest` run.

Throughput is about 15 hypotheses per second on a 2,000 × 300 panel on a 4-vCPU machine, single-threaded. Cost grows linearly with dates × assets.

---

## Optional: Claude as a research agent

```bash
pip install -e ".[llm]"
ant auth login            # or: export ANTHROPIC_API_KEY=...
alphaswarm run --llm --state runs/demo_llm
```

The LLM agent uses `claude-opus-5-5` with structured JSON output, so responses always parse. **Server-side refusal fallbacks are switched on by default**: if the model declines a request, the API retries it on a fallback model. Set `llm.use_fallbacks = false` to turn this off. Settings live under `[llm]` (`model`, `effort`, `proposals_per_round`, `every_n_rounds`).

Its proposals go through exactly the same evaluation and critic gates as the genetic agent's. The meta agent sizes its budget by its hit rate, so it has to earn its place. API failures are logged and the round continues without it. Each call is billed at standard API rates; `every_n_rounds` controls how often it is called.

---

## Configuration

`alphaswarm init-config` prints every setting with its default. The most important ones:

| Setting | Default | Meaning |
|---|---|---|
| `split.train / validation / embargo` | 0.5 / 0.3 / 10 | Time split; the remainder is the holdout |
| `backtest.delay` | 1 | Days between signal and execution |
| `backtest.cost_bps` | 5 | One-way cost per unit traded (commission + spread + impact) |
| `backtest.neutralize` | sector | `none`, `market` or `sector` |
| `universe.min_price / min_dollar_volume / top_n` | 1 / 0 / 0 | Point-in-time tradability filters |
| `critic.min_val_sharpe / min_dsr / max_corr` | 0.75 / 0.90 / 0.65 | Acceptance bar |
| `critic.dsr_variance` | null | `empirical` gives a stricter deflation |
| `search.rounds / batch_size / max_depth` | 25 / 48 / 5 | Search budget |

---

## Project layout

```text
alphaswarm/
  bus.py               message bus + audit log
  memory.py            knowledge base (persistent) and sealed result store
  orchestrator.py      wiring, rounds, one-time holdout evaluation
  agents/              researcher, llm_researcher, evaluator, critic, portfolio, meta
  expr/                factor language: parser, canonical form, operators, cached evaluator, grammar
  analytics/           backtester, metrics (PSR/DSR), portfolio construction
  data/                panel, cleaning, point-in-time universe, loaders, synthetic market
  live.py              daily targets and factor health
  report.py, cli.py
tests/                 operators vs pandas, no-lookahead, bus/memory, loaders, end-to-end swarm
```

## Limitations

* Daily close-to-close backtests with a flat cost model. Large books need a market-impact model, capacity limits and borrow costs for shorts.
* Delisting returns are not modelled, and sector membership is taken as static.
* The point-in-time correctness of extra data columns is the data provider's responsibility.
* Statistical acceptance controls false discoveries. It does not guarantee future performance: alpha decays, so monitor with `alphaswarm health`.

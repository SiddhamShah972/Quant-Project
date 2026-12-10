# AlphaSwarm

**An autonomous, self-improving multi-agent system for systematic equity alpha. It runs research, deployment, trading and monitoring as one closed loop, with false-discovery control built in.**

Quant teams run the same loop again and again:

1. come up with signal ideas;
2. backtest them;
3. decide which are real;
4. build a book;
5. trade it;
6. watch for decay;
7. go back to research.

Each hand-off is manual and slow. The most expensive failure is quiet: *backtest overfitting*. Search enough ideas and some will look great by luck, then lose money live.

AlphaSwarm automates the whole cycle with eleven cooperating agents and puts the statistical safeguards inside the loop:

* **Research swarm.** Generates and evolves hypotheses, tests them out-of-sample with multiple-testing control, and combines the survivors into a portfolio.
* **Autopilot.** Ingests new data every cycle and retires factors that decay in live trading. It decides on its own when to research, deploys a new portfolio only if it beats the incumbent, writes orders, paper-trades them, and feeds what it learns back into research.
* **Real-time engine.** Scores and trades every incoming bar in about 11 ms (bar in to orders out, 18-factor portfolio, 300 stocks), while research runs in a background process and hot-swaps better portfolios in without ever blocking a decision.
* **Risk and capacity.** An optional risk overlay (statistical risk model, beta neutrality, position caps, volatility target) is applied identically in backtests, the autopilot and real time. Every report says how much capital the book can take before market impact halves its Sharpe, how much of its return is just known styles, and how fast its edge decays.
* **Fast compute.** Compiled multicore kernels make research 3.7 to 5.5x faster than NumPy. An optional GPU backend switches on only after it proves itself correct and faster on your machine.

**Demo:** [siddhamshah972.github.io/Quant-Project/demo](https://siddhamshah972.github.io/Quant-Project/demo/) shows a full run (research, critic, portfolio, live paper trading) on synthetic data, next to the honest results on real NSE data. Rebuild it with `python scripts/build_demo.py`.

[![AlphaSwarm demo page](docs/demo/preview.png)](https://siddhamshah972.github.io/Quant-Project/demo/)

**See it working:** open [`docs/how_it_works.html`](docs/how_it_works.html) in a browser for an animated map of the whole machine, the two speeds, the safeguards and the results. To watch a running engine, `alphaswarm dashboard --state <dir>` serves a live dashboard (equity curve, latency, positions, factor library, agent events).

On synthetic markets with planted alphas the loop finds them and trades them profitably, entirely on data it had never seen. On pure noise it **never deploys anything** (see [Validation](#validation)).

---

## The closed loop

```mermaid
flowchart LR
    subgraph cycle["One autopilot cycle (pipeline bus)"]
      D[Data agent<br/>ingest, sanity-check] -- data.updated --> M[Monitor agent<br/>factor health, live risk]
      M -- monitor.report --> RD[Research director<br/>research now?]
      RD -- research.completed / skipped --> DP[Deployment agent<br/>champion vs challenger]
      DP -- deployment.ready --> X[Execution agent<br/>orders, paper P&L]
    end
    RD == runs ==> S[[Research swarm]]
    X -- track record --> M
    M -- retired factors --> S
    S -- learned priors, seeds, policy --> KB[(Knowledge base)]
    KB --> S
```

| Stage | What happens automatically |
|---|---|
| **Ingest** | Load the latest data: a CSV/Parquet file your pipeline refreshes, Yahoo, or a *replay* that reveals history day by day. A half-delivered latest bar is dropped rather than traded, and stale data skips the cycle. |
| **Monitor** | Every library factor is tested statistically: is its performance over the recent window, and over the whole period since it was accepted, *significantly* below a haircut of its validated Sharpe? Broken factors are retired immediately; decaying ones after a patience period. Drawdowns in the paper book trigger de-risking (half exposure) until they recover. |
| **Decide** | Research runs when it is needed: bootstrap, a factor retired, a risk breach, a thin library, or on an adaptive schedule that backs off when research keeps finding nothing. |
| **Research** | The research swarm (below) runs on a rolling window. It resumes from the best hypotheses of earlier runs and learns from retirements: building blocks of factors that failed live are down-weighted. |
| **Deploy** | Champion/challenger: the new portfolio replaces the live one only if its holdout Sharpe clears a minimum and is not worse than the champion's. The champion is scored only on data after it was deployed. A champion that lost factors is pruned; if nothing is left, the book goes flat. |
| **Trade** | Target weights, dollar values and share counts go to `outbox/latest_targets.csv` with a JSON manifest. Each position is valued on later prices only, building a **fully out-of-sample paper track record** (`track_record.csv`). |
| **Learn** | The track record drives risk control and research triggers. Research outcomes drive the research cadence. Everything persists, so every cycle starts from what the previous ones learned. |

## Real time

```text
fast path, every bar (timed):   bar -> validate -> history -> book P&L -> score portfolio -> orders
after the orders are out:       collect finished research -> monitor factors and risk -> schedule research
background process:             research swarm on a snapshot -> challenger -> champion/challenger swap
```

| Step (300 stocks, 4-core machine) | Measured |
|---|---|
| Score one bar (3-factor portfolio, `alphaswarm bench`) | 0.6 ms |
| Bar in to orders out, median / p99 / worst (18-factor portfolio, research every 20 bars) | 10.8 ms / 22.5 ms / 25 ms |
| Housekeeping after the orders are out (checkpoint, monitoring) | about 3 ms |
| Background research run | seconds to a minute, never on the decision path |

* **Constant time per bar.** Every factor's look-back is computed in advance from its expression, so the scorer only reads a short trailing window, and each sub-expression is computed only on the rows the latest value depends on (a rank at the top of a factor needs one row, a 20-bar mean under it 20). Its output is identical to a full-history backtest (tested, including turnover smoothing, top-N liquidity universes and the risk overlay).
* **No cold first bar.** A newly installed portfolio is scored once in a dry run, so the first live bar after a start or a hot-swap is as fast as the rest.
* **Research never blocks trading.** It runs in a separate process that reads the knowledge base and returns what it found; the trading process merges it and stays the only writer. A research crash is logged and the next bar trades as usual. The live path is pinned to one core so research cannot slow it down.
* **Bar sources:** `ReplayStream` (history at any pace), `DirectoryStream` (an inbox folder; one file per bar from a vendor job or a broker websocket bridge), `QueueStream` (push bars from Python). Minute bars work too: set `backtest.bars_per_year = 98280`.
* **A bad feed cannot stall the book silently.** An inbox file that is still unreadable after a few seconds, so not just half-written (no timestamp, no `close` column, garbage), is moved to `inbox/rejected/` with an alert, and the bars behind it trade as usual. If no bar arrives for `realtime.stale_after_seconds`, the engine raises `feed_stale`, then `feed_resumed` when bars return.
* **Outputs:** `outbox/latest_targets.csv` and `latest_orders.json` on every rebalance, a forward-only `track_record.csv`, and `realtime_report.md` with latency percentiles.

## Risk, costs and capacity

Set any of `risk.target_vol`, `risk.beta_neutral` or `risk.max_weight` and the portfolio agent attaches a risk overlay to every portfolio it builds. The same code runs in the holdout backtest, the autopilot's paper book and the real-time engine, so what was validated is what trades.

| Piece | What it does |
|---|---|
| Statistical risk model | Rolling PCA on the last `model_window` bars of returns (factors, factor covariance, specific risk, market beta), re-estimated every `model_refresh` bars on a fixed schedule, using past data only |
| Beta neutrality | Projects the book onto zero net exposure and zero beta to the equal-weighted market |
| Position caps | Caps each name at `max_weight` of gross; names at the cap are pinned and the rest re-neutralised, so caps and neutrality hold together |
| Volatility target | Scales gross so ex-ante volatility is `target_vol`, never above `max_gross` |
| Market impact | Square-root law: trading a fraction `p` of a name's 20-day traded value costs `impact_coef × daily vol × sqrt(p)` on top of the fixed cost. Charged in backtests when `backtest.aum > 0` |
| Borrow fees | `backtest.borrow_bps` a year on the short side, charged for every bar a short is held, in research backtests, the capacity curve and both paper books |
| Capacity curve | Re-prices the book's actual trades at $1 M to $2.5 B and reports the AUM at which its holdout Sharpe halves |
| Style attribution | Regresses returns on market, size, 12-1 momentum, short-term reversal and low-volatility portfolios built from the same data. Reports exposures, R² and residual alpha with a Newey-West t-statistic, for every factor and the book. `critic.max_style_r2` can reject factors that are mostly a known style |
| Alpha decay | Rank IC of each factor against returns 1 to 20 bars ahead, and its half-life: how fast the edge fades and how fast you must trade |

All of it appears in the research report under *Capacity*, *Style exposure and residual alpha* and *Alpha decay*.

## Execution feedback: fills, reconciliation, real costs

Orders leave as files; the fills come back the same way. Your OMS or broker bridge drops one CSV per batch of executions into `<state>/fills/`:

```text
ticker,shares,price,commission,as_of
AAPL,120,189.42,0.60,2026-12-04
MSFT,-80,412.10,0.40,2026-12-04
```

`shares` is signed (+ buy, - sell); `side` + `quantity` also works. `as_of` is copied from the order manifest being filled.

* **Reconciliation.** Actual positions, the sum of all fills, are compared with the targets of the latest orders once the OMS has reported on them. A gap above `execution.recon_tolerance` of capital for `recon_patience` checks raises `reconciliation_break`. Orders left without fills that long raise `fills_overdue`. Both are alerted.
* **Transaction-cost analysis.** Each fill's slippage against the decision price, plus commission, gives the real cost per unit traded, shown next to the cost the backtests assume.
* **A cost model that learns.** With `--learn-costs` (`execution.learn_costs`), the measured cost replaces `backtest.cost_bps` for research and the paper book. It is blended with the configured cost and bounded by it. If trading turns out dearer than assumed, research turns toward factors that survive the real cost.
* **Safe by default.** Fill files are validated like bar files: bad rows are dropped and counted, unreadable files go to `fills/rejected/`, and every file's hash goes into the audit log.

To see the whole loop without a broker, add `--simulate-fills 8`: a simulated broker fills every order with 8 bps of slippage.

```bash
alphaswarm realtime --replay --replay-start 1500 --speed 20 --simulate-fills 8 --learn-costs
```

## Pre-trade controls

The model proposes target weights; the pre-trade controls decide what is sent. They run on the orders themselves, after the risk overlay, in both the real-time engine and the autopilot.

```bash
alphaswarm halt   --state runs/realtime --reason "desk review"   # next bar: send orders that close every position
alphaswarm halt   --state runs/realtime --freeze                   # next bar: send nothing, keep what is held
alphaswarm resume --state runs/realtime
```

* **Kill switch.** `halt` writes a `KILL` file into the state directory, which any operator, script or monitoring system can create. The engine checks for it on every bar. Research and monitoring carry on, so the book can restart straight away. An unreadable `KILL` file still halts. The switch shows in `alphaswarm status`, on the dashboard, in the report and in the event log.
* **Hard limits** (`[limits]`, all off by default):
  * `max_weight`: per-name position cap;
  * `max_gross`: gross exposure cap;
  * `max_participation`: largest trade as a fraction of the name's 20-bar average traded value. A name with unknown liquidity is not traded;
  * `max_turnover`: cap on the trades in one rebalance.

  A binding limit moves the book part of the way to the target, never past it, and the book gets there over the next rebalances. Each order manifest records which limits bound.
* **The paper book holds what was sent.** The track record therefore includes the cost of the limits, and of trades skipped by `realtime.rebalance_threshold`.

## Alerts

An unattended system has to tell someone when something important happens. Put the webhook URL of a Slack, Microsoft Teams, Mattermost or Discord channel (or any endpoint that accepts JSON) in an environment variable, then check it:

```bash
export ALPHASWARM_WEBHOOK_URL=https://hooks.slack.com/services/...
alphaswarm alert-test
```

Both engines then post an alert for kill-switch changes, a halted book, deployments, factor retirements, de-risking and re-risking, binding limits, research, execution and agent failures, crashes, starts and stops (`alerts.events`). Each post has a readable `text` line plus the structured event. Posts go through a background queue with timeouts and retries, so a slow or failing webhook never delays an order. Repeats of one kind are limited to one per `alerts.min_interval_seconds`, and the next alert says how many were held back. Every alert is also appended to `alerts.jsonl` in the state directory, with or without a webhook. The URL is a secret: keep it in the environment (or Secret Manager on Google Cloud), not in the config file. It is never logged, and plain `http` is refused except for localhost.

## Security

AlphaSwarm writes orders, so it is built to be hard to misuse and to show when someone has tried. Details and the threat model are in [`SECURITY.md`](SECURITY.md).

```bash
alphaswarm keygen                                   # 256-bit signing key
export ALPHASWARM_SIGNING_KEY=<key>                 # orders and the audit log are now signed
alphaswarm verify --state runs/live                 # audit chain, track record and latest orders intact?
alphaswarm security-check --state runs/live         # permissions, keys, secrets, limits, dependencies
```

* **Signed orders.** Each order manifest carries the SHA-256 of its targets file, an increasing sequence number and an HMAC-SHA256 signature. Your OMS checks them with a few lines of standard-library Python (in `SECURITY.md`) and rejects orders that were altered, forged or replayed.
* **Tamper-evident history.** `audit.log` hash-chains every order batch, P&L row, deployment and event. Editing the track record, deleting a bad day, or rewriting the log without the key is detected by `alphaswarm verify`. The out-of-sample record can be shown to be the one the engine wrote.
* **Dashboard.** It is protected by an access token, a DNS-rebinding guard and a strict Content-Security-Policy, makes no third-party requests, and can serve over TLS.
* **Untrusted data is kept as data.**
  * Ticker names that could become spreadsheet formulas in order files are refused.
  * Inbox symlinks and oversized files are rejected unread, and malformed files are quarantined.
  * Expressions are parsed by the project's own grammar, with size limits; there is no `eval` and no pickle of outside data.
  * Parquet reading refuses PyArrow versions affected by a known code-execution bug.
* **Secrets stay out of files.** Keys and webhook URLs come from environment variables, or from Secret Manager on Google Cloud, and are never logged.
* **Least privilege.** The state directory is closed to other users. The container runs unprivileged, and on Google Cloud also with a read-only root filesystem, no Linux capabilities and no privilege escalation.

## Speed and compute

| Universe | NumPy | Compiled kernels (numba, 4 cores) | Speed-up |
|---|---|---|---|
| 300 stocks x 8 years | 90 ms / hypothesis | 24 ms | 3.7x |
| 1,000 stocks x 10 years | 378 ms | 96 ms | 3.9x |
| 3,000 stocks x 20 years | 3,770 ms | 687 ms | 5.5x |

* Kernels are fused and parallel across cores. They agree with the NumPy reference to 1e-8 on every operator, and the tests check this on 120 random expressions.
* Research agents screen hypotheses on training rows only, which is about 37% less work with identical statistics. Full series are computed only for the few candidates sent to validation.
* **GPU (optional).** On consumer GPUs such as a laptop GTX 1650, screening runs in float32, because double precision there is 32x slower. At start-up the swarm times CPU against GPU on real hypotheses and checks the results agree. It uses the GPU only if it is correct and at least 1.3x faster, and the decision appears in every report. Validation, portfolio construction and trading always run in float64 on the CPU. To enable it, install the NVIDIA driver and CUDA Toolkit 12.x, then run `alphaswarm bench`: it reports whether the GPU is detected and what it gains. The kernels are verified in numba's CUDA simulator. They have not been timed on real GPU hardware in this repository, which is exactly what the calibration does on your machine.
* Per-bar live scoring stays on the CPU: the work is too small for a GPU to pay off.

## Deploy (Docker / Google Cloud)

```bash
docker build -t alphaswarm .                       # the build runs the full test suite
docker run --rm alphaswarm bench
docker run -d --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -e ALPHASWARM_SIGNING_KEY -v $PWD/data:/data alphaswarm realtime --config /data/config.toml --inbox /data/inbox --state /data/state
PROJECT=my-project ./deploy/gcp/deploy.sh realtime # always-on VM with a persistent disk and Cloud Logging
PROJECT=my-project ./deploy/gcp/bench_gpu.sh       # measure a T4 GPU for a few minutes, then delete it
```

`docker stop`, a VM shutdown or a Spot preemption sends SIGTERM. The engines treat it like Ctrl-C: they checkpoint, write their reports and release their locks, so a restart resumes where it stopped. See [`deploy/gcp/README.md`](deploy/gcp/README.md) for live data through a Cloud Storage bucket, scheduling, operations and costs.

## The research swarm

```mermaid
flowchart LR
    O[Round] --> R[Research agent<br/>genetic search]
    O --> L[LLM research agent<br/>Claude, optional]
    R & L -- hypothesis.proposed --> E[Evaluation agent]
    E -- "evaluation.completed<br/>(training stats only)" --> R
    R -- validation.requested --> C[Critic agent]
    C -- "accepted / rejected + reasons" --> R
    C -- library.updated --> P[Portfolio agent]
    M[Meta agent<br/>watches every message] -- meta.policy --> R
```

| Agent | Role | Learns / adapts |
|---|---|---|
| **Research** | Evolves factor expressions (mutation, crossover, wrapping, combination with library factors) | Thompson-sampling bandit over its operators; priors over operators, fields and windows; reacts to critic reasons (e.g. `cost_drag` leads to more smoothing); carries its best hypotheses into the next run |
| **LLM research** *(optional)* | Proposes economically motivated factors given the grammar, the library, recent rejections and its own syntax errors | Self-corrects; its budget follows its measured hit rate |
| **Evaluation** | Vectorised backtest on the **training** period: net Sharpe after costs, IC, turnover, novelty | Fitness uses the meta agent's current penalties |
| **Critic** | The only agent that sees **validation** data; accepts or rejects with machine-readable reasons | Its bar rises with the number of trials run on the same validation data (Deflated Sharpe Ratio) |
| **Portfolio** | Combines the library (equal / ICIR / shrunk mean-variance) with turnover smoothing | Refits whenever the library changes |
| **Meta** | Watches all traffic and re-tunes the search with a logged rationale: explore on stagnation, simplify on overfitting, push novelty on redundancy | Policy persists, reverting halfway to the defaults each run so it never only ratchets one way |

All agents communicate only through publish/subscribe message buses. Every message is written to a strict-JSON audit log: `pipeline.jsonl` for the loop and `messages.jsonl` for research.

---

## Reliability

| Safeguard | What it prevents |
|---|---|
| Three-way time split with embargo. The research holdout is *physically removed* from the data the swarm sees. | Tuning on the test set |
| Information barrier: research agents only ever receive training statistics (enforced by tests) | The search optimising on validation |
| Deflated Sharpe Ratio over the *effective* number of trials run on overlapping validation data, across runs | "Best of N" luck passing as skill, without the bar rising forever as data rolls forward |
| No-lookahead property test: 150 random expressions recomputed with the future replaced by garbage, past bit-for-bit identical; cross-sectional operators and factor outputs reject back-adjusted `price` and `volume` levels | Look-ahead bias and future-split leakage |
| Paper P&L checked against an independent recomputation; positions valued on later data only, never backfilled | A flattering or leaky track record |
| Champion/challenger deployment; pruning; go flat when nothing valid remains | Deploying a worse model, trading dead factors |
| Statistical retirement (z-tests vs. expectation) with hysteresis (entry bar ≫ exit bar) | Churning good factors on noise, or keeping broken ones |
| Point-in-time universe, execution delay, transaction costs on every unit traded | Untradable paper alpha |
| Incomplete-bar guard, stale-data guard, unreadable bar files quarantined, silent-feed watchdog, research failures isolated (trading continues), agent failures isolated by the bus | One bad input or bug halting the system, or a dead feed going unnoticed |
| Exclusive lock per state directory; atomic state writes; resume from the last completed cycle | Two processes trading one book, corrupted state, lost work |
| Kill switch (`alphaswarm halt`) and hard pre-trade limits on every order batch; the paper book records what was sent | A runaway model, fat-finger orders, trading more than the market can absorb |
| Signed orders, hash-chained audit log, `alphaswarm verify` (see [Security](#security)) | Orders altered on the way to the OMS, a doctored track record |
| A book that goes flat (kill switch, or every factor retired) always sends closing orders to the outbox | The OMS holding positions the system believes are closed |
| Alerts to a webhook (Slack, Teams, ...) on halts, retirements, de-risking, deployments, failures, starts and stops; delivered off the decision path, rate limited | Nobody noticing that an unattended system did something important, or stopped |
| Strict config validation, deterministic runs per seed, holdout-view counter | Silent misconfiguration, irreproducibility, quiet peeking |

---

## Quick start

```bash
pip install -e ".[dev]"          # numpy, pandas, numba; extras: [fast] [llm] [yahoo] [parquet]
pytest                           # 166 tests
alphaswarm bench                 # measure this machine: CPU backends, GPU if present, live latency
alphaswarm dashboard --state runs/realtime   # live browser dashboard at http://127.0.0.1:8765
alphaswarm halt --state runs/realtime        # kill switch (see Pre-trade controls); alphaswarm resume to undo

# Real time: trade every bar, research in the background (replayed market, 20 bars/s)
alphaswarm realtime --replay --replay-start 1500 --speed 20
#   ...with a simulated broker sending fills back (reconciliation, measured costs)
alphaswarm realtime --replay --replay-start 1500 --speed 20 --simulate-fills 8 --learn-costs
#   ...live: one CSV/Parquet file per bar dropped into an inbox folder
alphaswarm realtime --config my_config.toml --inbox data/inbox

# Walk-forward simulation of the whole autonomous system on a synthetic market
alphaswarm autopilot --config examples/autopilot_replay.toml
alphaswarm status --state runs/autopilot_replay     # then open runs/autopilot_replay/autopilot_report.md

# Live on your data: one cycle per day from cron, after your prices land
alphaswarm autopilot --config examples/autopilot_live.toml --once
#   ...or as a service that wakes up every 24 h
alphaswarm autopilot --config examples/autopilot_live.toml --interval 1440
#   ...or simulate it walk-forward on your own history first
alphaswarm autopilot --config examples/autopilot_live.toml --replay --replay-start 1500 --replay-step 5
```

Individual stages can also be run by hand:

```bash
alphaswarm run         --data prices.parquet --state runs/us --rounds 40   # one research campaign + report
alphaswarm walkforward --data prices.parquet --config configs/nse.toml --state runs/wf --rounds 40  # K sequential OOS windows
alphaswarm signals     --data prices.parquet --state runs/us --out targets.csv
alphaswarm health   --data prices.parquet --state runs/us              # exit code 2 if a factor broke
alphaswarm library  --state runs/us
alphaswarm evaluate --data prices.parquet "cs_rank(neg(ts_sum(returns, 5)))"
alphaswarm init-config > my_config.toml
```

### What the autopilot writes (state directory)

| File | Contents |
|---|---|
| `outbox/latest_targets.csv`, `outbox/latest_orders.json` | Today's target weights, dollars, shares and trades vs. held positions, plus a manifest for your OMS (execute at the next close) |
| `track_record.csv` | Daily out-of-sample paper P&L: gross, costs, net, turnover, portfolio version, risk scale |
| `autopilot_report.md` | Track record, portfolio in force, deployments, research runs, retirements, recent cycles |
| `research/cycle_*/report.md` | Full report of each research run |
| `library.json`, `ledger.jsonl`, `agent_state.json`, `autopilot_state.json` | Knowledge base and loop state (resumable) |
| `pipeline.jsonl`, `messages.jsonl` | Audit trails of every agent message |
| `KILL` | Present only while the kill switch is on (`alphaswarm halt` / `resume`) |
| `alerts.jsonl` | Every alert raised, whether or not a webhook is configured |
| `audit.log` | Hash-chained (signed with a key) record of orders, P&L rows, deployments and events |
| `fills/` (in), `fills.csv`, `execution_state.json` | Fill files from your OMS; ledger of every fill with its slippage; actual positions, measured costs, reconciliation status |

`alphaswarm dashboard --state DIR` reads these files and shows them in a browser, refreshing every 2 seconds. It is read-only, binds to localhost and prints a link with a fresh access token on every start (see [Security](#security)). `--snapshot out.html` writes a self-contained copy to share instead.

### Data format

One row per `(date, ticker)`. Column names are case-insensitive, and common aliases are recognised (`symbol`, `permno`, `Adj Close`, ...).

| Column | Required | Notes |
|---|---|---|
| `date`, `ticker` | yes | |
| `close` | yes | Split- and dividend-adjusted, or supply `adj_close` and OHLC/volume are adjusted for you |
| `open, high, low, volume, vwap` | no | Volume enables liquidity filters |
| `sector` | no | Enables sector-neutral books (or `--sectors map.csv`) |
| *anything numeric* | no | Becomes a field the agents can use (fundamentals, F&O, delivery). Sparse numeric columns (e.g. F&O fields that are `NaN` for non-F&O stocks) are loaded as long as >50% of their non-empty values are numeric; text and all-empty columns are ignored. Extra columns **must be point-in-time**. |

Loading cleans the data and records a quality report: duplicates, non-positive prices, inconsistent OHLC, extreme returns. `load_yfinance()` is there for quick experiments, but Yahoo data is survivorship-biased. Use vendor data for real decisions.

### NSE India: free, official data

One command downloads NSE's own end-of-day files from the exchange's public archive (`nsearchives.nseindia.com`) and builds the `--data` table:

```bash
alphaswarm fetch-nse --years 5          # first run ~1 minute per month of history; later runs fetch only new days
alphaswarm run --data data/nse.csv --config configs/nse.toml --state runs/nse
alphaswarm realtime --replay --data data/nse.csv --config configs/nse.toml --state runs/nse-live
```

What it does, and why each step matters for accuracy:

- **Prices**: for each session it downloads the richest file available: the full bhavcopy (with average price and delivery %) from late 2019, otherwise the UDiFF or classic bhavcopy. It also checks Saturdays and Sundays, because NSE holds special sessions (Budget day, disaster-recovery drills, Diwali muhurat).
- **Every file is checked to hold the day it is named for.** On holidays the archive serves a copy of the previous day's file, and some files are mislabelled: `sec_bhavdata_full_30092019.csv` holds 27 June 2019.
- **Splits, bonuses and demergers**: the bhavcopy's prices, including its "previous close", are not adjusted. So it also downloads NSE's daily corporate-action files (`Bc` in the PR archive) and adjusts for each bonus, split and consolidation after checking that the action matches the prices, which catches postponed ex-dates. Those files miss some actions (Shriram Finance's 1:5 split in January 2025 is not there), so an overnight gap beyond 40% with no action recorded is adjusted as one and logged. Indian price bands make such gaps impossible otherwise. Every adjustment is reported.
- **Point-in-time universe (no look-ahead)**: `fetch-nse` and `import-nse` do not filter by whole-history liquidity. Instead, `--top` keeps every stock that was **ever** among the N most traded on any day, measured point-in-time using trailing average traded value (`volume * close` over `--adv-window`, default 63 sessions, missing days counted as 0 — the exact same liquidity measure the engine uses). `--min-days` defaults to 20 sessions just to drop junk tickers, and `fetch-nse` automatically downloads 1 extra warm-up year before the requested start so `min_history` and trailing liquidity windows are populated from the start of the requested period. The actual tradable universe on each day is chosen point-in-time by `[universe]` in `configs/nse.toml` (top 300 by 63-day average traded value, ≥ 120 sessions of history, ≥ ₹5 crore average daily traded value, and `min_price = 0.0` so back-adjusted historical prices never drop a stock because of a later split). Keep `--top >= [universe].top_n` (or `0` for all stocks); the importer warns if `--top` is smaller.
- **Delisted, suspended and merged stocks** stay in the file with their full history up to their last trading session (`forward_returns` is NaN after the last price). Delisting returns are not modelled; this limitation is also noted in every report.
- **Optional extra NSE datasets (`--extras`)**: off by default so existing runs are unchanged. Pass `--extras delivery,fo,participants,ban` (or `all`) to `fetch-nse` (or `--delivery-value`/`--mto`/`--fo`/`--participants`/`--fo-ban` to `import-nse`) to download and merge four free, official NSE archive sources by `(date, ticker)` with no look-ahead:
  - `delivery`: adds `delivery_value = turnover * delivery_pct / 100` (rupees, unit `value`, split-invariant) and backfills missing `delivery_pct` sessions (e.g. pre-2019 classic days or fallback days) from `MTO_DDMMYYYY.DAT`.
  - `fo`: downloads daily F&O bhavcopies (classic before 8 Jul 2024, UDiFF from 8 Jul 2024) into `data/nse/fo/` and merges per-stock `fo_oi` (total futures open interest across expiries × raw close, rupees, unit `value`), `fo_oi_chg` (daily change in our own total futures OI in shares × raw close — continuous across expiry rollovers, `NaN` on a stock's first F&O day and on split/bonus/consolidation ex-dates where NSE converts F&O share counts), and `fo_pcr` (options put/call OI ratio). Stocks without F&O get `NaN`, never `0`.
  - `participants`: downloads daily participant-wise OI (`fao_participant_oi_DDMMYYYY.csv`) into `data/nse/participants/` and broadcasts stationary net positioning ratios in `[-1, 1]` (`mkt_fii_idx_fut_net`, `mkt_fii_stk_fut_net`, `mkt_fii_idx_opt_net`, `mkt_dii_stk_fut_net`, `mkt_client_idx_fut_net`, `mkt_pro_idx_fut_net`) across all stocks on each date. Because `mkt_*` fields are constant across stocks on any given day (making cross-sectional ops degenerate and weight-normalised multipliers cancel), they are excluded from the genetic grammar and LLM expression prompt and kept in `MarketPanel` as regime inputs for the future ML ranker.
  - `ban`: downloads daily F&O ban lists (`fo_secban_DDMMYYYY.csv`) into `data/nse/fo_ban/` and merges `in_fo_ban` (`0`/`1` on sessions with a ban file, `NaN` otherwise). Because NSE publishes `fo_secban_DDMMYYYY.csv` on the evening *before* trade date `DD-MON-YYYY`, aligning it to its trade date is strictly conservative with zero look-ahead.
  - *(Future work: shareholding/pledge XBRL filings and FII/DII cash-market flow archives are not included because they are not available as simple cookie-free historical archive files.)*
- **ETFs excluded**: `fetch-nse` downloads NSE's official ETF list (`eq_etfseclist.csv`) plus one classic/UDiFF bhavcopy per month into `bhavcopy/isin/` (not read as price files) to build a historical symbol → ISIN map. `import-nse` drops every symbol on the official list plus any symbol that ever carried an `INF` ISIN (catching renamed or delisted ETFs even when daily prices come from the ISIN-free full bhavcopy), before liquidity ranking. Real equity companies with `GOLD` or `SILVER` in their symbols (e.g. `GOLDIAM`, `SKYGOLD`) are kept because filtering uses the official list and ISINs, never name patterns.
- **Series**: it keeps both `EQ` and `BE` rows. Stocks move into trade-for-trade `BE` for months at a time, and keeping only `EQ` would leave holes in their history.
- **Sectors** come from NSE's Nifty 500 list, so stocks are compared within their industry. Stocks not on today's list are kept, which avoids survivorship bias.
- Downloads are polite: one request at a time, with a pause. Downloaded days and known holidays are remembered.

To use files you downloaded yourself, run `alphaswarm import-nse <folder> --actions <folder of Bc files> --sectors ind_nifty500list.csv`. `configs/nse.toml` is long-only (the top 20% of stocks, fully invested) with weekly calendar rebalancing (`rebalance = "weekly"`: first trading session of each calendar week, holding shares with natural return drift and zero trading cost on hold days; `daily` and `monthly` are also supported), a point-in-time liquid universe (`top_n = 300`, `adv_window = 63`, `min_history = 120`, `min_dollar_volume = 5e7`, `min_price = 0.0`), 248 sessions a year, Indian trading costs (about 15 bps a side), `embargo = 10` (validated `>= delay + holding period`), and rupee capital. `--long-only` turns long-only on for any run: in addition to every existing long-short critic gate, each candidate factor must also have positive long-only active return above the equal-weight universe on validation (in the profitable long-short direction), with its long-only active Sharpe and deflated Sharpe shown in the report. Long-only reports add an equal-weight market benchmark and the active return and information ratio above it, because most of a long-only book's return is the market's. For multi-period out-of-sample testing, run `alphaswarm walkforward --data data/nse.csv --config configs/nse.toml --state runs/nse-wf --rounds 40` (folds where no factor survives the critic hold the equal-weight market with active return 0, labelled `no signal → market` and counted as `no edge`). For 10–15 year histories (`alphaswarm fetch-nse --years 15`), pre-2019 sessions use NSE's classic bhavcopy and `PR*.zip` corporate-action archives, and the importer logs per-year session/corporate-action health warnings plus table size and peak memory.

---

## The factor language

Expressions are small trees, e.g. `neg(ts_decay(returns, 5))`. A higher value means buy, but direction is learned, so a factor and its negation are the same hypothesis.

| Kind | Operators |
|---|---|
| Element-wise | `add sub mul div neg abs sign slog` |
| Time series (trailing window `d`) | `ts_delay ts_delta ts_sum ts_mean ts_decay ts_std ts_zscore ts_rank ts_min ts_max ts_corr` |
| Cross-sectional (within the tradable universe) | `cs_rank cs_zscore cs_demean grp_demean` |

Before anything is computed, the engine applies:

* **Unit checks**, so it never adds a price to a volume. By default (enforced in both the grammar and parser), cross-sectional operators (`cs_rank`, `cs_zscore`, `cs_demean`, `grp_demean`) and final factor outputs accept only `dimensionless` inputs (ratios, returns, or a stock compared with its own past via `ts_rank`/`ts_zscore`/`ts_corr`) or rupee `value` fields (such as `delivery_value` or `fo_oi`), never back-adjusted `price` or `volume` levels (or `slog`/`sign` of one) — preventing future stock splits from leaking into past cross-sectional ranks.
* **Canonicalisation**, so trivial variants are recognised as the same hypothesis.
* **Ledger lookup**, so no idea is paid for twice.

Operators are vectorised (O(T·N), or O(T·N·log d) for windowed min/max), NaN-aware and verified against pandas. Sub-expressions are cached.

---

## Validation

All results below come from synthetic markets in this repository: 300 stocks, 5 bps costs, trade at the next close, sector-neutral.

**Autonomous walk-forward** (`examples/autopilot_replay.toml`). The autopilot started with 5 years of history and then received 10 new days per cycle for 5 more years. It researched, deployed, retired and traded with no human input. Over 126 cycles (1,249 trading days):

* The library grew from 1 to 14 factors.
* The autopilot ran 21 research campaigns. Its cadence backed off from every 5 to every 20 cycles when nothing new turned up.
* It deployed 16 portfolio versions and kept the champion whenever the challenger was worse.
* It retired 1 factor for live decay. That triggered research, and a replacement portfolio was deployed in the same cycle.

| Out-of-sample paper record | Net Sharpe | Ann. return | Ann. vol | Max DD | Hit rate | Costs paid |
|---|---|---|---|---|---|---|
| 2020-10 → 2025-07 (1,249 days) | **4.00** | 13.8% | 3.4% | −1.9% | 60% | 12.5% |

These figures come from a synthetic market with planted signals. They show that the machinery works end to end without leaking information. They are not a forecast for real markets, where signals are far weaker; run the same replay on your own history (`--replay`) to see what it does there.

**Pure noise** (`alpha_scale = 0`). Over a 51-cycle, 5-year walk-forward replay, the autopilot ran 23 research campaigns, tested 9,408 distinct hypotheses and sent the 113 strongest to validation. It accepted **none** and **never deployed a portfolio**. That run was killed by the OS mid-way and resumed from its saved state without losing anything. Single 25-round campaigns (1,200 hypotheses) behave the same way, and the integration tests repeat the check on every `pytest` run.

**Single research campaign** (`alphaswarm run`). It recovered the planted 5-day reversal, low-volatility and 60-day momentum signals (rank correlation 0.87–1.0 with the true signals). The combined book's holdout Sharpe stayed close to its validation Sharpe. The high-turnover volume signal was correctly rejected as too costly to trade.

Example outputs: [autopilot report](docs/example_autopilot_report.md) (walk-forward replay) and [research report](docs/example_research_report.md) (single campaign).

Throughput is about 15 hypotheses per second on a 2,000 × 300 panel on a 4-vCPU machine. Cost grows linearly with dates × assets.

---

## Optional: Claude as a research agent

```bash
pip install -e ".[llm]"
ant auth login            # or: export ANTHROPIC_API_KEY=...
alphaswarm autopilot --config examples/autopilot_replay.toml --llm
```

The LLM agent uses `claude-opus-5-5` with structured JSON output, so responses always parse. **Server-side refusal fallbacks are switched on by default**: if the model declines, the API retries on a fallback model. Set `llm.use_fallbacks = false` to turn this off.

Its proposals pass through exactly the same evaluation and critic gates as everyone else's, and its budget follows its hit rate. API failures are logged and the cycle continues without it. Calls are billed at standard API rates; `llm.every_n_rounds` controls how often it is asked.

---

## Configuration

`alphaswarm init-config` prints every setting. The most important ones:

| Setting | Default | Meaning |
|---|---|---|
| `split.train / validation / embargo` | 0.5 / 0.3 / 10 | Research split; the remainder is the holdout |
| `backtest.delay / cost_bps / neutralize` | 1 / 5 / sector | Execution assumptions |
| `universe.min_price / min_dollar_volume / top_n` | 1 / 0 / 0 | Point-in-time tradability filters |
| `critic.min_val_sharpe / min_dsr / max_corr` | 0.75 / 0.90 / 0.65 | Acceptance bar |
| `autopilot.lookback_days` | 0 (all) | Rolling research window |
| `autopilot.research_every / max_research_every` | 5 / 40 | Adaptive research cadence (cycles) |
| `autopilot.research_rounds / bootstrap_rounds / target_library` | 8 / 20 / 5 | Research budget |
| `autopilot.health_window / decay_patience / broken_sharpe` | 126 / 3 / −1 | Retirement tests |
| `autopilot.min_deploy_sharpe / switch_tolerance` | 0.5 / 0.25 | Champion/challenger rule |
| `autopilot.max_drawdown / derisk_scale / capital` | 10% / 0.5 / 1 M | Risk control and order sizing |
| `realtime.async_research / research_every_bars / monitor_every_bars` | on / 20 / 5 | Real-time engine cadence |
| `realtime.rebalance_threshold / live_threads / max_history_bars` | 0 / 1 / 0 | Trade filter, cores for the live path, memory cap |
| `realtime.stale_after_seconds` | 0 (off) | Alert when the inbox gets no bar for this long (e.g. 120 for minute bars) |
| `execution.recon_tolerance / recon_patience` | 5% / 3 | Position gap vs. the orders that counts as a break, and checks before alerting |
| `execution.learn_costs / min_fills / prior_fills` | off / 50 / 200 | Use measured trading costs; fills needed; weight of the configured cost |
| `compute.cpu / gpu / gpu_dtype` | auto / auto / float32 | Compiled kernels when installed; GPU only if calibration passes |
| `backtest.bars_per_year` | 252 | Annualisation (98,280 for 1-minute bars) |
| `backtest.aum / impact_coef` | 0 / 0.1 | Capital for market-impact costs in backtests (0 = fixed costs only); square-root impact coefficient |
| `backtest.borrow_bps` | 0 | Annual stock-borrow fee on short notional (25 to 50 is typical for liquid large caps) |
| `risk.target_vol / max_gross` | 0 (off) / 4 | Volatility target and leverage cap |
| `risk.beta_neutral / max_weight` | off / 0 (off) | Market-beta neutrality; per-name cap as a share of gross |
| `risk.model_window / model_factors / model_refresh` | 252 / 5 / 21 | Statistical risk model |
| `critic.max_style_r2` | 1.0 (off) | Reject factors whose returns known styles explain this well |
| `limits.max_weight / max_gross / max_participation / max_turnover` | all 0 (off) | Hard pre-trade limits on every order batch |
| `alerts.webhook_url_env / events / min_interval_seconds` | `ALPHASWARM_WEBHOOK_URL` / important kinds / 300 | Where alerts go, which events alert, rate limit |
| `security.signing_key_env / require_signing` | `ALPHASWARM_SIGNING_KEY` / off | Signing key for orders and the audit log; refuse to start without one |
| `security.audit_log / private_state` | on / on | Tamper-evident audit log; state directory closed to other users |
| `realtime.max_bar_file_mb` | 64 | Larger inbox files are rejected unread |

---

## Project layout

```text
alphaswarm/
  realtime.py          real-time engine: streaming scorer, per-bar paper book, background research
  streams.py           replay, inbox-folder and push-queue bar sources
  bench.py             speed measurement and backend recommendation
  autopilot.py         closed loop: cycles, persistence, lock, operations report
  feeds.py             live (reloading) and replay (walk-forward) data feeds
  agents/operations.py data, monitor, research director, deployment, execution agents
  agents/              researcher, llm_researcher, evaluator, critic, portfolio, meta
  orchestrator.py      research swarm wiring and one-time holdout evaluation
  bus.py, memory.py    message bus + audit log; knowledge base and sealed result store
  expr/                factor language: parser, canonical form, operators, cached evaluator, grammar,
                       kernels.py (compiled CPU), gpu.py (CUDA)
  analytics/           backtester, metrics (PSR/DSR), portfolio construction, risk.py (risk model and
                       overlay), attribution.py (market impact, capacity, styles, alpha decay)
  data/                panel, cleaning, point-in-time universe, loaders, synthetic market
  dashboard.py         live browser dashboard for a state directory
  pretrade.py          kill switch and hard pre-trade limits
  alerts.py            webhook alerts and the alert log
  security.py          signed orders, audit log, verification, security posture check
  execution.py         fills from the OMS, reconciliation, cost analysis, learned costs, simulated broker
  live.py, report.py, cli.py
docs/how_it_works.html animated visual explainer (open in a browser)
deploy/gcp/            Cloud Build config, VM start-up script, deploy and GPU-benchmark scripts
Dockerfile, Dockerfile.gpu
SECURITY.md            threat model, controls, key handling, OMS-side order verification
tests/                 operators vs pandas, kernels vs reference, GPU in the CUDA simulator, no-lookahead,
                       streaming == batch, bus/memory, loaders, swarm, autopilot, real-time engine
```

## Limitations

* Close-to-close simulation; paper trading assumes fills at the close. Market impact uses a standard square-root model with one coefficient for all names, not a model calibrated to your own fills. Borrow is one flat rate for every name; hard-to-borrow names and recalls are not modelled.
* There is no direct broker API connection: orders go out and fills come back as files, which an OMS or a small broker bridge handles. Real-time latency is measured inside the engine, not including your data feed or OMS.
* The GPU path is verified for correctness in a simulator but has not been timed on real GPU hardware here; the start-up calibration decides on your machine.
* Delisting returns are not modelled, and sector membership is static.
* Point-in-time correctness of extra data columns is the data provider's responsibility.
* Statistical controls reduce false discoveries; they cannot guarantee future performance.

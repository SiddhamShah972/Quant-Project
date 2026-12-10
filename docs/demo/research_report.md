# AlphaSwarm research report

Run `20261210-053132` · state `runs/demo_research` · data fingerprint `b303049e9a35483f`

## Setup

| Item | Value |
|---|---|
| Data source | synthetic |
| Assets / dates | 300 / 2000 (2016-01-04 → 2023-09-01) |
| Avg tradable names | 274 |
| Train | 2016-01-04 → 2019-11-01 (1000 days) |
| Validation | 2019-11-18 → 2022-02-18 (590 days) |
| Test (holdout) | 2022-03-07 → 2023-09-01 (390 days) |
| Execution | delay 1 day(s), rebalance weekly, cost 5.0 bps per unit traded, sector-neutral, factors screened long-short + gated long-only (top 30%); portfolio long-only |
| Compute | compiled multicore kernels (numba); GPU not used (CPU kernels used for weekly rebalancing) |
| Risk overlay | off (dollar-neutral, gross 1) |
| Critic | val Sharpe ≥ 0.75, DSR ≥ 0.9, max abs corr to library ≤ 0.65, cost drag ≤ 60%, long-only active val SR > 0 |

## Portfolio (combined library)

Method `icir`, turnover half-life 0.0 days, 11 factors. Weights fitted on train + validation only.

**Long-only**: holds the top 30% of the universe, fully invested, no shorts. Most of a long-only book's return is the market's, so judge it by the *active* rows below (return above an equal-weight basket of the same stocks; the active Sharpe is the information ratio).

| Segment | Net Sharpe | Gross Sharpe | Ann. return | Ann. vol | Max DD | IC | Daily turnover |
|---|---|---|---|---|---|---|---|
| train | 1.54 | 1.68 | 20.6% | 13.4% | -15.6% | 0.0215 | 0.15 |
| validation | 0.61 | 0.74 | 7.8% | 12.8% | -23.4% | 0.0199 | 0.14 |
| test (holdout) | 0.23 | 0.37 | 3.0% | 13.0% | -15.6% | 0.0202 | 0.14 |

Against the market (equal-weight basket of the same universe):

| Segment | Market Sharpe | Market return | Active return | Tracking error | Information ratio |
|---|---|---|---|---|---|
| train | 0.82 | 11.3% | 9.3% | 3.6% | 2.56 |
| validation | -0.08 | -1.1% | 8.9% | 3.6% | 2.47 |
| test (holdout) | -0.13 | -1.7% | 4.7% | 3.8% | 1.25 |

## Capacity (market impact)

Trades re-priced with a square-root impact model (cost ≈ 0.1 × daily volatility × √participation, plus 5.0 bps), on the holdout segment. Without impact the net Sharpe is 0.23; it halves at about **$86M**.

| Capital | Net Sharpe | Ann. return | Ann. cost |
|---|---|---|---|
| $1M | 0.22 | 2.8% | 1.95% |
| $10M | 0.19 | 2.5% | 2.30% |
| $50M | 0.14 | 1.9% | 2.93% |
| $100M | 0.11 | 1.4% | 3.39% |
| $250M | 0.04 | 0.5% | 4.32% |
| $500M | -0.04 | -0.6% | 5.37% |
| $1.0B | -0.16 | -2.1% | 6.85% |
| $2.5B | -0.38 | -5.0% | 9.79% |

## Style exposure and residual alpha

Returns regressed on long-short market, size, momentum (12-1), short-term reversal and low-volatility portfolios built from the same data. Residual alpha is what the styles do not explain; t-statistics use Newey-West errors.

| Series | R² | Residual alpha | t | Market | Size | Momentum | Reversal | Low vol |
|---|---|---|---|---|---|---|---|---|
| Portfolio, holdout | 0.95 | -1.4% | -0.6 | 0.98 | -0.01 | 0.13 | 0.01 | 0.73 |
| Portfolio, train + validation | 0.95 | 1.8% | 1.4 | 0.97 | 0.01 | 0.10 | 0.16 | 0.67 |
| `ts_min(cs_rank(returns), 40)` | 0.58 | 1.4% | 1.7 | 0.03 | 0.04 | 0.03 | -0.09 | 0.74 |
| `neg(ts_std(returns, 10))` | 0.54 | 0.5% | 0.5 | -0.01 | 0.00 | -0.04 | 0.01 | 0.73 |
| `neg(ts_max(ts_max(returns, 10), 40))` | 0.63 | -2.3% | -3.4 | -0.00 | -0.01 | -0.05 | 0.10 | 0.75 |
| `ts_min(ts_max(ts_min(returns, 20), 60), 5)` | 0.48 | 1.7% | 1.9 | -0.01 | 0.02 | 0.10 | -0.01 | 0.67 |
| `neg(ts_mean(ts_min(ts_std(returns, 3), 40), 40))` | 0.21 | 1.6% | 1.5 | -0.00 | -0.05 | -0.02 | -0.05 | 0.45 |
| `ts_mean(ts_mean(ts_min(returns, 40), 60), 60)` | 0.52 | -1.4% | -1.5 | 0.01 | 0.03 | 0.14 | 0.03 | 0.68 |
| `neg(ts_decay(ts_delta(returns, 3), 40))` | 0.40 | 3.1% | 2.9 | -0.00 | 0.01 | 0.03 | 0.63 | 0.00 |
| `neg(add(returns, ts_std(returns, 5)))` | 0.18 | 2.0% | 1.8 | -0.01 | -0.02 | -0.05 | 0.35 | 0.21 |
| `sub(cs_rank(ts_mean(ts_decay(returns, 60), 20)), cs_rank(ts_max(ts_max(returns, 10), 40)))` | 0.44 | 1.5% | 1.6 | 0.01 | 0.01 | 0.16 | 0.00 | 0.65 |
| `ts_min(ts_decay(ts_sum(returns, 40), 40), 5)` | 0.15 | 4.4% | 3.5 | 0.01 | 0.03 | 0.35 | -0.05 | 0.11 |
| `div(abs(open), ts_max(high, 60))` | 0.33 | 3.0% | 2.7 | 0.02 | 0.02 | 0.11 | -0.36 | 0.42 |

## Alpha decay

Rank IC of each factor against the return h bars after the first tradeable bar (validation segment). A short half-life needs fast trading; a long one can be smoothed to save costs.

| Factor | h=1 | h=2 | h=3 | h=5 | h=10 | h=20 | Half-life (bars) |
|---|---|---|---|---|---|---|---|
| `ts_min(cs_rank(returns), 40)` | 0.0112 | 0.0117 | 0.0119 | 0.0139 | 0.0139 | 0.0134 | > 20 |
| `neg(ts_std(returns, 10))` | 0.0123 | 0.0111 | 0.0120 | 0.0138 | 0.0111 | 0.0101 | > 20 |
| `neg(ts_max(ts_max(returns, 10), 40))` | 0.0092 | 0.0088 | 0.0088 | 0.0078 | 0.0051 | 0.0041 | 14.7 |
| `ts_min(ts_max(ts_min(returns, 20), 60), 5)` | 0.0125 | 0.0126 | 0.0124 | 0.0123 | 0.0107 | 0.0094 | > 20 |
| `neg(ts_mean(ts_min(ts_std(returns, 3), 40), 40))` | 0.0089 | 0.0087 | 0.0085 | 0.0083 | 0.0072 | 0.0064 | > 20 |
| `ts_mean(ts_mean(ts_min(returns, 40), 60), 60)` | 0.0104 | 0.0102 | 0.0101 | 0.0099 | 0.0096 | 0.0083 | > 20 |
| `neg(ts_decay(ts_delta(returns, 3), 40))` | 0.0159 | 0.0197 | 0.0175 | -0.0023 | -0.0026 | 0.0035 | 4.0 |
| `neg(add(returns, ts_std(returns, 5)))` | 0.0144 | 0.0093 | 0.0105 | 0.0046 | -0.0046 | 0.0081 | 4.1 |
| `sub(cs_rank(ts_mean(ts_decay(returns, 60), 20)), cs_rank(ts_max(ts_max(returns, 10), 40)))` | 0.0125 | 0.0127 | 0.0133 | 0.0130 | 0.0106 | 0.0095 | > 20 |
| `ts_min(ts_decay(ts_sum(returns, 40), 40), 5)` | 0.0090 | 0.0091 | 0.0093 | 0.0093 | 0.0082 | 0.0064 | > 20 |
| `div(abs(open), ts_max(high, 60))` | 0.0050 | 0.0058 | 0.0076 | 0.0128 | 0.0104 | 0.0109 | > 20 |

## Factor library

| Expression | Origin | Train SR | Val SR | Test SR | DSR | Val IC | Turnover | LO Active Val SR | LO Active DSR | LO Active Test SR |
|---|---|---|---|---|---|---|---|---|---|---|
| `ts_min(cs_rank(returns), 40)` | gp | 2.44 | 3.32 | 1.40 | 1.000 | 0.0112 | 0.05 | 2.02 | 0.999 | 0.91 |
| `neg(ts_std(returns, 10))` | gp | 2.26 | 2.31 | 1.93 | 0.999 | 0.0123 | 0.13 | 0.37 | 0.576 | 0.77 |
| `neg(ts_max(ts_max(returns, 10), 40))` | gp | 1.23 | 1.93 | 0.75 | 0.990 | 0.0092 | 0.04 | 2.49 | 0.999 | 1.76 |
| `ts_min(ts_max(ts_min(returns, 20), 60), 5)` | gp | 2.07 | 3.27 | 2.40 | 1.000 | 0.0125 | 0.04 | 2.32 | 0.992 | 0.81 |
| `neg(ts_mean(ts_min(ts_std(returns, 3), 40), 40))` | gp | 1.52 | 2.44 | 0.94 | 0.983 | 0.0089 | 0.04 | 0.69 | 0.311 | 0.76 |
| `ts_mean(ts_mean(ts_min(returns, 40), 60), 60)` | gp | 1.53 | 2.65 | 1.86 | 0.991 | 0.0104 | 0.02 | 1.64 | 0.808 | 1.66 |
| `neg(ts_decay(ts_delta(returns, 3), 40))` | gp | 1.17 | 2.43 | 1.17 | 0.982 | 0.0159 | 0.27 | 1.66 | 0.831 | -0.18 |
| `neg(add(returns, ts_std(returns, 5)))` | gp | 1.16 | 2.43 | 2.36 | 0.979 | 0.0144 | 0.26 | 1.51 | 0.739 | 0.81 |
| `sub(cs_rank(ts_mean(ts_decay(returns, 60), 20)), cs_rank(ts_max(ts_max(returns, 10), 40)))` | gp | 2.76 | 2.78 | 1.86 | 0.994 | 0.0125 | 0.06 | 1.57 | 0.756 | 0.91 |
| `ts_min(ts_decay(ts_sum(returns, 40), 40), 5)` | gp | 2.31 | 2.05 | 2.07 | 0.916 | 0.0090 | 0.04 | 0.94 | 0.358 | 1.29 |
| `div(abs(open), ts_max(high, 60))` | gp | 1.99 | 2.10 | 2.06 | 0.915 | 0.0050 | 0.09 | 1.13 | 0.453 | 1.20 |

Retired factors: `ts_mean(ts_decay(returns, 60), 20)` (superseded by sub(cs_rank(ts_mean(ts_decay(returns, 60), 20)), cs_rank(ts_max(ts_max(returns, 10), 40))))

## Planted-signal recovery (synthetic data)

| Planted signal | True expression | Closest library factor | Avg rank corr |
|---|---|---|---|
| reversal_5d | `neg(ts_sum(returns, 5))` | `neg(ts_decay(ts_delta(returns, 3), 40))` | 0.660 |
| low_volatility | `neg(ts_std(returns, 20))` | `neg(ts_std(returns, 10))` | 0.830 |
| volume_confirmed_move | `ts_mean(mul(sign(returns), ts_zscore(volume, 20)), 5)` | `neg(ts_decay(ts_delta(returns, 3), 40))` | -0.052 |
| momentum_60d | `ts_sum(ts_delay(returns, 5), 60)` | `ts_min(ts_decay(ts_sum(returns, 40), 40), 5)` | 0.916 |

## Research process

| Metric | Value |
|---|---|
| Rounds (this run / all runs) | 12 / 12 |
| Hypotheses evaluated (this run) | 561 |
| Hypotheses in ledger (all runs) | 576 |
| Validation trials (all runs) | 23 |
| Accepted this run | 12 |
| Throughput | 38.2 hypotheses/s |
| Rejection reasons | low_dsr: 11, weak_oos: 3, redundant: 2, decay: 2, weak_long_only: 1 |

<details><summary>Round-by-round</summary>

| Round | Evaluated | Best fitness | Submitted | Accepted | Library | Portfolio val SR | Submit bar | Immigrants |
|---|---|---|---|---|---|---|---|---|
| 0 | 47 | 2.44 | 3 | 3 | 3 | 0.56 | 1.00 | 0.15 |
| 1 | 47 | 2.30 | 2 | 1 | 4 | 0.57 | 1.00 | 0.15 |
| 2 | 45 | 2.05 | 2 | 1 | 5 | 0.60 | 1.00 | 0.15 |
| 3 | 48 | 2.24 | 1 | 0 | 5 | 0.60 | 1.00 | 0.25 |
| 4 | 47 | 2.24 | 1 | 0 | 5 | 0.60 | 1.15 | 0.25 |
| 5 | 46 | 1.94 | 3 | 0 | 5 | 0.60 | 1.15 | 0.25 |
| 6 | 46 | 2.17 | 3 | 3 | 8 | 0.61 | 1.15 | 0.35 |
| 7 | 45 | 2.76 | 1 | 1 | 9 | 0.61 | 1.15 | 0.28 |
| 8 | 48 | 2.25 | 1 | 1 | 9 | 0.65 | 1.15 | 0.28 |
| 9 | 47 | 2.22 | 3 | 1 | 10 | 0.63 | 1.15 | 0.28 |
| 10 | 47 | 2.24 | 3 | 1 | 11 | 0.61 | 1.15 | 0.38 |
| 11 | 48 | 1.97 | 0 | 0 | 11 | 0.61 | 1.30 | 0.38 |

</details>

## Self-improvement

Policy changes made by the meta agent:

| Round | Change | Why |
|---|---|---|
| 3 | immigrant_frac: 0.15 → 0.25 | no progress for 3 rounds: inject random immigrants |
| 4 | submit_threshold: 1 → 1.15 | 2/4 recent submissions were real but not significant after multiple-testing deflation: submit fewer, stronger candidates |
| 6 | immigrant_frac: 0.25 → 0.35 | no progress for 3 rounds: inject random immigrants |
| 7 | immigrant_frac: 0.35 → 0.28 | search is improving again: exploit more |
| 10 | immigrant_frac: 0.28 → 0.38 | no progress for 3 rounds: inject random immigrants |
| 11 | submit_threshold: 1.15 → 1.3 | 3/6 recent submissions were real but not significant after multiple-testing deflation: submit fewer, stronger candidates |

Variation-operator success rates learned by the research agent (posterior mean):

| Operator | After round 1 | Now |
|---|---|---|
| random | 0.79 | 0.36 |
| wrap_smooth | 0.50 | 0.34 |
| crossover | 0.50 | 0.33 |
| point | 0.50 | 0.30 |
| hoist | 0.50 | 0.30 |
| combine | 0.50 | 0.29 |
| subtree | 0.50 | 0.24 |
| wrap_normalise | 0.50 | 0.23 |
| window | 0.50 | 0.19 |

Most-favoured primitives (grammar priors): `ts_min` ×7.52, `ts_decay` ×5.37, `ts_mean` ×5.24, `ts_std` ×5.14, `cs_rank` ×4.32, `ts_max` ×3.36, `sub` ×1.54, `cs_zscore` ×1.49

## Agent communication

| Topic | Messages |
|---|---|
| data.report | 1 |
| evaluation.completed | 12 |
| factor.accepted | 12 |
| factor.rejected | 11 |
| factor.retired | 1 |
| hypothesis.proposed | 12 |
| library.updated | 8 |
| meta.policy | 6 |
| portfolio.updated | 8 |
| round.completed | 12 |
| round.start | 12 |
| validation.requested | 11 |

Agent errors isolated by the bus: 0. Full audit trail: `messages.jsonl`.

## Caveats

- Backtests assume execution at the close after the signal with a flat cost per unit traded; large books need an impact model and capacity analysis.
- Delisting returns are not modelled: stocks that stop trading (delisted, suspended or merged) keep their history up to their last session, and missing returns after the last price contribute zero.
- Point-in-time correctness of extra data columns is the data provider's responsibility.
- Statistical acceptance controls false discoveries; it cannot guarantee future performance.

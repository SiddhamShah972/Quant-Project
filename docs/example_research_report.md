# AlphaSwarm research report

Run `20261204-120128` · state `runs/demo` · data fingerprint `b303049e9a35483f`

## Setup

| Item | Value |
|---|---|
| Data source | synthetic |
| Assets / dates | 300 / 2000 (2016-01-04 → 2023-09-01) |
| Avg tradable names | 274 |
| Train | 2016-01-04 → 2019-11-01 (1000 days) |
| Validation | 2019-11-18 → 2022-02-18 (590 days) |
| Test (holdout) | 2022-03-07 → 2023-09-01 (390 days) |
| Execution | delay 1 day(s), cost 5.0 bps per unit traded, sector-neutral, dollar-neutral, gross 1 |
| Critic | val Sharpe ≥ 0.75, DSR ≥ 0.9, max abs corr to library ≤ 0.65, cost drag ≤ 60% |

## Portfolio (combined library)

Method `icir`, turnover half-life 2.0 days, 6 factors. Weights fitted on train + validation only.

| Segment | Net Sharpe | Gross Sharpe | Ann. return | Ann. vol | Max DD | IC | Daily turnover |
|---|---|---|---|---|---|---|---|
| train | 3.03 | 3.57 | 8.7% | 2.9% | -1.5% | 0.0203 | 0.12 |
| validation | 4.37 | 4.89 | 12.5% | 2.9% | -1.5% | 0.0213 | 0.12 |
| test (holdout) | 2.80 | 3.31 | 8.2% | 2.9% | -1.7% | 0.0206 | 0.12 |

## Factor library

| Expression | Origin | Train SR | Val SR | Test SR | DSR | Val IC | Turnover |
|---|---|---|---|---|---|---|---|
| `cs_zscore(ts_decay(ts_mean(returns, 60), 40))` | gp | 2.08 | 1.74 | 2.32 | 0.996 | 0.0079 | 0.04 |
| `grp_demean(ts_min(returns, 60))` | gp | 1.86 | 3.21 | 2.03 | 1.000 | 0.0116 | 0.05 |
| `sub(cs_rank(grp_demean(ts_min(returns, 60))), cs_rank(ts_delta(cs_zscore(close), 10)))` | gp | 1.87 | 2.51 | 1.65 | 0.998 | 0.0132 | 0.31 |
| `neg(ts_std(returns, 20))` | gp | 2.20 | 3.23 | 2.13 | 1.000 | 0.0141 | 0.14 |
| `neg(add(cs_rank(ts_rank(open, 5)), cs_rank(ts_std(returns, 60))))` | gp | 2.32 | 2.51 | 1.59 | 0.991 | 0.0194 | 0.53 |
| `neg(ts_max(returns, 5))` | gp | 1.55 | 2.91 | 2.19 | 0.997 | 0.0194 | 0.45 |

## Planted-signal recovery (synthetic data)

| Planted signal | True expression | Closest library factor | Avg rank corr |
|---|---|---|---|
| reversal_5d | `neg(ts_sum(returns, 5))` | `neg(ts_max(returns, 5))` | 0.576 |
| low_volatility | `neg(ts_std(returns, 20))` | `neg(ts_std(returns, 20))` | 1.000 |
| volume_confirmed_move | `ts_mean(mul(sign(returns), ts_zscore(volume, 20)), 5)` | `neg(ts_max(returns, 5))` | -0.062 |
| momentum_60d | `ts_sum(ts_delay(returns, 5), 60)` | `cs_zscore(ts_decay(ts_mean(returns, 60), 40))` | 0.922 |

## Research process

| Metric | Value |
|---|---|
| Rounds (this run / all runs) | 25 / 25 |
| Hypotheses evaluated (this run) | 1164 |
| Hypotheses in ledger (all runs) | 1200 |
| Validation trials (all runs) | 36 |
| Accepted this run | 6 |
| Throughput | 9.4 hypotheses/s |
| Rejection reasons | low_dsr: 29, weak_oos: 11, cost_drag: 9, decay: 5, redundant: 2 |

<details><summary>Round-by-round</summary>

| Round | Evaluated | Best fitness | Submitted | Accepted | Library | Portfolio val SR | Submit bar | Immigrants |
|---|---|---|---|---|---|---|---|---|
| 0 | 43 | 2.08 | 3 | 2 | 2 | 3.18 | 1.00 | 0.15 |
| 1 | 48 | 1.39 | 3 | 1 | 3 | 3.42 | 1.00 | 0.15 |
| 2 | 47 | 1.87 | 3 | 1 | 4 | 4.07 | 1.00 | 0.15 |
| 3 | 48 | 2.17 | 3 | 0 | 4 | 4.07 | 1.00 | 0.15 |
| 4 | 47 | 1.87 | 3 | 1 | 5 | 4.25 | 1.00 | 0.15 |
| 5 | 47 | 2.48 | 3 | 0 | 5 | 4.25 | 1.20 | 0.15 |
| 6 | 47 | 2.06 | 1 | 0 | 5 | 4.25 | 1.20 | 0.15 |
| 7 | 47 | 1.71 | 0 | 0 | 5 | 4.25 | 1.20 | 0.15 |
| 8 | 48 | 1.81 | 1 | 0 | 5 | 4.25 | 1.20 | 0.25 |
| 9 | 45 | 1.79 | 0 | 0 | 5 | 4.25 | 1.20 | 0.25 |
| 10 | 47 | 1.80 | 3 | 1 | 6 | 4.38 | 1.40 | 0.25 |
| 11 | 48 | 2.39 | 3 | 0 | 6 | 4.38 | 1.40 | 0.35 |
| 12 | 45 | 1.79 | 1 | 0 | 6 | 4.38 | 1.40 | 0.35 |
| 13 | 48 | 1.79 | 2 | 0 | 6 | 4.38 | 1.55 | 0.35 |
| 14 | 48 | 1.99 | 0 | 0 | 6 | 4.38 | 1.55 | 0.45 |
| 15 | 46 | 1.63 | 0 | 0 | 6 | 4.38 | 1.55 | 0.45 |
| 16 | 48 | 2.06 | 1 | 0 | 6 | 4.38 | 1.55 | 0.45 |
| 17 | 46 | 2.52 | 2 | 0 | 6 | 4.38 | 1.70 | 0.36 |
| 18 | 46 | 1.91 | 2 | 0 | 6 | 4.38 | 1.70 | 0.36 |
| 19 | 44 | 2.01 | 0 | 0 | 6 | 4.38 | 1.70 | 0.36 |
| 20 | 45 | 1.77 | 1 | 0 | 6 | 4.38 | 1.85 | 0.46 |
| 21 | 48 | 1.79 | 0 | 0 | 6 | 4.38 | 1.85 | 0.46 |
| 22 | 46 | 1.93 | 1 | 0 | 6 | 4.38 | 1.85 | 0.46 |
| 23 | 46 | 1.79 | 0 | 0 | 6 | 4.38 | 1.85 | 0.50 |
| 24 | 46 | 1.80 | 0 | 0 | 6 | 4.38 | 1.85 | 0.50 |

</details>

## Self-improvement

Policy changes made by the meta agent:

| Round | Change | Why |
|---|---|---|
| 5 | complexity_penalty: 0.04 → 0.052, submit_threshold: 1 → 1.2, max_depth: 5 → 4 | 5/9 recent submissions failed out-of-sample: simplify and raise the bar |
| 8 | immigrant_frac: 0.15 → 0.25 | no progress for 3 rounds: inject random immigrants |
| 10 | complexity_penalty: 0.052 → 0.0676, submit_threshold: 1.2 → 1.4 | 2/4 recent submissions failed out-of-sample: simplify and raise the bar |
| 11 | immigrant_frac: 0.25 → 0.35 | no progress for 3 rounds: inject random immigrants |
| 13 | submit_threshold: 1.4 → 1.55 | 5/6 recent submissions were real but not significant after multiple-testing deflation: submit fewer, stronger candidates |
| 14 | immigrant_frac: 0.35 → 0.45 | no progress for 3 rounds: inject random immigrants |
| 17 | immigrant_frac: 0.45 → 0.36, submit_threshold: 1.55 → 1.7 | search is improving again: exploit more; 3/3 recent submissions were real but not significant after multiple-testing deflation: submit fewer, stronger candidates |
| 20 | immigrant_frac: 0.36 → 0.46, submit_threshold: 1.7 → 1.85 | no progress for 3 rounds: inject random immigrants; 3/3 recent submissions were real but not significant after multiple-testing deflation: submit fewer, stronger candidates |
| 23 | immigrant_frac: 0.46 → 0.5 | no progress for 3 rounds: inject random immigrants |

Variation-operator success rates learned by the research agent (posterior mean):

| Operator | After round 1 | Now |
|---|---|---|
| wrap_smooth | 0.50 | 0.28 |
| window | 0.50 | 0.27 |
| combine | 0.50 | 0.26 |
| crossover | 0.50 | 0.21 |
| point | 0.50 | 0.19 |
| subtree | 0.50 | 0.17 |
| hoist | 0.50 | 0.14 |
| random | 0.55 | 0.11 |
| wrap_normalise | 0.50 | 0.10 |

Most-favoured primitives (grammar priors): `ts_min` ×7.50, `ts_mean` ×7.37, `ts_decay` ×7.37, `ts_sum` ×4.69, `ts_std` ×3.37, `cs_rank` ×3.24, `ts_delta` ×1.87, `ts_zscore` ×1.36

## Agent communication

| Topic | Messages |
|---|---|
| data.report | 1 |
| evaluation.completed | 25 |
| factor.accepted | 6 |
| factor.rejected | 30 |
| hypothesis.proposed | 25 |
| library.updated | 5 |
| meta.policy | 9 |
| portfolio.updated | 5 |
| round.completed | 25 |
| round.start | 25 |
| validation.requested | 17 |

Agent errors isolated by the bus: 0. Full audit trail: `messages.jsonl`.

## Caveats

- Backtests assume execution at the close after the signal with a flat cost per unit traded; large books need an impact model and capacity analysis.
- Delisting returns are not modelled (missing returns contribute zero).
- Point-in-time correctness of extra data columns is the data provider's responsibility.
- Statistical acceptance controls false discoveries; it cannot guarantee future performance.

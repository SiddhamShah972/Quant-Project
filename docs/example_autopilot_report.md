# AlphaSwarm autopilot

State `runs/autopilot_replay` · cycles completed 126 · data through 2025-08-01 · mode replay (walk-forward simulation)

## Live paper track record

Positions are decided at each close by the portfolio in force at that time and valued on later data only, so this record is fully out-of-sample: it is the honest measure of the whole autonomous process.

`▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▂▂▂▂▂▃▃▃▃▃▃▃▃▃▃▄▄▄▄▄▄▄▄▄▅▅▅▅▅▅▅▆▆▆▆▆▆▆▆▆▆▇▇▇█`

| Days | Net Sharpe | Sharpe 63d | Total return | Ann. return | Ann. vol | Max DD | Current DD | Hit rate | Costs paid |
|---|---|---|---|---|---|---|---|---|---|
| 1249 | 4.00 | 7.68 | 97.3% | 13.8% | 3.4% | -1.9% | 0.0% | 60% | 12.53% |

From 2020-10-16 to 2025-07-30. Daily detail: `track_record.csv`.

## Portfolio in force

Version **16**, deployed 2025-07-04 (challenger holdout Sharpe 4.19 vs champion 4.15). Method `icir`, half-life 0.0, risk scale 1.0.

| Factor | Weight |
|---|---|
| `cs_zscore(ts_decay(ts_mean(returns, 60), 40))` | 0.055 |
| `ts_decay(ts_max(ts_min(returns, 10), 5), 60)` | 0.071 |
| `neg(ts_decay(ts_max(returns, 20), 10))` | 0.059 |
| `neg(ts_decay(grp_demean(ts_zscore(returns, 10)), 40))` | 0.108 |
| `neg(ts_max(cs_zscore(returns), 10))` | 0.089 |
| `ts_sum(ts_min(ts_mean(returns, 20), 40), 5)` | 0.064 |
| `ts_max(ts_min(ts_min(returns, 3), 10), 60)` | 0.054 |
| `neg(grp_demean(div(vwap, ts_min(returns, 40))))` | 0.032 |
| `ts_mean(ts_min(ts_mean(returns, 20), 60), 60)` | 0.048 |
| `neg(ts_decay(ts_max(returns, 3), 3))` | 0.120 |
| `neg(ts_max(ts_delta(returns, 10), 10))` | 0.078 |
| `ts_max(ts_min(cs_zscore(returns), 10), 40)` | 0.068 |
| `ts_min(ts_delay(grp_demean(returns), 60), 60)` | 0.051 |
| `neg(slog(ts_delta(ts_decay(returns, 5), 40)))` | 0.103 |

Research: 21 runs, cadence every 5 cycles (adaptive), last run 3 cycles ago. Library: 14 active, 1 retired. Hypotheses ever tested: 8640; validation trials: 246.

## Deployments

| Cycle | Date | Action | Version | Reason |
|---|---|---|---|---|
| 0 | 2020-10-16 | promoted | 1 | first portfolio |
| 2 | 2020-11-13 | promoted | 2 | challenger holdout Sharpe 4.19 vs champion 4.07 |
| 7 | 2021-01-22 | promoted | 3 | challenger holdout Sharpe 3.46 vs champion 3.46 |
| 17 | 2021-06-11 | promoted | 4 | challenger holdout Sharpe 4.11 vs champion 3.01 |
| 19 | 2021-07-09 | promoted | 5 | challenger holdout Sharpe 3.94 vs champion 3.80 |
| 24 | 2021-09-17 | promoted | 6 | challenger holdout Sharpe 3.12 vs champion 3.05 |
| 26 | 2021-10-15 | promoted | 7 | challenger holdout Sharpe 3.30 vs champion 2.98 |
| 61 | 2023-02-17 | promoted | 8 | challenger holdout Sharpe 5.43 vs champion 5.37 |
| 66 | 2023-04-28 | promoted | 9 | challenger holdout Sharpe 4.95 vs champion 5.04 |
| 71 | 2023-07-07 | promoted | 10 | challenger holdout Sharpe 4.94 vs champion 4.65 |
| 76 | 2023-09-15 | promoted | 11 | challenger holdout Sharpe 4.76 vs champion 4.70 |
| 81 | 2023-11-24 | promoted | 12 | challenger holdout Sharpe 4.20 vs champion 4.23 |
| 83 | 2023-12-22 | promoted | 13 | champion has retired factors ['neg(ts_max(ts_max(returns, 60), 40))'] |
| 88 | 2024-03-01 | promoted | 14 | challenger holdout Sharpe 4.92 vs champion 4.92 |
| 118 | 2025-04-25 | promoted | 15 | challenger holdout Sharpe 3.83 vs champion 3.80 |
| 123 | 2025-07-04 | promoted | 16 | challenger holdout Sharpe 4.19 vs champion 4.15 |

## Research runs

| Cycle | Date | Triggers | Accepted | Library | Challenger holdout SR | Champion holdout SR |
|---|---|---|---|---|---|---|
| 0 | 2020-10-16 | bootstrap, scheduled | 1 | 1 | 3.53 | – |
| 2 | 2020-11-13 | library_thin | 0 | 1 | 4.19 | 4.07 |
| 7 | 2021-01-22 | library_thin | 0 | 1 | 3.46 | 3.46 |
| 17 | 2021-06-11 | library_thin | 2 | 3 | 4.11 | 3.01 |
| 19 | 2021-07-09 | library_thin | 0 | 3 | 3.94 | 3.80 |
| 24 | 2021-09-17 | library_thin | 1 | 4 | 3.12 | 3.05 |
| 26 | 2021-10-15 | library_thin | 1 | 5 | 3.30 | 2.98 |
| 31 | 2021-12-24 | scheduled | 0 | 5 | 3.44 | 3.69 |
| 41 | 2022-05-13 | scheduled | 1 | 6 | 4.91 | 5.96 |
| 46 | 2022-07-22 | scheduled | 1 | 7 | 4.68 | 5.67 |
| 51 | 2022-09-30 | scheduled | 0 | 7 | 5.41 | 5.93 |
| 61 | 2023-02-17 | scheduled | 1 | 8 | 5.43 | 5.37 |
| 66 | 2023-04-28 | scheduled | 2 | 10 | 4.95 | 5.04 |
| 71 | 2023-07-07 | scheduled | 1 | 11 | 4.94 | 4.65 |
| 76 | 2023-09-15 | scheduled | 1 | 12 | 4.76 | 4.70 |
| 81 | 2023-11-24 | scheduled | 0 | 12 | 4.20 | 4.23 |
| 83 | 2023-12-22 | factor_retired | 0 | 11 | 4.48 | 4.18 |
| 88 | 2024-03-01 | scheduled | 0 | 11 | 4.92 | 4.92 |
| 98 | 2024-07-19 | scheduled | 0 | 11 | 4.55 | 4.91 |
| 118 | 2025-04-25 | scheduled | 2 | 13 | 3.83 | 3.80 |
| 123 | 2025-07-04 | scheduled | 1 | 14 | 4.19 | 4.15 |

## Monitoring events

- cycle 83 (2023-12-22): **retired** `neg(ts_max(ts_max(returns, 60), 40))` live decay: recent Sharpe significantly below expectation for 3 consecutive cycles

## Recent cycles

| Cycle | Data date | New days | Research | Deployment | Orders (L/S) | Realised days | Live SR | Scale | Secs |
|---|---|---|---|---|---|---|---|---|---|
| 111 | 2025-01-17 | 10 | – | kept | 117/120 | 10 | 3.90 | 1.00 | 1.8 |
| 112 | 2025-01-31 | 10 | – | kept | 119/118 | 10 | 3.86 | 1.00 | 1.7 |
| 113 | 2025-02-14 | 10 | – | kept | 119/117 | 10 | 3.82 | 1.00 | 1.8 |
| 114 | 2025-02-28 | 10 | – | kept | 117/118 | 10 | 3.85 | 1.00 | 1.5 |
| 115 | 2025-03-14 | 10 | – | kept | 113/122 | 10 | 3.85 | 1.00 | 1.5 |
| 116 | 2025-03-28 | 10 | – | kept | 116/117 | 10 | 3.85 | 1.00 | 1.6 |
| 117 | 2025-04-11 | 10 | – | kept | 120/112 | 10 | 3.81 | 1.00 | 1.7 |
| 118 | 2025-04-25 | 10 | scheduled: 2 new | promoted | 116/115 | 10 | 3.82 | 1.00 | 38.5 |
| 119 | 2025-05-09 | 10 | – | kept | 114/116 | 10 | 3.82 | 1.00 | 1.8 |
| 120 | 2025-05-23 | 10 | – | kept | 115/114 | 10 | 3.83 | 1.00 | 1.9 |
| 121 | 2025-06-06 | 10 | – | kept | 116/114 | 10 | 3.80 | 1.00 | 1.7 |
| 122 | 2025-06-20 | 10 | – | kept | 115/113 | 10 | 3.88 | 1.00 | 1.9 |
| 123 | 2025-07-04 | 10 | scheduled: 1 new | promoted | 114/112 | 10 | 3.95 | 1.00 | 40.3 |
| 124 | 2025-07-18 | 10 | – | kept | 113/112 | 10 | 3.94 | 1.00 | 2.1 |
| 125 | 2025-08-01 | 10 | – | kept | 110/115 | 10 | 4.00 | 1.00 | 2.1 |

Latest orders: `outbox/latest_targets.csv` (manifest `outbox/latest_orders.json`). Per-run research reports: `research/cycle_*/report.md`. Audit trails: `pipeline.jsonl`, `messages.jsonl`.
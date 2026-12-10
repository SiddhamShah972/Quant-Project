# AlphaSwarm real-time engine

State `runs/demo_live` · bars processed 250 · last bar 2022-09-16 · 300 assets

## Latency

Decision path = bar arrival to orders written (validation, history update, P&L booking, scoring, orders). Housekeeping (monitoring, research scheduling, checkpoint) runs after the orders are out.

| Bars | Decision p50 | p95 | p99 | max | Housekeeping p50 | p99 |
|---|---|---|---|---|---|---|
| 250 | 0.44 ms | 5.99 ms | 8.03 ms | 19.17 ms | 1.01 ms | 10023.83 ms |

## Live paper track record

`▂▂▁▂▂▁▂▂▂▂▂▁▁▂▂▁▁▁▁▂▃▂▂▁▁▁▁▁▁▂▃▃▃▃▄▅▅▆▆▆▆▆█▇▇▆▆▆▇▇▆▆▆▆▇▆▆▆▇▇`

| Bars | Net Sharpe | Total return | Max DD | Hit rate | Costs |
|---|---|---|---|---|---|
| 223 | 1.05 | 13.2% | -7.7% | 54% | 1.10% |

## Execution (fills from the OMS) - simulated broker

| Fills | Notional | Slippage vs decision price | Commission | Effective cost | Assumed | Learned |
|---|---|---|---|---|---|---|
| 4086 | 21,947,540 | 4.88 bps | 0.00 bps | 4.88 bps | 5.00 bps | 4.89 bps |

Reconciliation: positions match the latest orders (gap 0.00% of capital, 3 names).

## Portfolio in force

Version **6** since 2022-08-09 (refit on newer data: challenger holdout Sharpe 1.11 vs champion 1.11).

| Factor | Weight |
|---|---|
| `ts_min(cs_rank(returns), 40)` | 0.071 |
| `neg(ts_std(returns, 10))` | 0.071 |
| `neg(ts_max(ts_max(returns, 10), 40))` | 0.071 |
| `ts_mean(ts_decay(returns, 60), 20)` | 0.071 |
| `ts_min(ts_max(ts_min(returns, 20), 60), 5)` | 0.071 |
| `neg(ts_std(ts_max(returns, 5), 10))` | 0.071 |
| `neg(ts_decay(ts_min(ts_std(returns, 3), 40), 40))` | 0.071 |
| `neg(sub(returns, ts_min(returns, 40)))` | 0.071 |
| `ts_max(cs_zscore(ts_min(returns, 60)), 40)` | 0.071 |
| `sub(cs_rank(ts_mean(ts_decay(returns, 10), 20)), cs_rank(ts_max(cs_rank(returns), 10)))` | 0.071 |
| `ts_min(ts_min(ts_decay(returns, 10), 40), 60)` | 0.071 |
| `sub(cs_rank(ts_mean(ts_decay(returns, 60), 60)), cs_rank(ts_max(cs_rank(returns), 10)))` | 0.071 |
| `ts_decay(ts_min(ts_sum(returns, 3), 10), 20)` | 0.071 |
| `neg(ts_decay(ts_min(ts_std(returns, 5), 20), 40))` | 0.071 |

## Events

- bar 2 (2021-10-05): **research** {'triggers': ['bootstrap', 'scheduled'], 'accepted': 14, 'hypotheses': 945, 'seconds': 20.7, 'decision': 'none', 'challenger_test_sharpe': 0.45065241255571536, 'champion_test_sharpe': None}
- bar 22 (2021-11-02): **research** {'triggers': ['scheduled'], 'accepted': 0, 'hypotheses': 420, 'seconds': 9.0, 'decision': 'promoted', 'challenger_test_sharpe': 0.7010866353579522, 'champion_test_sharpe': None}
- bar 22 (2021-11-02): **promoted** {'version': 1, 'reason': 'first portfolio', 'test_sharpe': 0.7010866353579522}
- bar 26 (2021-11-08): **cost_model_updated** {'measured_bps': 4.292, 'learned_bps': 4.8, 'assumed_bps': 5.0, 'fills': 79}
- bar 62 (2021-12-28): **research** {'triggers': ['scheduled'], 'accepted': 0, 'hypotheses': 416, 'seconds': 8.5, 'decision': 'promoted', 'challenger_test_sharpe': 0.8558539326069896, 'champion_test_sharpe': 0.8530928729204498}
- bar 62 (2021-12-28): **promoted** {'version': 2, 'reason': 'refit on newer data: challenger holdout Sharpe 0.86 vs champion 0.85', 'test_sharpe': 0.8558539326069896}
- bar 142 (2022-04-19): **research** {'triggers': ['scheduled'], 'accepted': 1, 'hypotheses': 423, 'seconds': 9.9, 'decision': 'promoted', 'challenger_test_sharpe': 0.966968678062051, 'champion_test_sharpe': 0.7177285170366202}
- bar 142 (2022-04-19): **promoted** {'version': 3, 'reason': "champion has retired factors ['sub(cs_rank(ts_mean(ts_decay(returns, 60), 10)), cs_rank(ts_max(ts_max(returns, 10), 40)))']", 'test_sharpe': 0.966968678062051}
- bar 162 (2022-05-17): **research** {'triggers': ['scheduled'], 'accepted': 1, 'hypotheses': 421, 'seconds': 10.1, 'decision': 'promoted', 'challenger_test_sharpe': 1.1350420830849668, 'champion_test_sharpe': 1.1245279073276933}
- bar 162 (2022-05-17): **promoted** {'version': 4, 'reason': 'new factor set: challenger holdout Sharpe 1.14 vs champion 1.12', 'test_sharpe': 1.1350420830849668}
- bar 182 (2022-06-14): **research** {'triggers': ['scheduled'], 'accepted': 0, 'hypotheses': 414, 'seconds': 10.4, 'decision': 'promoted', 'challenger_test_sharpe': 1.2338833856266427, 'champion_test_sharpe': 1.2067667725162645}
- bar 182 (2022-06-14): **promoted** {'version': 5, 'reason': 'refit on newer data: challenger holdout Sharpe 1.23 vs champion 1.21', 'test_sharpe': 1.2338833856266427}
- bar 222 (2022-08-09): **research** {'triggers': ['scheduled'], 'accepted': 0, 'hypotheses': 417, 'seconds': 9.7, 'decision': 'promoted', 'challenger_test_sharpe': 1.1098904414349657, 'champion_test_sharpe': 1.1098904414349657}
- bar 222 (2022-08-09): **promoted** {'version': 6, 'reason': 'refit on newer data: challenger holdout Sharpe 1.11 vs champion 1.11', 'test_sharpe': 1.1098904414349657}
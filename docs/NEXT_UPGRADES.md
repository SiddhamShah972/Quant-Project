# The next three upgrades

Written as precise specs so that any coding agent (Antigravity, Claude Code, ...) builds them the same way.
Read `AGENTS.md` first; its rules apply to all three. Do them **in order**: each one makes the next one's
results trustworthy. One branch per upgrade, full test suite green before each commit.

## Why these three

Research runs on 5–6 years of real NSE data (500 stocks) found no factor that survives out of sample: the
best formulas reach a train Sharpe of about 2.2 and all fail validation (low deflated Sharpe, weak
out-of-sample, decay). The search is not the bottleneck. The data is: (1) the stock list has a look-ahead
bias, (2) every signal comes from the same price/volume data everyone sees, (3) the history is short and
fast-trading signals die under Indian costs. ML (a later upgrade 4) only pays off once these are fixed.

---

## Upgrade 1: point-in-time stock universe (remove look-ahead bias)

### The problem

`alphaswarm/data/nse.py`, in `import_nse`, around line 320:

```python
if top and "turnover" in df.columns:
    liquid = df.groupby("ticker")["turnover"].median().nlargest(top).index
```

This keeps the 500 stocks with the highest median turnover **over the whole history, future included**.
A company that only became large and liquid in 2025 is in the 2021 universe, so the backtest "knew" which
stocks would succeed. `min_days` (drop stocks with fewer than N sessions in the whole file) has the same
problem in a milder form: it removes stocks that listed late or were delisted, i.e. survivorship bias.

The engine already has a correct point-in-time universe: `build_universe` / `universe_mask` in
`alphaswarm/data/panel.py` (trailing average traded value, `top_n`, `min_history`, `min_dollar_volume`;
row `t` uses data up to `t` only). The import pre-filter defeats it.

### What to build

1. In `import_nse`, replace the whole-history `top` filter with a **point-in-time pre-filter**: compute, for
   every day, the trailing average turnover (window = `adv_window`, e.g. 63 sessions, past data only), rank
   stocks each day, and keep every stock that was **ever** in the daily top `top` on that trailing measure.
   This keeps the file small but cannot drop a stock the point-in-time universe could have chosen. Keep the
   `top` argument's meaning documented as "ever among the N most traded, measured point-in-time".
2. Replace `min_days` filtering with a much smaller default (e.g. 20 sessions, enough to drop junk tickers)
   and rely on `universe.min_history` for "trade a stock only after N days of history".
3. Keep the full history of stocks that stopped trading (delisted, suspended, merged). Their rows simply end;
   `forward_returns` gives NaN after the last price. Document that a delisting return is not modelled
   (limitation, mention in the report notes).
4. In `configs/nse.toml` add a `[universe]` section so the tradable set is chosen point-in-time by the engine:
   `top_n = 300`, `adv_window = 63`, `min_history = 250`, `min_price = 0.0`, and a `min_dollar_volume`
   (average daily traded value in rupees; start with `5e7`, i.e. ₹5 crore, and explain the choice in a comment).
   **Why `min_price = 0`:** the importer back-adjusts prices for splits and bonuses, so a stock that traded at
   ₹40 before a later 1:5 split shows ₹8 in the file. A price floor on *adjusted* prices would drop it from the
   past universe because of a split that had not happened yet: look-ahead. Traded value (volume × close) does
   not change under the adjustment (volume is scaled the other way), so `min_dollar_volume` is safe and already
   removes illiquid penny stocks.
6. The import pre-filter must use **the same liquidity measure as `universe_mask`** (volume × close, missing
   days counted as 0, same `adv_window`), so the pre-filter can never drop a stock the engine's universe
   would have picked. Warn if `top` is smaller than `[universe].top_n`.
7. `fetch-nse` and `import-nse`: update help texts and the README section "NSE India: free, official data".

### Tests (add to `tests/test_nse.py`)

- A stock that is tiny for the first half of a hand-made dataset and large in the second half must **not**
  be tradable in the first half, and must be in the file.
- **Truncation test:** import the same files with and without the last 100 days; the universe mask for every
  day before the cut must be identical. Put a **1:5 split in the last 100 days** of one stock, so the test
  also proves that back-adjustment cannot change the past universe.
- A stock that stops trading halfway (delisting) stays in the output with its history.
- The existing tests keep passing.

### Done when

- Full suite green. A run on real data (`fetch-nse --years 5` then `run --rounds 40`) completes, and the
  report is compared with the previous run's numbers in the explanation to the owner (expect results to get
  *worse*: that is the bias leaving, not a bug).

---

## Upgrade 2: Indian market data that price/volume does not contain

### Goal

Add free, official NSE data as new fields the factor search can use. Extra numeric columns in the data table
already become searchable fields automatically (`alphaswarm/data/loaders.py`, "any extra numeric columns"),
so most of the work is downloading, validating and aligning the data **by date with no look-ahead**.

### Sources, in priority order

Before building each one, **verify with a single request** that the file exists on
`https://nsearchives.nseindia.com` for an old date and a recent date, for free, without login or cookies.
If a source is only available through `www.nseindia.com/api/...` (needs session cookies) or only for recent
days, **skip it and say so**; do not scrape around protections.

1. **Delivery data (already downloaded).** `delivery_pct` exists from late 2019 in the full bhavcopy. Add a
   derived field `delivery_value = turnover * delivery_pct / 100`. Optionally backfill delivery before 2019
   from the security-wise delivery files (`archives/equities/mto/MTO_DDMMYYYY.DAT`), if they verify.
2. **Per-stock F&O data** from the F&O bhavcopy (classic `content/historical/DERIVATIVES/YYYY/MON/foDDMONYYYYbhav.csv.zip`
   up to July 2024, UDiFF afterwards, check the exact names). For each stock with futures: total futures
   open interest and its change, put/call open-interest ratio from options. Stocks without F&O get NaN.
3. **Participant-wise open interest** (`content/nsccl/fao_participant_oi_DDMMYYYY.csv`, verify): FII, DII,
   client and pro long/short positions in index and stock futures and options. This is market-wide (one value
   per day), so add it as context fields broadcast to every stock, named with a `mkt_` prefix.
4. **F&O ban list** (`archives/fo/sec_ban/fo_secban_DDMMYYYY.csv`, verify): a 0/1 field `in_fo_ban`.

Leave shareholding/pledge data (XBRL filings) and FII/DII cash flows out of this upgrade unless a free
historical archive file is verified; note them as future work.

### Rules specific to this upgrade

- **Timing:** each value is dated with the session it describes and must have been published by that
  evening. The engine trades with `delay = 1` (next session), so data for day `t` used at `t + 1` is fine.
  If a file is published later than the evening (e.g. next morning), shift it by one more day and say why
  in a comment.
- Downloads follow the same pattern as `nse_fetch.py`: cache, holiday handling, `_looks_right`/`_is_for`
  style checks that the file is the right kind and the right date, polite pauses, size limits, resume.
- A new flag `fetch-nse --extras fo,participants,ban` (default: none, so existing behaviour is unchanged),
  and the importer merges them into the table by (date, ticker).
- Market-wide `mkt_` fields are the same for every stock on a day, so a pure cross-sectional rank of them is
  constant and useless. Make sure the grammar (`alphaswarm/expr/grammar.py`) only uses `mkt_` fields where
  they can matter (e.g. multiplied with or as a condition on a stock-level field), or exclude them from the
  search and document them as inputs for the later ML upgrade. Choose one and explain why.

### Tests

- Hand-made small files in each real layout (classic and UDiFF F&O bhavcopy, participant OI, ban list):
  parsed values, holidays, a wrong-date file rejected, an HTML error page rejected.
- **No look-ahead:** the value used on day `t` comes from the file dated `t` or earlier.
- Merged table: stocks without F&O have NaN, not 0.

### Done when

- Full suite green. **Ablation on real data:** a research run with the new fields and one without, same seed
  and rounds; report both honestly (accepted factors, validation and holdout Sharpe, active return vs the
  market). New data that does not help is a valid result.

---

## Upgrade 3: longer history, slower trading, several test periods

### 3a. Longer history

`fetch-nse --years 15` already works back to the 1990s with the classic bhavcopy (prices only before 2019:
`vwap` and `delivery_pct` are NaN there unless Upgrade 2 backfills delivery). Check that it runs end to end on
15 years: corporate actions (`Bc*.csv` / PR archives) may be missing or in other layouts in old years; the
gap safety net in `adjust_for_corporate_actions` must still catch splits; log any years with problems.
Make sure memory stays reasonable on a laptop (the owner has 16 GB-class Windows machine): report the
table size and peak memory.

### 3b. Rebalance every k days

Add `BacktestConfig.rebalance_every: int = 1` (default 1 = today's behaviour, unchanged). With `k > 1`, the
target weights are recomputed only every `k` sessions and held in between, so costs are paid only on
rebalance days. It must be applied consistently in:

- `Backtester` (factor backtests) and `portfolio_run` / `book_weights` (`alphaswarm/analytics/portfolio.py`),
- the long-only path (`long_only_weights`) and the risk overlay (`apply_risk`),
- the real-time engine (`alphaswarm/realtime.py`): only send new orders on rebalance days, keep the existing
  `rebalance_threshold` logic,
- `validate()` in `config.py` (`rebalance_every >= 1`), and `configs/nse.toml` (try 5 = weekly, explain).

The embargo between train / validation / holdout (`SplitConfig.embargo`) must be at least `rebalance_every`
plus the signal's look-back where relevant; check and enforce it in `validate()`.

### 3c. Several out-of-sample test periods

One final holdout of ~1.5 years can pass or fail by luck. Add a walk-forward evaluation: split the history
into K sequential test windows (e.g. yearly); for each window, run research using **only data before it**
(plus the embargo), freeze the portfolio, and measure it on that window. Report every window's net Sharpe,
return, active return vs the equal-weight market and max drawdown, plus how many windows were positive.

**First check `alphaswarm/autopilot.py`**: its replay mode (`autopilot.replay`, `replay_start_days`,
`replay_step_days`) is already a walk-forward simulation. Reuse it if it fits instead of writing a second
mechanism; if you build a new command (`alphaswarm walkforward`), share code with it.

### 3d. Judge factors the way they will be traded (long-only)

With `portfolio.long_only = true` (the owner's NSE setup), each factor is still evaluated and accepted as a
**long-short, dollar-neutral** book (`Backtester`, critic, report "Execution" row), and only the final
portfolio is long-only. A factor whose edge sits mostly in the short side passes the critic but cannot be
traded in a demat account. When `long_only` is on, also compute each factor's **long-only active return**:
hold the top `top_fraction` with `long_only_weights` (`alphaswarm/analytics/backtest.py`), subtract the
equal-weight universe benchmark (`benchmark_run`), and add a critic check that this active series is positive
on validation, with its Sharpe and deflated Sharpe shown in the report. This adds a check; it must not replace
or loosen any existing one (AGENTS.md rule 2). Default behaviour with `long_only = false` is unchanged.

### Tests

- `rebalance_every = 1` gives results identical to before (regression test on a fixed seed).
- With `k = 5`, weights only change every 5 sessions and turnover/costs fall accordingly.
- Walk-forward: each fold's research uses no data from its test window (truncation test).
- Long-only check: a factor whose profit comes only from shorting the bottom names is rejected when
  `long_only = true` and accepted as before when it is false.

### Done when

- Full suite green. On real data, 10+ years, weekly rebalancing, walk-forward: a report with the per-window
  table, explained honestly to the owner.

---

## Upgrade 4 (later, not part of this batch): machine learning

Only after 1–3. A walk-forward gradient-boosted ranker that combines the accepted factors, the Upgrade 2 data
and market regime features, as a fourth combination method next to `equal` / `icir` / `mvo`, behind the same
critic and holdout. Plus a regime model and a better-briefed Claude researcher. Design to be agreed with the
owner first. Comes after Upgrades 5–7 (`docs/PRACTICAL_UPGRADES.md`), which make the project usable
for real investing first.

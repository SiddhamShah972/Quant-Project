# Making AlphaSwarm useful for real investing (Upgrades 5–7)

Read `AGENTS.md` first; every rule there applies. These upgrades come **before** Upgrade 4 (ML).

## Why

After Upgrades 1–3 the research is honest, but on real NSE data it has found no edge: 0 factors accepted on 6
years, and 13 of 13 walk-forward windows on 15 years held the market. A research engine that says "no" every
time does nothing for the owner's money. These upgrades turn it into a tool the owner opens **every week** to make
real decisions, whatever the research finds:

- **Upgrade 5: the weekly routine.** One command takes the latest official NSE data and the owner's actual
  holdings, and prints exactly what to buy and sell, in whole shares, with every Indian charge counted. It also
  keeps an automatic paper track record on real data, so any strategy earns trust before real money.
- **Upgrade 6: an evidence-based core portfolio.** Test the few stock-selection styles with decades of
  published evidence (momentum, low volatility, quality/value proxies) through the same critic and walk-forward.
  If one beats the market after costs, it becomes the strategy. If none does, the tool says plainly:
  "buy a low-cost index fund". That answer is also useful.
- **Upgrade 7: a check-up of the owner's real portfolio.** Risk, concentration, drawdown, and return vs Nifty
  50 for the holdings the owner already has.

Do them in order, one branch each (`upgrade-5-weekly`, `upgrade-6-core`, `upgrade-7-checkup`).

---

## Upgrade 5: the weekly routine (`alphaswarm today`)

### 5a. Real Indian charges

`cost_bps` is one flat number. For real orders the owner needs the actual rupee charges of a **delivery
(CNC) trade on NSE**. Add `ChargesConfig` in `config.py` (section `[charges]`) with these fields, defaults as
below, each with a comment saying where the rate comes from and that it must be checked against the broker's
contract note:

| Field | Default | Applies to |
|---|---|---|
| `brokerage_pct` / `brokerage_max` | 0.0 / 0.0 (most discount brokers charge 0 for delivery) | both sides |
| `stt_pct` | 0.1% | buy and sell, on value |
| `exchange_pct` | 0.00297% (NSE transaction charge) | both sides |
| `sebi_per_crore` | ₹10 | both sides |
| `stamp_pct` | 0.015% | buy only |
| `gst_pct` | 18% | on brokerage + exchange + SEBI charges |
| `dp_per_sell` | ₹15.93 (per scrip, per day sold, incl. GST; check the broker) | sell only |

- Write a pure function `trade_charges(side, value, cfg) -> dict` (all components and the total, in rupees),
  in a new module `alphaswarm/charges.py`. Test it against a contract-note example written in the test by hand.
- Add `charges_bps(capital, cfg)` that converts the charges of a typical rebalance to bps. Print a warning when
  `backtest.cost_bps` is lower than the real charges plus a slippage allowance. **Do not change `cost_bps`
  defaults** (AGENTS.md rule 9). In `configs/nse.toml`, explain in a comment how the 15 bps compares.
- The DP charge is fixed per sell, so it matters a lot for small accounts. `today` must show it.

### 5b. Holdings in, order sheet out

New command:

```
alphaswarm today --config configs/nse.toml --state runs/nse-live --holdings my_holdings.csv --cash 25000
```

Steps:
1. **Update data:** run the same incremental download as `fetch-nse` (cache, polite, never re-fetching a
   file) for sessions since the last one in the data file, then import. If NSE has not published today's file
   yet, say so and use the last available session. Never use a file dated in the future.
2. **Read holdings:** a CSV with `ticker,quantity` (optional `avg_price`). Also accept a broker holdings export:
   detect the column names case-insensitively (`Instrument`/`Symbol`/`Tradingsymbol`, `Qty`/`Quantity`/`Qty.`).
   Ask the owner for one real export file and add a hand-written test that copies its **layout** (made-up
   numbers). Reject unknown tickers with a clear message, never guess. Treat the file as untrusted (size limit,
   no eval).
3. **Targets:** `generate_targets` for the latest session (`drift=False`), with capital = holdings value at the
   last close + cash.
4. **Order sheet:** convert target weights to **whole shares**, never spending more than the available cash
   after charges (sells first, then buys; round buys down, then use the leftover cash greedily on the most
   under-weight names). Skip trades smaller than `[charges].min_trade_value` (new field, default ₹2,000) because
   the fixed charges would eat them. Print and write `orders_YYYY-MM-DD.csv`: ticker, side, shares, price used,
   value, charges, the reason (rebalance / exit / new). Write the summary: total buys, total sells, total charges,
   cash left, number of holdings after.
5. **Hold days:** on days that are not the weekly rebalance day, print "No trades today. Next rebalance:
   <date>" and still show the portfolio value.
6. **No strategy:** if the library has no accepted factors, `today` must say so in the first line and give the
   honest fallback: "No tested edge. The evidence-based choice is a broad, low-cost index fund. Here are the
   orders to move toward an equal-weight portfolio of the universe" only when `--fallback equal-weight` is
   passed (off by default). Never present untested factors as a recommendation.

Every `today` run appends to `<state>/today_log.jsonl`: date, data date, holdings value, orders, charges. Use
atomic writes.

### 5c. Automatic paper track record on real data

`alphaswarm today --paper` does the same without holdings: it keeps a **virtual** portfolio in
`<state>/paper_book.json` (start capital from `--capital`, default ₹10 lakh). It fills the orders at the next
session's close (`delay = 1`), charges the real fees from 5a, and appends daily net value to
`<state>/paper_track.csv`. Running it every evening builds a forward, out-of-sample record that no backtest can
fake. `alphaswarm status --state ...` shows it: return, max drawdown, charges paid, vs the equal-weight market
and vs Nifty 50 (if the index file is available; otherwise the equal-weight universe).

Add `docs/WINDOWS_SCHEDULE.md`: how to run `alphaswarm today --paper` every weekday at 19:30 with Windows Task
Scheduler (exact steps, using the `.venv` python path), and how to check its log.

### Tests

- Charges: buy and sell of ₹1,00,000 match a hand-calculated contract note to the paisa; DP charge once per
  scrip per day; GST only on the right components.
- Order sheet: never negative cash; whole shares only; sells before buys; small trades skipped; a stock that
  left the universe is sold; holdings already at target produce no orders.
- Holdings parser: plain CSV, a broker-layout CSV, an unknown ticker rejected, an oversized file rejected.
- Paper book: truncation test (the paper value on day `t` does not change when later data is added); fills use
  the next session's price, never the signal day's.
- `today` on a hold day sends nothing and says when the next rebalance is.

### Done when

Full suite green. On real NSE data: `alphaswarm today --paper` runs for 3 consecutive sessions on the owner's
machine; the report shows its outputs and the charges for a ₹1 lakh and a ₹10 lakh portfolio.

---

## Upgrade 6: evidence-based core portfolio

### Goal

Test a short, fixed list of well-documented styles on 15 years of real NSE data, long-only, monthly and weekly
rebalancing, with the **same** critic and walk-forward. The list is fixed **before** looking at results and
every candidate counts as a trial in the deflated Sharpe (AGENTS.md rule 2: no searching until something
passes).

### Candidates (write them as factor expressions where the grammar allows)

1. **Momentum 12-1:** return over the past ~250 sessions excluding the last ~21.
2. **Momentum 6-1** and a **volatility-adjusted momentum** (return divided by its volatility, the way NSE's
   Momentum indices do it).
3. **Low volatility:** minus 1-year volatility of daily returns.
4. **Momentum + low volatility** combined (equal-weight of their ranks).
5. **Delivery-based quality proxy** from Upgrade 2 (high average delivery %), if the data covers the period.

Add a command `alphaswarm core --config configs/nse.toml --data ... --rebalance monthly|weekly` that evaluates
exactly this list in walk-forward, prints one table (per candidate: net Sharpe, return, max drawdown, active
return vs the equal-weight universe, windows positive, deflated Sharpe, verdict), and saves the passing ones
into the library with `origin = "core"`. Compare each with buying the equal-weight universe and with an index
fund assumption (Nifty 50 return minus 0.2%/year expense ratio, if the index file is available).

### Rules

- Fundamentals (earnings, book value) are not in the data. Do not scrape them. Say in the report that true
  value/quality factors are missing and why.
- The rebalance day, top fraction and universe are fixed in the config before the run; do not tune them on
  the results. If the owner wants to try a second setting, it counts as more trials.

### Tests

- Each candidate expression gives the textbook value on a tiny hand-made panel (e.g. momentum 12-1 skips the
  last month).
- Trial count increases by the number of candidates × settings.

### Done when

Full suite green; the table on 15 years of real data, explained honestly to the owner, including "none passed"
if that is the result.

---

## Upgrade 7: check-up of the owner's real portfolio

`alphaswarm checkup --holdings my_holdings.csv --config configs/nse.toml` prints and writes an HTML page
(same style as `docs/demo/`) with:

- value, weights, the largest positions and sector weights (if `--sectors` is given);
- 1-year volatility, beta to the equal-weight market, max drawdown of the current holdings over the last 3
  years (as if held throughout; say clearly that this is hypothetical);
- concentration warnings (one stock above 15%, one sector above 35%, fewer than 10 stocks);
- for each holding: whether it is in the tradable universe and whether it is in the F&O ban list today;
- the return of the current holdings vs the equal-weight market over 1 and 3 years.

No advice to buy or sell specific stocks in the check-up: it describes risk. Tests on a hand-made holdings file
and panel. Done when the owner runs it on their real holdings and the numbers are checked by hand for two
stocks.

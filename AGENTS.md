# Instructions for AI coding agents (Antigravity, Claude Code, Codex, Cursor, ...)

Read this whole file before changing anything. Then read `docs/NEXT_UPGRADES.md` (Upgrades 1–4) or
`docs/PRACTICAL_UPGRADES.md` (Upgrades 5–7) if your task is one of the planned upgrades. These rules are how the project has been built so far; follow them so the code stays
consistent whichever agent writes it.

## What the project is

AlphaSwarm: a multi-agent system that searches for stock-selection signals ("factors"), rejects the ones that
are likely luck, combines the survivors into a portfolio and runs it in real time with full safety controls.
The owner uses it for their own investing in Indian equities (NSE, long-only, demat account) and as a learning
project. Correctness matters more than features: a backtest that is too optimistic costs real money.

## Layout

| Path | What it holds |
|---|---|
| `alphaswarm/data/` | `panel.py` (MarketPanel, point-in-time universe), `loaders.py` (CSV/Parquet/yfinance), `nse.py` (NSE bhavcopy importer, corporate actions), `nse_fetch.py` (downloader for NSE's official archive), `synthetic.py` |
| `alphaswarm/expr/` | the factor language: `grammar.py`, `ops.py`, `evaluator.py`, numba `kernels.py`, CUDA `gpu.py` |
| `alphaswarm/analytics/` | `backtest.py` (Backtester, splits, long-only weights), `metrics.py` (Sharpe, deflated Sharpe), `portfolio.py`, `risk.py`, `attribution.py` |
| `alphaswarm/agents/` | researcher (genetic), llm_researcher (Claude), evaluator, critic, portfolio, meta, operations |
| `alphaswarm/orchestrator.py` | the research loop (`Swarm`), train / validation / holdout evaluation |
| `alphaswarm/realtime.py`, `autopilot.py`, `live.py` | real-time engine and the automated research → deploy cycle |
| `alphaswarm/execution.py`, `pretrade.py`, `security.py`, `alerts.py` | orders, fills, limits, signing, audit log, alerts |
| `alphaswarm/config.py` | every setting, as dataclasses; validated in `validate()` |
| `alphaswarm/cli.py` | the `alphaswarm` command and all sub-commands |
| `configs/` | TOML configs (`nse.toml` is the one the owner uses) |
| `tests/` | pytest suite; `test_no_lookahead.py` guards against using future data |

## Non-negotiable rules

1. **No look-ahead.** Anything used to decide on day `t` may use data up to `t` only: universe membership,
   normalisation, ranks, model training, thresholds. Selecting stocks, scaling or filtering with statistics
   computed over the whole history is look-ahead. If you are unsure, write a test that truncates the data at
   `t` and checks the answer at `t` does not change (see `tests/test_no_lookahead.py`).
2. **Never weaken the critic to get results.** Do not lower `CriticConfig` thresholds, shorten the holdout,
   drop the deflated-Sharpe check or count fewer trials so that more factors pass. "Nothing passed" is a valid,
   useful result: report it.
3. **Never skip, delete, loosen or mark as expected-failure a test to make the suite pass.** Fix the code.
4. **Core dependencies stay `numpy` and `pandas`.** Anything else (numba, anthropic, yfinance, pyarrow, any ML
   library) is optional: put it under `[project.optional-dependencies]` in `pyproject.toml`, import it inside
   the function that needs it, and give a clear error or a fallback when it is missing.
5. **Every setting goes in `alphaswarm/config.py`** as a dataclass field with a default and a short comment,
   and gets a check in `validate()`. Unknown TOML keys must keep raising an error.
6. **Untrusted input is untrusted.** Downloaded files and user files: limit sizes (see `MAX_BYTES`,
   `MAX_FILE_MB`), never `eval`/`pickle` them, check they are what they claim to be (see `_looks_right` and
   `_is_for` in `nse_fetch.py`), never write outside the target folder.
7. **Atomic writes.** Write to a temp file then `fsutil.replace(tmp, final)`; use `memory.atomic_write_json`
   for JSON state. It must keep working on Windows (the owner runs Windows; files can be locked by antivirus).
8. **Be polite to NSE's servers:** one request at a time, `pause` between requests, browser `HEADERS`,
   retries with backoff, never parallel downloads. Cache what was downloaded; never fetch a file twice.
9. **Defaults must not change behaviour silently.** A new feature is off by default unless the owner asked
   otherwise, and existing configs must give the same results as before.
10. **Real-time path stays fast.** Nothing slow (file syncs, model training, network) on the decision path in
    `realtime.py`; do it in housekeeping or a background thread.

## Code style

- Python 3.11+, `from __future__ import annotations`, type hints on public functions.
- Module docstring explaining *why*, not just *what*. Short comments where a choice is not obvious (e.g. why
  a date is special). No commented-out code.
- `log = logging.getLogger(__name__)`; warnings for data problems the user should know about, info for progress.
- Vectorised numpy over Python loops on (T × N) arrays. Arrays are `float` with `NaN` for missing.
- Match the surrounding code: naming, error classes (`DataQualityError`, `FetchError`, ...), message tone
  (plain English that tells the user what to do next).
- Line length 120. Run `ruff check alphaswarm tests` if ruff is installed.

## How to verify your work (do all of it before saying a task is done)

```bash
pip install -e ".[dev]"
python -m pytest -q                      # the full suite must pass; report the real exit code
python -m pytest tests/test_no_lookahead.py -q
python -m alphaswarm run --rounds 5 --state runs/smoke      # synthetic smoke test
```

- Add tests for every change: the normal case, the edge cases, and for data code a test built from small
  hand-written files that mimic the real ones.
- For data changes, also run on real NSE data (`alphaswarm fetch-nse --years 2`) and look at the output
  summary and warnings.
- Report results honestly: if a test fails or a result is worse, say so with the numbers. Never claim
  something was run if it was not.

## Git

- Work on a branch, one upgrade per branch, small commits with clear messages saying what and why.
- Run the full test suite before every commit.
- Do not commit data (`data/`, `runs/`), secrets, `.env` files or API keys.

## Explaining to the owner

The owner is learning. After each task, explain in plain language what changed, why it matters for
real-money results, how to run it on Windows (PowerShell, `.venv`), and what the honest results were.

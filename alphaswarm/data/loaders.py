"""Load real market data into a :class:`MarketPanel`.

Supported inputs
----------------
* Long ("tidy") tables: one row per (date, ticker) with at least ``close``.
  CSV or Parquet. Optional columns: ``open, high, low, volume, vwap, sector``,
  ``adj_close`` and any extra numeric columns (fundamentals, sentiment, your
  own data), which automatically become fields the agents can use.
* Yahoo Finance via ``yfinance`` (optional dependency) for quick experiments.

Point-in-time responsibility: extra columns must be known *as of* their date
(e.g. fundamentals stamped with the filing/availability date, not the fiscal
period end). The engine guarantees no look-ahead in its own computations but
cannot detect it inside vendor data.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from .panel import DataQualityError, MarketPanel

log = logging.getLogger(__name__)

__all__ = ["from_long_frame", "load_table", "load_yfinance", "safe_ticker", "read_parquet"]

# Tickers end up in order files that people open in spreadsheets and that an OMS parses: no control characters,
# no CSV separators or quotes, and no leading = + - @ (spreadsheet formula injection). Covers exchange
# symbols (BRK.B, BF-B, 005930.KS, ^GSPC, EURUSD=X) and Bloomberg-style names (IBM US Equity).
_SAFE_TICKER = re.compile(r"^[A-Za-z0-9^_][A-Za-z0-9 ._\-^/:=&#*$]{0,39}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def safe_ticker(name) -> bool:
    return isinstance(name, str) and bool(_SAFE_TICKER.match(name)) and not name.endswith(" ")


def _field_name(col: str) -> str:
    """A data column as a factor-language field: a plain identifier (it is also shown to the LLM agent)."""
    name = re.sub(r"[^a-z0-9_]+", "_", col.lower()).strip("_")
    if not name or name[0].isdigit():
        name = "f_" + name
    return name[:40]


def read_parquet(path):
    """``pandas.read_parquet`` that refuses PyArrow versions open to CVE-2023-47248 (code execution on read)."""
    import pandas as pd

    try:
        import pyarrow
    except ImportError:
        pyarrow = None
    if pyarrow is not None:
        parts = []
        for x in pyarrow.__version__.split(".")[:3]:
            parts.append(int(re.match(r"\d*", x).group() or 0))
        if tuple(parts) < (14, 0, 1):
            raise RuntimeError(f"pyarrow {pyarrow.__version__} can execute code from a crafted Parquet file "
                               "(CVE-2023-47248): upgrade to pyarrow>=14.0.1")
    return pd.read_parquet(path)

_ALIASES = {
    "ticker": ("ticker", "symbol", "asset", "permno", "secid", "id", "instrument"),
    "date": ("date", "datetime", "timestamp", "time", "trade_date"),
    "adj_close": ("adj_close", "adj close", "adjclose", "adjusted_close", "close_adj"),
    "sector": ("sector", "industry", "gics_sector", "group"),
}


def _normalise_columns(df):
    df = df.rename(columns={c: str(c).strip().lower().replace(" ", "_") for c in df.columns})
    for canon, names in _ALIASES.items():
        if canon in df.columns:
            continue
        for n in names:
            n = n.replace(" ", "_")
            if n in df.columns:
                df = df.rename(columns={n: canon})
                break
    return df


def from_long_frame(df, sector_map: dict | None = None, max_abs_return: float = 0.8) -> MarketPanel:
    """Build a cleaned panel from a long DataFrame."""
    import pandas as pd

    df = _normalise_columns(df.copy())
    missing = {"date", "ticker"} - set(df.columns)
    if missing:
        raise DataQualityError(f"missing required column(s): {sorted(missing)}")
    if "close" not in df.columns and "adj_close" not in df.columns:
        raise DataQualityError("need a 'close' (or 'adj_close') column")

    df["date"] = pd.to_datetime(df["date"], utc=False, errors="coerce")
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    bad_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    if (df["date"] == df["date"].dt.normalize()).all():  # daily data; intraday bars keep their time
        df["date"] = df["date"].dt.normalize()
    df["ticker"] = df["ticker"].astype(str).str.strip()
    unsafe = ~df["ticker"].map(safe_ticker)
    n_unsafe = 0
    if unsafe.any():
        names = sorted(df.loc[unsafe, "ticker"].unique())
        n_unsafe = len(names)
        log.warning("dropping %d ticker(s) with unsafe names (control characters, separators, quotes or a leading "
                    "= + - @), e.g. %s", n_unsafe, [repr(n) for n in names[:3]])  # repr: never echo raw control codes
        df = df[~unsafe]
    if df.empty:
        raise DataQualityError("no rows left after dropping unsafe ticker names")

    dupes = int(df.duplicated(["date", "ticker"], keep="last").sum())
    if dupes:
        log.warning("dropping %d duplicate (date, ticker) rows (keeping the last)", dupes)
        df = df.drop_duplicates(["date", "ticker"], keep="last")

    # Adjust OHLC with the adjusted close when both are present.
    if "adj_close" in df.columns:
        if "close" in df.columns:
            with np.errstate(divide="ignore", invalid="ignore"):
                factor = df["adj_close"] / df["close"]
            for c in ("open", "high", "low", "vwap"):
                if c in df.columns:
                    df[c] = df[c] * factor
            if "volume" in df.columns:
                df["volume"] = df["volume"] / factor.replace(0, np.nan)
        df["close"] = df["adj_close"]
        df = df.drop(columns=["adj_close"])

    sectors = None
    if "sector" in df.columns:
        last = df.sort_values("date").groupby("ticker")["sector"].last()
        sectors = last.astype(str).to_dict()
        df = df.drop(columns=["sector"])
    if sector_map:
        sectors = {**(sectors or {}), **{str(k): str(v) for k, v in sector_map.items()}}
    if sectors:
        sectors = {k: _CONTROL.sub("", v).strip()[:64] for k, v in sectors.items()}

    value_cols = [c for c in df.columns if c not in ("date", "ticker")]
    numeric = []
    for c in value_cols:
        s = df[c]
        non_null = s.notna() if pd.api.types.is_numeric_dtype(s) else (s.notna() & (s.astype(str).str.strip() != ""))
        if not non_null.any():
            log.info("ignoring empty column %r", c)
            continue
        col = pd.to_numeric(s, errors="coerce")
        # Check numeric parseability over non-empty cells so sparse numeric columns
        # (e.g. F&O fields that are NaN for non-F&O stocks) load as fields while text columns are ignored.
        if col.notna().sum() / non_null.sum() > 0.5:
            name = _field_name(c)
            if name in numeric or (name != c and name in df.columns):
                log.warning("ignoring column %r: its field name %r is taken", c, name)
                continue
            df[name] = col.astype(float)
            numeric.append(name)
        else:
            log.info("ignoring non-numeric column %r", c)

    df = df.sort_values(["date", "ticker"])
    from .panel import normalise_timestamps

    raw_dates = np.array(sorted(df["date"].unique()), dtype="datetime64[ns]")
    dates = normalise_timestamps(raw_dates.astype("datetime64[s]"))
    assets = np.array(sorted(df["ticker"].unique()))
    row_idx = np.searchsorted(raw_dates, df["date"].to_numpy(dtype="datetime64[ns]"))
    col_idx = np.searchsorted(assets, df["ticker"].to_numpy())
    shape = (len(dates), len(assets))
    fields = {}
    for c in numeric:
        arr = np.full(shape, np.nan, dtype=np.float64)
        arr[row_idx, col_idx] = df[c].to_numpy(dtype=np.float64, copy=False)
        fields[c] = arr
    del df, row_idx, col_idx
    groups = group_names = None
    if sectors:
        group_names = sorted(set(sectors.values()))
        code = {g: i for i, g in enumerate(group_names)}
        groups = np.array([code.get(sectors.get(a, ""), -1) for a in assets])

    panel = MarketPanel(dates=dates, assets=assets, fields=fields, groups=groups, group_names=group_names)
    panel.quality["unparseable_dates_dropped"] = bad_dates
    panel.quality["duplicate_rows_dropped"] = dupes
    panel.quality["unsafe_tickers_dropped"] = n_unsafe
    return panel.clean(max_abs_return=max_abs_return)


def load_table(path: str | Path, sector_map_path: str | Path | None = None, **kw) -> MarketPanel:
    """Load a CSV / Parquet long table (``.csv``, ``.csv.gz``, ``.parquet``)."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffixes = "".join(path.suffixes).lower()
    if ".parquet" in suffixes or ".pq" in suffixes:
        df = read_parquet(path)
    else:
        df = pd.read_csv(path)
    sector_map = None
    if sector_map_path:
        sm = _normalise_columns(pd.read_csv(sector_map_path))
        if not {"ticker", "sector"} <= set(sm.columns):
            raise DataQualityError("sector map needs 'ticker' and 'sector' columns")
        sector_map = dict(zip(sm["ticker"].astype(str), sm["sector"].astype(str)))
    return from_long_frame(df, sector_map=sector_map, **kw)


def load_yfinance(tickers: list[str], start: str, end: str | None = None, sector_map: dict | None = None) -> MarketPanel:
    """Download daily bars from Yahoo Finance (requires ``pip install yfinance``).

    Yahoo data is fine for prototyping but is survivorship-biased (only current
    tickers) and occasionally wrong; use vendor data for production decisions.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pip install yfinance to use the yfinance loader") from exc
    import pandas as pd

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, group_by="column")
    if raw is None or raw.empty:
        raise DataQualityError("yfinance returned no data (network blocked or bad tickers?)")
    if isinstance(raw.columns, pd.MultiIndex):
        long = raw.stack(level=1, future_stack=True).reset_index()
        long.columns = ["date", "ticker"] + [str(c).lower() for c in long.columns[2:]]
    else:  # single ticker
        long = raw.reset_index()
        long.columns = ["date"] + [str(c).lower() for c in long.columns[1:]]
        long["ticker"] = tickers[0]
    long = long.dropna(subset=["close"])
    return from_long_frame(long, sector_map=sector_map)

"""Import NSE India daily bhavcopy files into the long table the engine loads.

The bhavcopy is the exchange's free end-of-day file: one row per security with
open, high, low, close, previous close and volume. Download it from nseindia.com
(Market Data -> Equity -> Daily Reports / Historical Reports) and point this
importer at the files or the folder (CSV or ZIP). Three layouts are recognised:

* the classic CM bhavcopy   ``cm01JAN2024bhav.csv``  (SYMBOL, SERIES, OPEN, ..., TIMESTAMP)
* the UDiFF bhavcopy (2024+) ``BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv`` (TckrSymb, SctySrs, ClsPric, ...)
* the full bhavcopy          ``sec_bhavdata_full_08072024.csv`` (adds average price and delivery %)

Splits and bonuses: bhavcopy prices are not adjusted, so a 1:1 bonus looks like
a 50% crash. On the ex-date the exchange quotes the *adjusted* previous close,
so ``prev_close / yesterday's close`` is exactly the adjustment factor; prices
before the ex-date are scaled by it (``adj_close``), which makes returns right
without a corporate-actions file.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

__all__ = ["read_bhavcopy", "import_nse"]

# canonical name -> header in each layout (compared case-insensitively, spaces stripped)
_LAYOUTS = {
    "classic": {"ticker": "symbol", "series": "series", "date": "timestamp", "open": "open", "high": "high",
                "low": "low", "close": "close", "prev_close": "prevclose", "volume": "tottrdqty",
                "turnover": "tottrdval"},
    "udiff": {"ticker": "tckrsymb", "series": "sctysrs", "date": "traddt", "open": "opnpric", "high": "hghpric",
              "low": "lwpric", "close": "clspric", "prev_close": "prvsclsgpric", "volume": "ttltradgvol",
              "turnover": "ttltrfval"},
    "full": {"ticker": "symbol", "series": "series", "date": "date1", "open": "open_price", "high": "high_price",
             "low": "low_price", "close": "close_price", "prev_close": "prev_close", "volume": "ttl_trd_qnty",
             "turnover": "turnover_lacs", "vwap": "avg_price", "delivery_pct": "deliv_per"},
}
_NUMERIC = ("open", "high", "low", "close", "prev_close", "volume", "turnover", "vwap", "delivery_pct")
MAX_FILE_MB = 256


class BhavcopyError(ValueError):
    pass


def _frames(path: Path):
    """(name, DataFrame) for a CSV file or each CSV inside a ZIP."""
    import pandas as pd

    if path.stat().st_size > MAX_FILE_MB * 2**20:
        raise BhavcopyError(f"{path.name}: larger than {MAX_FILE_MB} MB")
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.filename.lower().endswith(".csv") and not info.is_dir():
                    if info.file_size > MAX_FILE_MB * 2**20:  # a zip bomb never gets decompressed
                        raise BhavcopyError(f"{path.name}/{info.filename}: larger than {MAX_FILE_MB} MB")
                    yield f"{path.name}/{info.filename}", pd.read_csv(io.BytesIO(z.read(info)), dtype=str)
    else:
        yield path.name, pd.read_csv(path, dtype=str)


def read_bhavcopy(path: str | Path, series: tuple[str, ...] = ("EQ",)):
    """Rows of one bhavcopy file (or ZIP) in canonical columns, restricted to ``series``."""
    import pandas as pd

    out = []
    for name, df in _frames(Path(path)):
        df.columns = [str(c).strip().lower() for c in df.columns]
        layout = next((k for k, m in _LAYOUTS.items() if {m["ticker"], m["close"], m["date"]} <= set(df.columns)),
                      None)
        if layout is None:
            raise BhavcopyError(f"{name}: not a recognised NSE bhavcopy (columns: {list(df.columns)[:6]}...)")
        m = _LAYOUTS[layout]
        cols = {canon: df[src].astype(str).str.strip() for canon, src in m.items() if src in df.columns}
        rows = pd.DataFrame(cols)
        if layout == "udiff" and "fininstrmtp" in df.columns:  # equities only (the file also lists other types)
            rows = rows[df["fininstrmtp"].astype(str).str.strip().str.upper().isin(["STK", "EQ", ""])]
        if "series" in rows.columns and series:
            rows = rows[rows["series"].str.upper().isin([s.upper() for s in series])]
        for c in _NUMERIC:
            if c in rows.columns:
                rows[c] = pd.to_numeric(rows[c].str.replace(",", "", regex=False), errors="coerce")
        if layout == "full" and "turnover" in rows.columns:
            rows["turnover"] = rows["turnover"] * 1e5  # reported in lakhs of rupees
        rows["date"] = pd.to_datetime(rows["date"], format="mixed", dayfirst=layout != "udiff", errors="coerce")
        rows = rows.dropna(subset=["date", "close"])
        out.append(rows[rows["close"] > 0])
    if not out:
        raise BhavcopyError(f"{Path(path).name}: no CSV inside")
    return pd.concat(out, ignore_index=True)


def _expand(paths) -> list[Path]:
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in (".csv", ".zip") and f.is_file())
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def adjust_for_corporate_actions(df, tolerance: float = 0.011):
    """Add ``adj_close``: closes scaled so that returns across splits and bonuses are right.

    On an ex-date the exchange's previous close differs from the actual previous
    close by the adjustment factor; ordinary days differ by nothing (``tolerance``
    allows for a paisa of rounding). Returns (frame, number of adjustments found).
    """
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["adj_close"] = df["close"]
    if "prev_close" not in df.columns:
        log.warning("no previous-close column: prices are not adjusted for splits and bonuses")
        return df, 0
    prev = df.groupby("ticker")["close"].shift(1)
    factor = (df["prev_close"] / prev).where(
        prev.notna() & df["prev_close"].notna() & ((df["prev_close"] - prev).abs() > tolerance)
        & (df["prev_close"] > 0), 1.0)
    factor = factor.where(np.isfinite(factor) & (factor > 0), 1.0)
    n = int((factor != 1.0).sum())
    # every price before an ex-date is scaled by that date's factor: reverse cumulative product, excluding today
    g = factor[::-1].groupby(df["ticker"][::-1]).cumprod()[::-1]
    scale = g / factor
    df["adj_close"] = df["close"] * scale
    return df, n


def read_sector_list(path: str | Path) -> dict[str, str]:
    """Ticker -> sector from an NSE index list (e.g. ``ind_nifty500list.csv``: Symbol, Industry, ...)."""
    import pandas as pd

    from .loaders import _normalise_columns

    df = _normalise_columns(pd.read_csv(path, dtype=str))
    if not {"ticker", "sector"} <= set(df.columns):
        raise BhavcopyError(f"{Path(path).name}: needs Symbol and Industry (or ticker and sector) columns")
    df = df.dropna(subset=["ticker", "sector"])
    return dict(zip(df["ticker"].str.strip(), df["sector"].str.strip()))


def import_nse(paths, out: str | Path, series: tuple[str, ...] = ("EQ",), top: int = 0,
               min_days: int = 60, sectors: str | Path | None = None) -> dict:
    """Convert bhavcopy files into one long CSV for ``--data``. Returns a summary.

    ``sectors``: an NSE index list with each stock's industry. Stocks that are not on
    it are kept (as "Other"): dropping them would keep only today's survivors, and
    backtests would look better than reality.
    """
    import pandas as pd

    files = _expand(paths)
    if not files:
        raise BhavcopyError("no .csv or .zip files found")
    frames, bad = [], []
    for f in files:
        try:
            frames.append(read_bhavcopy(f, series))
        except (BhavcopyError, ValueError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
            bad.append(f"{f.name}: {exc}")
            log.warning("skipped %s: %s", f.name, exc)
    if not frames:
        raise BhavcopyError("no usable bhavcopy files: " + "; ".join(bad[:3]))
    df = pd.concat(frames, ignore_index=True)
    if "series" in df.columns:  # a stock in two series on one day (rare): keep the first series asked for
        rank = {s.upper(): i for i, s in enumerate(series)}
        df["_r"] = df["series"].str.upper().map(rank).fillna(len(rank))
        df = df.sort_values("_r").drop_duplicates(["date", "ticker"], keep="first").drop(columns=["_r", "series"])
    df = df.drop_duplicates(["date", "ticker"], keep="last")
    days = df.groupby("ticker")["date"].nunique()
    df = df[df["ticker"].isin(days[days >= min_days].index)]
    if df.empty:
        raise BhavcopyError(f"no stock has {min_days} days of data: download more days or lower --min-days")
    if top and "turnover" in df.columns:  # the most liquid names: illiquid stocks cannot really be traded
        liquid = df.groupby("ticker")["turnover"].median().nlargest(top).index
        df = df[df["ticker"].isin(liquid)]
    df, n_adj = adjust_for_corporate_actions(df)
    n_sector = 0
    if sectors:
        smap = read_sector_list(sectors)
        df["sector"] = df["ticker"].map(smap).fillna("Other")
        n_sector = int(df.loc[df["sector"] != "Other", "ticker"].nunique())
    cols = [c for c in ("date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "vwap",
                        "delivery_pct", "sector") if c in df.columns]
    df = df[cols].sort_values(["date", "ticker"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, date_format="%Y-%m-%d")
    return {"files": len(files), "skipped": bad, "rows": len(df), "stocks": int(df["ticker"].nunique()),
            "days": int(df["date"].nunique()), "first": str(df["date"].min().date()),
            "last": str(df["date"].max().date()), "adjustments": n_adj, "with_sector": n_sector, "out": str(out)}

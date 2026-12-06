"""Import NSE India daily bhavcopy files into the long table the engine loads.

The bhavcopy is the exchange's free end-of-day file: one row per security with
open, high, low, close, previous close and volume. Download it from nseindia.com
(Market Data -> Equity -> Daily Reports / Historical Reports) and point this
importer at the files or the folder (CSV or ZIP). Three layouts are recognised:

* the classic CM bhavcopy   ``cm01JAN2024bhav.csv``  (SYMBOL, SERIES, OPEN, ..., TIMESTAMP)
* the UDiFF bhavcopy (2024+) ``BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv`` (TckrSymb, SctySrs, ClsPric, ...)
* the full bhavcopy          ``sec_bhavdata_full_08072024.csv`` (adds average price and delivery %)

Splits and bonuses: bhavcopy prices are not adjusted, so a 1:1 bonus looks like
a 50% crash (and the file's "previous close" is not adjusted either). NSE lists
every corporate action with its ex-date in the daily ``Bcddmmyy.csv`` file of its
"PR" archive (``fetch-nse`` downloads them). Bonuses, splits and consolidations
from those files scale the prices before each ex-date (``adj_close``), after a
check that the action matches the prices.

Point-in-time universe and delistings: ``import_nse`` keeps every stock that was
ever in the daily top ``top`` by trailing average traded value (``volume * close``),
using past sessions only, so the file stays small without leaking future winners
into past dates. Stocks that later stopped trading (delisted, suspended or merged)
keep their full history up to their last session; delisting returns are not
modelled (``forward_returns`` is NaN after the last price).
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import re
import zipfile
from pathlib import Path

import numpy as np

from .. import fsutil

log = logging.getLogger(__name__)

__all__ = ["read_bhavcopy", "read_etf_list", "read_isin_map", "import_nse"]

# canonical name -> header in each layout (compared case-insensitively, spaces stripped)
_LAYOUTS = {
    "classic": {"ticker": "symbol", "series": "series", "date": "timestamp", "open": "open", "high": "high",
                "low": "low", "close": "close", "prev_close": "prevclose", "volume": "tottrdqty",
                "turnover": "tottrdval", "isin": "isin"},
    "udiff": {"ticker": "tckrsymb", "series": "sctysrs", "date": "traddt", "open": "opnpric", "high": "hghpric",
              "low": "lwpric", "close": "clspric", "prev_close": "prvsclsgpric", "volume": "ttltradgvol",
              "turnover": "ttltrfval", "isin": "isin"},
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


def read_bhavcopy(path: str | Path, series: tuple[str, ...] = ("EQ", "BE"), drop_mf_isin: bool = True):
    """Rows of one bhavcopy file (or ZIP) in canonical columns, restricted to ``series``.

    When an ISIN column is present and ``drop_mf_isin`` is True, mutual-fund/ETF units
    (ISINs starting with ``INF``) are excluded.
    """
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
        if drop_mf_isin and "isin" in rows.columns:
            rows = rows[~rows["isin"].str.upper().str.startswith("INF")].drop(columns=["isin"])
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


_NOT_BHAVCOPY = re.compile(r"(?i)^(bc\d{6}\.csv|ind_.*list\.csv|eq_etfseclist\.csv)$")  # CA, index & ETF lists


def _expand(paths) -> list[Path]:
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(
                f for f in p.rglob("*")
                if f.suffix.lower() in (".csv", ".zip") and f.is_file()
                and not _NOT_BHAVCOPY.match(f.name)
                and "isin" not in (part.lower() for part in f.relative_to(p).parts[:-1])
            )
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


_BONUS = re.compile(r"\bBON(?:US)?\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)")
_FACE = re.compile(
    r"(SPLT|SPLIT|SUB[- ]?DIVISION|CONSOLIDATION|CONSOLDN|CONSOL)\D*?"
    r"(?:(?:RS|RE|INR)\.?\s*(\d+(?:\.\d+)?)\D*?(?:TO|-)\D*?(?:RS|RE|INR)\.?\s*(\d+(?:\.\d+)?)"
    r"|(\d+(?:\.\d+)?)\s*TO\s*(\d+(?:\.\d+)?))"
)
_PURPOSE_SEP = re.compile(r"/(?!-)|&")  # split combined actions (not Indian rupee '10/-')
_BC_DATE = re.compile(r"(?i)^bc(\d{2})(\d{2})(\d{2})\.csv$")


def action_factor(purpose: str) -> float | None:
    """Price factor of one corporate action from NSE's description; None if it does not change the share count.

    ``BONUS 4:1`` (4 new for 1 held): prices before the ex-date x 1/5. ``FV SPLT FRM RS 2 TO RE 1``: x 1/2.
    Combined descriptions separated by ``/`` or ``&`` (e.g. ``BON1:1/FVSPLTFRMRS5TORS2``: 0.5 x 0.4 = 0.2)
    multiply the factors of all parts. Consolidations scale up (Rs 1 to Rs 10: x 10). Dividends and rights
    are not share-count changes here.
    """
    p = " ".join(str(purpose).upper().split())
    f = 1.0
    hit = False
    for part in _PURPOSE_SEP.split(p):
        for m in _BONUS.finditer(part):
            new, held = float(m.group(1)), float(m.group(2))
            if new > 0 and held > 0:
                f *= held / (new + held)
                hit = True
        for m in _FACE.finditer(part):
            old = float(m.group(2) or m.group(4))
            new = float(m.group(3) or m.group(5))
            if old > 0 and new > 0 and old != new:
                f *= new / old
                hit = True
    return f if hit else None


def _bc_file_date(name: str) -> dt.date:
    m = _BC_DATE.match(name)
    if m:
        try:
            return dt.date(2000 + int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    return dt.date.min


def _ex_date(text):
    """NSE wrote ex-dates as 03/11/2025 for years and switched to 2025-11-03 in late 2025."""
    import pandas as pd

    t = str(text).strip()
    fmt = "%Y-%m-%d" if re.match(r"^\d{4}-\d{2}-\d{2}$", t) else "%d/%m/%Y"
    return pd.to_datetime(t, format=fmt, errors="coerce")


def read_corporate_actions(folder: str | Path):
    """(ticker, ex_date, factor, purpose) from NSE's daily ``Bcddmmyy.csv`` files, one row per action."""
    import pandas as pd

    files = sorted(Path(folder).glob("[Bb][Cc]*.csv")) if Path(folder).is_dir() else []
    rows = []
    for f in files:
        if f.stat().st_size == 0:  # NSE publishes an empty file on some days (10 Jan 2022): no actions
            continue
        fdate = _bc_file_date(f.name)
        try:
            # NSE's files occasionally carry a broken line (a name split over two lines): skip that row only
            df = pd.read_csv(f, dtype=str, on_bad_lines="skip", engine="python")
        except (ValueError, UnicodeDecodeError):
            log.warning("unreadable corporate-action file %s: skipped", f.name)
            continue
        df.columns = [str(c).strip().upper() for c in df.columns]
        if not {"SYMBOL", "EX_DT", "PURPOSE"} <= set(df.columns):
            continue
        for sym, ex, purpose in zip(df["SYMBOL"], df["EX_DT"], df["PURPOSE"]):
            fac = action_factor(purpose)
            if fac is None and "DEMERGER" in str(purpose).upper():
                fac = np.nan  # the spun-off value is read from the prices on the ex-date
            elif fac is None:
                continue
            ex = _ex_date(ex)
            if pd.notna(ex) and isinstance(sym, str):
                rows.append((sym.strip(), ex, fac, " ".join(str(purpose).split()), fdate))
    out = pd.DataFrame(rows, columns=["ticker", "ex_date", "factor", "purpose", "_fdate"])
    if not out.empty:
        # NSE occasionally rewords or splits a combined announcement in a later Bc file before the
        # ex-date (e.g. TIDEWATER 26-Jul-2021: BON1:1/FVSPLTFRMRS5TORS2 -> separate BONUS + FVSPLT rows).
        # Because non-share-count actions (e.g. dividends) were already skipped above, grouping here
        # keeps all rows for each (ticker, ex_date) from the latest file that carries a share-count
        # action (bonus, split, consolidation or demerger), so a later dividend-only file cannot erase it.
        latest = out.groupby(["ticker", "ex_date"])["_fdate"].transform("max")
        out = out[out["_fdate"] == latest]
    # the same action is listed on several days and for several series: count it once
    return out.drop(columns=["_fdate"]).drop_duplicates(["ticker", "ex_date", "purpose"]).reset_index(drop=True)


# price factors Indian companies actually use: face-value splits (Rs 10 -> 5, 2, 1; Rs 5 -> 2, 1; Rs 2 -> 1)
# times bonuses (b new for h held: h/(b+h); 1:1, 2:1, ..., 1:2, 2:3, 3:2, ...), and consolidations
_SPLITS = (1.0, 1 / 2, 1 / 2.5, 1 / 4, 1 / 5, 1 / 10)
_BONUSES = (1.0, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 6, 1 / 11, 2 / 3, 3 / 4, 4 / 5, 5 / 6, 10 / 11, 3 / 5, 2 / 5)
_CLEAN = np.array(sorted({round(a * b, 10) for a in _SPLITS for b in _BONUSES} - {1.0} | {2.0, 5.0, 10.0}))
_SIMPLE = np.round(np.array(sorted(set(_SPLITS) | set(_BONUSES) | {2.0, 5.0, 10.0})), 10)
GAP = 0.6  # an overnight fall below 60% (or rise above 1/0.6) of the last close needs a corporate action


def _clean_ratio(g_open: float, g_close: float, tol: float = 0.1) -> float | None:
    """The standard ratio behind an unrecorded action. The ex-date's open comes from a special price-discovery
    session and can be off by 10% (360 ONE, 2 March 2023), so a ratio near the opening or the closing gap is a
    candidate. A plain split or bonus is preferred to a combination, then the one leaving the smallest
    close-to-close move."""
    lr = np.log(_CLEAN)
    near = (np.abs(lr - np.log(g_open)) < tol) | (np.abs(lr - np.log(g_close)) < tol)
    if not near.any():
        return None
    cand = _CLEAN[near]
    simple = cand[np.isin(np.round(cand, 10), _SIMPLE)]  # a plain split or bonus before a combination of both
    cand = simple if simple.size else cand
    return float(cand[np.argmin(np.abs(np.log(g_close / cand)))])


def adjust_for_corporate_actions(df, actions=None):
    """Add ``adj_close``: closes before each split, bonus or demerger scaled so that returns across it are right.

    * ``actions`` (from :func:`read_corporate_actions`) are applied after a check against the prices:
      an action is used only if it explains the gap between the previous close and the ex-date's open
      better than no adjustment (a misparsed or postponed action is skipped with a warning);
    * a demerger's factor is the ex-date's opening gap (the value moved into the new company's shares);
    * NSE's files miss some actions, so an overnight gap beyond 40% with no action recorded (Indian price
      bands make such gaps impossible without one) is treated as one: at the nearest standard split/bonus
      ratio when it matches, else at the gap itself; each such inference is logged.

    Returns (frame, number of adjustments applied).
    """
    import pandas as pd

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["adj_close"] = df["close"]
    factor = pd.Series(1.0, index=df.index)
    applied = 0
    ref = df["open"].where(df["open"] > 0, df["close"]) if "open" in df.columns else df["close"]
    prev = df.groupby("ticker")["close"].shift(1)
    sessions = np.sort(df["date"].unique())
    pos = np.searchsorted(sessions, df["date"].to_numpy())
    prev_pos = np.searchsorted(sessions, df.groupby("ticker")["date"].shift(1).to_numpy())
    consecutive = (pos - prev_pos == 1) & prev.notna().to_numpy()
    if actions is not None and not actions.empty:
        acts = actions.groupby(["ticker", "ex_date"])["factor"].apply(lambda f: np.nan if f.isna().any() else f.prod())
        for (tic, ex), fac in acts.items():
            rows = df.index[(df["ticker"] == tic) & (df["date"] >= ex)]
            if rows.empty or pd.isna(prev.iat[rows[0]]):
                continue  # outside the downloaded history
            i = rows[0]
            pc, r = prev.iat[i], ref.iat[i]
            if not (pc > 0 and r > 0):
                continue
            if np.isnan(fac):  # demerger: the opening gap is the value spun off
                if r < pc:
                    factor.iat[i] *= r / pc
                    applied += 1
                continue
            if abs(np.log(r / (pc * fac))) < abs(np.log(r / pc)) or abs(np.log(fac)) < 0.02:
                factor.iat[i] *= fac
                applied += 1
            else:
                log.warning("%s %s: corporate action (x%.4f) does not match the prices (%.2f -> %.2f): not applied",
                            tic, ex.date(), fac, pc, r)
    # safety net: gaps no recorded action explains
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = (ref / (prev * factor)).to_numpy()
        cgap = (df["close"] / (prev * factor)).to_numpy()
    for i in np.flatnonzero(consecutive & np.isfinite(gap) & ((gap < GAP) | (gap > 1 / GAP))):
        g = float(gap[i])
        fac = _clean_ratio(g, float(cgap[i])) or g
        factor.iat[i] *= fac
        applied += 1
        log.warning("%s %s: %+.0f%% overnight gap with no corporate action in NSE's files: adjusted as x%.4f%s",
                    df.at[i, "ticker"], pd.Timestamp(df.at[i, "date"]).date(), 100 * (g - 1), fac,
                    " (a standard split/bonus ratio)" if fac != g else " (the gap itself)")
    # every price before an ex-date is scaled by that date's factor: reverse cumulative product, excluding today
    g = factor[::-1].groupby(df["ticker"][::-1]).cumprod()[::-1]
    df["adj_close"] = df["close"] * (g / factor)
    return df, applied


def read_sector_list(path: str | Path) -> dict[str, str]:
    """Ticker -> sector from an NSE index list (e.g. ``ind_nifty500list.csv``: Symbol, Industry, ...)."""
    import pandas as pd

    from .loaders import _normalise_columns

    p = Path(path)
    if p.stat().st_size > MAX_FILE_MB * 2**20:
        raise BhavcopyError(f"{p.name}: larger than {MAX_FILE_MB} MB")
    df = _normalise_columns(pd.read_csv(p, dtype=str))
    if not {"ticker", "sector"} <= set(df.columns):
        raise BhavcopyError(f"{p.name}: needs Symbol and Industry (or ticker and sector) columns")
    df = df.dropna(subset=["ticker", "sector"])
    return dict(zip(df["ticker"].str.strip(), df["sector"].str.strip()))


def read_etf_list(path: str | Path) -> set[str]:
    """Set of ETF ticker symbols from NSE's official ETF list (``eq_etfseclist.csv``: Symbol, ...)."""
    import pandas as pd

    p = Path(path)
    if p.stat().st_size > MAX_FILE_MB * 2**20:
        raise BhavcopyError(f"{p.name}: larger than {MAX_FILE_MB} MB")
    df = pd.read_csv(p, dtype=str)
    df.columns = [str(c).strip().lower() for c in df.columns]
    col = next((c for c in ("symbol", "ticker") if c in df.columns), None)
    if col is None:
        raise BhavcopyError(f"{p.name}: needs a Symbol column")
    return {s for s in df[col].dropna().astype(str).str.strip().str.upper() if s}


def read_isin_map(paths, series: tuple[str, ...] = ("EQ", "BE")) -> dict[str, set[str]]:
    """Symbol (uppercase) -> set of ISINs seen across classic/UDiFF bhavcopy files or folders."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in (".csv", ".zip") and f.is_file()
                            and not _NOT_BHAVCOPY.match(f.name))
        elif p.exists():
            files.append(p)
    allowed = {s.upper() for s in series} if series else None
    mapping: dict[str, set[str]] = {}
    for f in files:
        try:
            for _, df in _frames(f):
                df.columns = [str(c).strip().lower() for c in df.columns]
                if "isin" not in df.columns:
                    continue
                if "tckrsymb" in df.columns:
                    sym_col, ser_col = "tckrsymb", "sctysrs"
                    if "fininstrmtp" in df.columns:
                        df = df[df["fininstrmtp"].astype(str).str.strip().str.upper().isin(["STK", "EQ", ""])]
                elif "symbol" in df.columns:
                    sym_col, ser_col = "symbol", "series"
                else:
                    continue
                if allowed and ser_col in df.columns:
                    df = df[df[ser_col].astype(str).str.strip().str.upper().isin(allowed)]
                syms = df[sym_col].dropna().astype(str).str.strip().str.upper()
                isins = df.loc[syms.index, "isin"].fillna("").astype(str).str.strip().str.upper()
                for sym, code in zip(syms, isins):
                    if sym and code:
                        mapping.setdefault(sym, set()).add(code)
        except (BhavcopyError, ValueError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
            log.warning("skipped ISIN file %s: %s", f.name, exc)
    return mapping


def _point_in_time_top(df, top: int, adv_window: int):
    """Tickers ever among the daily ``top`` most traded, measured point-in-time.

    Uses the exact same liquidity measure as :func:`alphaswarm.data.panel.universe_mask`:
    trailing ``adv_window``-session average of ``volume * close`` (which is invariant to
    split/bonus adjustment because the loader scales volume inversely with ``adj_close / close``),
    counting missing or non-positive days as 0 and ranking only stocks that traded on day ``t``.
    """
    dv = (df["volume"] * df["close"]).where((df["volume"] > 0) & (df["close"] > 0), 0.0)
    wide = df.assign(_dv=dv).pivot(index="date", columns="ticker", values="_dv").sort_index()
    vals = wide.to_numpy(dtype=np.float64, copy=False)
    active = np.isfinite(vals) & (vals > 0)
    vals = np.where(active, vals, 0.0)
    T, N = vals.shape
    if top >= N:
        return wide.columns
    c = np.cumsum(vals, axis=0)
    adv = c.copy()
    if adv_window < T:
        adv[adv_window:] -= c[:-adv_window]
    adv /= np.minimum(np.arange(1, T + 1), adv_window)[:, None]
    score = np.where(active, adv, -np.inf)
    rank = np.argsort(np.argsort(-score, axis=1, kind="stable"), axis=1, kind="stable")
    keep = (active & (rank < top)).any(axis=0)
    return wide.columns[keep]


def import_nse(paths, out: str | Path, series: tuple[str, ...] = ("EQ", "BE"), top: int = 0,
               min_days: int = 20, adv_window: int = 63, sectors: str | Path | None = None,
               actions: str | Path | None = None, etfs: str | Path | None = None,
               isins: str | Path | None = None, universe_top_n: int = 0) -> dict:
    """Convert bhavcopy files into one long CSV for ``--data``. Returns a summary.

    ``top``: keep every stock that was ever among the ``top`` most traded on any day,
    measured point-in-time as trailing ``adv_window``-session average ``volume * close``
    (0 = keep all stocks). Set ``top >= universe.top_n`` (or 0) so the pre-filter cannot
    drop a stock the engine's point-in-time universe would have selected.
    ``min_days``: drop junk tickers with fewer total sessions (default 20); rely on
    ``universe.min_history`` for how much history a stock needs before it is traded.
    Stocks that stopped trading (delisted, suspended, merged) keep their full history up
    to their last session; delisting returns are not modelled.
    ``etfs``: NSE's official ETF list (``eq_etfseclist.csv``); listed ETFs and any symbol
    that ever carried an ``INF`` ISIN (mutual-fund/ETF units, read from classic/UDiFF price
    files and monthly snapshots in ``isins`` or ``<folder>/isin/``) are excluded before
    liquidity ranking so real companies stay in the universe and ETFs do not consume top-N slots.
    ``sectors``: an NSE index list with each stock's industry. Stocks that are not on
    it are kept (as "Other"): dropping them would keep only today's survivors, and
    backtests would look better than reality.
    """
    import pandas as pd

    if top < 0:
        raise ValueError(f"top must be >= 0, got {top}")
    if min_days < 0:
        raise ValueError(f"min_days must be >= 0, got {min_days}")
    if adv_window < 1:
        raise ValueError(f"adv_window must be >= 1, got {adv_window}")
    if top and universe_top_n and top < universe_top_n:
        log.warning("top=%d is smaller than universe.top_n=%d: the import pre-filter may drop stocks the "
                    "point-in-time universe would have selected (use --top >= %d or --top 0)",
                    top, universe_top_n, universe_top_n)

    list_etfs = read_etf_list(etfs) if etfs else set()
    isin_paths: list[Path] = []
    if isins is not None:
        isin_paths.append(Path(isins))
    else:
        for p in map(Path, paths):
            if p.is_dir() and (p / "isin").is_dir():
                isin_paths.append(p / "isin")
    isin_map = read_isin_map(isin_paths, series=series) if isin_paths else {}

    files = _expand(paths)
    if not files:
        raise BhavcopyError("no .csv or .zip files found")
    frames, bad = [], []
    for f in files:
        try:
            frames.append(read_bhavcopy(f, series, drop_mf_isin=False))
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
    # Exclude ETFs/mutual-fund units (from the official list and from INF* ISINs in price files or
    # monthly ISIN snapshots) across all sessions before ranking so ETFs never take top-N equity slots.
    if "isin" in df.columns:
        valid = df["isin"].notna()
        for sym, code in zip(df.loc[valid, "ticker"].astype(str).str.strip().str.upper(),
                             df.loc[valid, "isin"].astype(str).str.strip().str.upper()):
            if sym and code:
                isin_map.setdefault(sym, set()).add(code)
        df = df.drop(columns=["isin"])
    isin_etfs = {sym for sym, codes in isin_map.items() if any(c.startswith("INF") for c in codes)}
    upper_tickers = df["ticker"].str.strip().str.upper()
    present = set(upper_tickers.unique())
    by_list = sorted(present & list_etfs)
    by_isin = sorted((present & isin_etfs) - list_etfs)
    drop_etfs = set(by_list) | set(by_isin)
    n_etf = len(drop_etfs)
    if n_etf:
        df = df[~upper_tickers.isin(drop_etfs)]
        log.info("excluded %d ETF/MF symbol(s) (%d from list, %d extra by INF ISIN)",
                 n_etf, len(by_list), len(by_isin))
    if df.empty:
        raise BhavcopyError("no equity rows left after excluding ETFs")
    # Point-in-time top runs before min_days so future sessions (which determine whether a late
    # listing eventually clears min_days) cannot change earlier days' daily ranks.
    if top and "volume" in df.columns:
        liquid = _point_in_time_top(df, top=top, adv_window=adv_window)
        df = df[df["ticker"].isin(liquid)]
        if df.empty:
            raise BhavcopyError("no stock had positive traded value")
    days = df.groupby("ticker")["date"].nunique()
    df = df[df["ticker"].isin(days[days >= min_days].index)]
    if df.empty:
        raise BhavcopyError(f"no stock has {min_days} days of data: download more days or lower --min-days")
    acts = read_corporate_actions(actions) if actions else None
    if acts is None or acts.empty:
        log.warning("no corporate-action files: prices are NOT adjusted for splits and bonuses "
                    "(fetch-nse downloads them; or pass --actions)")
    df, n_adj = adjust_for_corporate_actions(df, acts)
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
    tmp = out.parent / f".{out.name}.tmp"
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    fsutil.replace(tmp, out)
    return {"files": len(files), "skipped": bad, "rows": len(df), "stocks": int(df["ticker"].nunique()),
            "days": int(df["date"].nunique()), "first": str(df["date"].min().date()),
            "last": str(df["date"].max().date()), "adjustments": n_adj, "with_sector": n_sector,
            "etfs_dropped": n_etf, "etfs_dropped_by_list": by_list, "etfs_dropped_by_isin": by_isin,
            "out": str(out)}

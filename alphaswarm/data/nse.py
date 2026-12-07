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

__all__ = [
    "read_bhavcopy",
    "read_etf_list",
    "read_isin_map",
    "read_mto_delivery",
    "read_fo_bhavcopy",
    "read_fo_folder",
    "read_participant_oi",
    "read_participant_oi_folder",
    "read_fo_ban",
    "read_fo_ban_folder",
    "import_nse",
]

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


def adjust_for_corporate_actions(df, actions=None, stats: dict | None = None):
    """Add ``adj_close``: closes before each split, bonus or demerger scaled so that returns across it are right.

    * ``actions`` (from :func:`read_corporate_actions`) are applied after a check against the prices:
      an action is used only if it explains the gap between the previous close and the ex-date's open
      better than no adjustment (a misparsed or postponed action is skipped with a warning);
    * a demerger's factor is the ex-date's opening gap (the value moved into the new company's shares);
    * NSE's files miss some actions, so an overnight gap beyond 40% with no action recorded (Indian price
      bands make such gaps impossible without one) is treated as one: at the nearest standard split/bonus
      ratio when it matches, else at the gap itself; each such inference is logged.

    Returns (frame, number of adjustments applied). When ``stats`` dict is provided, populates
    per-year counts ``recorded_by_year`` and ``gap_by_year``.
    """
    import pandas as pd

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["adj_close"] = df["close"]
    factor = pd.Series(1.0, index=df.index)
    applied = 0
    rec_by_year: dict[int, int] = {}
    gap_by_year: dict[int, int] = {}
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
            yr = int(pd.Timestamp(df.at[i, "date"]).year)
            if np.isnan(fac):  # demerger: the opening gap is the value spun off
                if r < pc:
                    factor.iat[i] *= r / pc
                    applied += 1
                    rec_by_year[yr] = rec_by_year.get(yr, 0) + 1
                continue
            if abs(np.log(r / (pc * fac))) < abs(np.log(r / pc)) or abs(np.log(fac)) < 0.02:
                factor.iat[i] *= fac
                applied += 1
                rec_by_year[yr] = rec_by_year.get(yr, 0) + 1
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
        d_ts = pd.Timestamp(df.at[i, "date"])
        yr = int(d_ts.year)
        gap_by_year[yr] = gap_by_year.get(yr, 0) + 1
        log.warning("%s %s: %+.0f%% overnight gap with no corporate action in NSE's files: adjusted as x%.4f%s",
                    df.at[i, "ticker"], d_ts.date(), 100 * (g - 1), fac,
                    " (a standard split/bonus ratio)" if fac != g else " (the gap itself)")
    # every price before an ex-date is scaled by that date's factor: reverse cumulative product, excluding today
    g = factor[::-1].groupby(df["ticker"][::-1]).cumprod()[::-1]
    df["adj_close"] = df["close"] * (g / factor)
    if stats is not None:
        stats["recorded_by_year"] = rec_by_year
        stats["gap_by_year"] = gap_by_year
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


def _peak_rss_mb() -> float:
    """Peak process resident memory in MB (stdlib only: Win32 GetProcessMemoryInfo or POSIX rusage)."""
    import sys

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            h = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / 2**20, 1)
        except Exception:
            return 0.0
    else:
        try:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KiB, macOS reports bytes
            return round(ru / (2**20 if sys.platform == "darwin" else 1024), 1)
        except Exception:
            return 0.0
    return 0.0


def _point_in_time_top(df, top: int, adv_window: int):
    """Tickers ever among the daily ``top`` most traded, measured point-in-time.

    Uses the exact same liquidity measure as :func:`alphaswarm.data.panel.universe_mask`:
    trailing ``adv_window``-session average of ``volume * close`` (which is invariant to
    split/bonus adjustment because the loader scales volume inversely with ``adj_close / close``),
    counting missing or non-positive days as 0 and ranking only stocks that traded on day ``t``.
    """
    dates = np.sort(df["date"].unique())
    tickers = np.sort(df["ticker"].unique())
    T, N = len(dates), len(tickers)
    if top >= N:
        return tickers
    r_idx = np.searchsorted(dates, df["date"].to_numpy())
    c_idx = np.searchsorted(tickers, df["ticker"].to_numpy())
    vol = df["volume"].to_numpy(dtype=np.float64, copy=False)
    cls = df["close"].to_numpy(dtype=np.float64, copy=False)
    dv = np.where((vol > 0) & (cls > 0) & np.isfinite(vol) & np.isfinite(cls), vol * cls, 0.0)
    vals = np.zeros((T, N), dtype=np.float64)
    vals[r_idx, c_idx] = dv
    active = vals > 0.0
    c = np.cumsum(vals, axis=0)
    adv = c.copy()
    if adv_window < T:
        adv[adv_window:] -= c[:-adv_window]
    adv /= np.minimum(np.arange(1, T + 1), adv_window)[:, None]
    score = np.where(active, adv, -np.inf)
    rank = np.argsort(np.argsort(-score, axis=1, kind="stable"), axis=1, kind="stable")
    keep = (active & (rank < top)).any(axis=0)
    del vals, c, adv, score, rank
    return tickers[keep]


_MKT_COLS = (
    "mkt_fii_idx_fut_net",
    "mkt_fii_stk_fut_net",
    "mkt_fii_idx_opt_net",
    "mkt_dii_stk_fut_net",
    "mkt_client_idx_fut_net",
    "mkt_pro_idx_fut_net",
)
_MTO_DATE_NUM = re.compile(r"10,MTO,(\d{2})(\d{2})(\d{4})")
_MTO_DATE_TXT = re.compile(r"TRADE\s+DATE\s*<\s*(\d{1,2}-[A-Z]{3}-\d{4})\s*>", re.I)
_PART_DATE_MDY = re.compile(r'\b([A-Za-z]{3,9})\s+(\d{1,2})[\s,"]+(\d{4})\b')
_DATE_DMY_TXT = re.compile(r"\b(\d{1,2})-([A-Za-z]{3,9})-(\d{4})\b")
_DATE_ISO_TXT = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_BAN_NIL_RE = re.compile(r":\s*NIL\b", re.I)
_MONTH_NUM = {
    "JAN": 1, "JANUARY": 1, "FEB": 2, "FEBRUARY": 2, "MAR": 3, "MARCH": 3,
    "APR": 4, "APRIL": 4, "MAY": 5, "JUN": 6, "JUNE": 6,
    "JUL": 7, "JULY": 7, "AUG": 8, "AUGUST": 8, "SEP": 9, "SEPTEMBER": 9,
    "OCT": 10, "OCTOBER": 10, "NOV": 11, "NOVEMBER": 11, "DEC": 12, "DECEMBER": 12,
}


def _parse_month_date(year_s: str, month_s: str, day_s: str):
    import pandas as pd

    mon = _MONTH_NUM.get(month_s.upper())
    if mon is None:
        return None
    try:
        return pd.Timestamp(dt.date(int(year_s), mon, int(day_s)))
    except ValueError:
        return None


def _safe_ratio(bull: float, bear: float) -> float:
    tot = bull + bear
    return (bull - bear) / tot if np.isfinite(tot) and tot > 0 else float("nan")


def read_mto_delivery(path: str | Path, series: tuple[str, ...] = ("EQ", "BE")):
    """Read security-wise delivery % from one ``MTO_DDMMYYYY.DAT`` file or a folder of them.

    NSE's MTO file format has 7 comma-separated fields on data lines (``Record Type = 20``):
    ``20, SrNo, Symbol, Series, TradedQty, DelivQty, DelivPct`` (header line 4 omits ``Series``).
    Returns a DataFrame with columns ``date, ticker, delivery_pct``.
    """
    import pandas as pd

    p = Path(path)
    files = sorted(f for f in p.glob("*") if f.is_file() and f.suffix.lower() == ".dat" and not f.name.startswith(".")) \
        if p.is_dir() else [p]
    allowed = {s.upper() for s in series} if series else None
    rank = {s.upper(): i for i, s in enumerate(series)}
    all_rows = []
    for f in files:
        if f.stat().st_size > MAX_FILE_MB * 2**20:
            raise BhavcopyError(f"{f.name}: larger than {MAX_FILE_MB} MB")
        text = f.read_text(encoding="utf-8", errors="replace")
        head = text[:2000]
        if "DELIVERABLE QUANTITY" not in head.upper() and "10,MTO," not in head.upper():
            if p.is_file():
                raise BhavcopyError(f"{f.name}: not a recognised NSE MTO delivery file")
            log.warning("skipped unreadable MTO file %s", f.name)
            continue
        day = None
        m = _MTO_DATE_NUM.search(head)
        if m:
            day = pd.to_datetime(f"{m.group(3)}-{m.group(2)}-{m.group(1)}", format="%Y-%m-%d", errors="coerce")
        if day is None or pd.isna(day):
            m2 = _MTO_DATE_TXT.search(head)
            if m2:
                day = pd.to_datetime(m2.group(1), format="%d-%b-%Y", errors="coerce")
        if day is None or pd.isna(day):
            if p.is_file():
                raise BhavcopyError(f"{f.name}: could not parse trade date")
            log.warning("skipped MTO file %s: missing trade date", f.name)
            continue
        for line in text.splitlines():
            if not line.startswith("20,"):
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 7:
                continue
            sym, ser, pct_s = parts[2].upper(), parts[3].upper(), parts[6]
            if not sym or (allowed and ser not in allowed):
                continue
            try:
                pct = float(pct_s)
            except ValueError:
                continue
            if 0.0 <= pct <= 100.0:
                all_rows.append((day, sym, pct, rank.get(ser, len(rank))))
    if not all_rows:
        return pd.DataFrame(columns=["date", "ticker", "delivery_pct"])
    out = pd.DataFrame(all_rows, columns=["date", "ticker", "delivery_pct", "_r"])
    out = out.sort_values("_r").drop_duplicates(["date", "ticker"], keep="first").drop(columns=["_r"])
    return out.reset_index(drop=True)


def read_fo_bhavcopy(path: str | Path):
    """Per-stock futures total open interest (in shares) and option put/call OI ratio from one F&O bhavcopy.

    Supports both classic (``foDDMONYYYYbhav.csv.zip``: ``FUTSTK``/``OPTSTK``) and UDiFF
    (``BhavCopy_NSE_FO_...csv.zip``: ``STF``/``STO``) layouts. Sums ``OPEN_INT`` across all active
    expiries per ``(date, ticker)``; does not use NSE's ``CHG_IN_OI`` (which breaks on expiry rollovers).
    """
    import pandas as pd

    fut_parts, opt_parts = [], []
    found_any = False
    for name, df in _frames(Path(path)):
        df.columns = [str(c).strip().lower() for c in df.columns]
        if {"instrument", "symbol", "open_int", "timestamp"} <= set(df.columns):
            inst_col, sym_col, opt_col, oi_col, dt_col = "instrument", "symbol", "option_typ", "open_int", "timestamp"
            fut_tag, opt_tag, dayfirst = "FUTSTK", "OPTSTK", True
        elif {"fininstrmtp", "tckrsymb", "opnintrst", "traddt"} <= set(df.columns):
            inst_col, sym_col, opt_col, oi_col, dt_col = "fininstrmtp", "tckrsymb", "optntp", "opnintrst", "traddt"
            fut_tag, opt_tag, dayfirst = "STF", "STO", False
        else:
            raise BhavcopyError(f"{name}: not a recognised NSE F&O bhavcopy (columns: {list(df.columns)[:6]}...)")
        found_any = True
        inst = df[inst_col].astype(str).str.strip().str.upper()
        sym = df[sym_col].astype(str).str.strip().str.upper()
        oi = pd.to_numeric(df[oi_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
        dt_ser = pd.to_datetime(df[dt_col].astype(str).str.strip(), format="mixed", dayfirst=dayfirst, errors="coerce")
        base = pd.DataFrame({"date": dt_ser, "ticker": sym, "oi": oi, "inst": inst})
        if opt_col in df.columns:
            base["opt"] = df[opt_col].astype(str).str.strip().str.upper()
        else:
            base["opt"] = ""
        base = base.dropna(subset=["date", "oi"])
        base = base[(base["ticker"] != "") & (base["oi"] >= 0)]

        fut = base[base["inst"] == fut_tag]
        if not fut.empty:
            fut_parts.append(fut.groupby(["date", "ticker"], as_index=False)["oi"].sum()
                             .rename(columns={"oi": "fo_fut_shares"}))
        # NSE transitioned single-stock options from American (CA/PA) to European (CE/PE) across late 2010;
        # count both styles when summing call and put open interest for fo_pcr.
        opt = base[(base["inst"] == opt_tag) & base["opt"].isin(["CE", "PE", "CA", "PA"])].copy()
        if not opt.empty:
            opt["side"] = np.where(opt["opt"].isin(["PE", "PA"]), "PE", "CE")
            piv = opt.groupby(["date", "ticker", "side"])["oi"].sum().unstack(fill_value=0.0)
            ce = piv["CE"] if "CE" in piv.columns else pd.Series(0.0, index=piv.index)
            pe = piv["PE"] if "PE" in piv.columns else pd.Series(0.0, index=piv.index)
            pcr = pd.Series(np.where(ce > 0, pe / ce, np.nan), index=piv.index, name="fo_pcr").reset_index()
            opt_parts.append(pcr)
    if not found_any:
        raise BhavcopyError(f"{Path(path).name}: no CSV inside")
    fut_df = pd.concat(fut_parts, ignore_index=True).groupby(["date", "ticker"], as_index=False)["fo_fut_shares"].sum() \
        if fut_parts else pd.DataFrame(columns=["date", "ticker", "fo_fut_shares"])
    opt_df = pd.concat(opt_parts, ignore_index=True).drop_duplicates(["date", "ticker"], keep="last") \
        if opt_parts else pd.DataFrame(columns=["date", "ticker", "fo_pcr"])
    if fut_df.empty and opt_df.empty:
        return pd.DataFrame(columns=["date", "ticker", "fo_fut_shares", "fo_pcr"])
    return pd.merge(fut_df, opt_df, on=["date", "ticker"], how="outer")


def read_fo_folder(folder: str | Path):
    """Load and concatenate all F&O bhavcopies in ``folder`` (or a single file)."""
    import pandas as pd

    p = Path(folder)
    files = sorted(f for f in p.glob("*") if f.is_file() and f.suffix.lower() in (".csv", ".zip")
                   and not f.name.startswith(".")) if p.is_dir() else [p]
    frames = []
    for f in files:
        try:
            frames.append(read_fo_bhavcopy(f))
        except (BhavcopyError, ValueError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
            log.warning("skipped F&O file %s: %s", f.name, exc)
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "fo_fut_shares", "fo_pcr"])
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(["date", "ticker"], keep="last").reset_index(drop=True)


def read_participant_oi(path: str | Path):
    """Parse one NSE participant-wise OI CSV into stationary market-wide ``mkt_*`` net ratios in [-1, 1]."""
    import pandas as pd

    p = Path(path)
    if p.stat().st_size > MAX_FILE_MB * 2**20:
        raise BhavcopyError(f"{p.name}: larger than {MAX_FILE_MB} MB")
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    head_up = text[:2000].upper()
    if len(lines) < 3 or ("CLIENT TYPE" not in head_up and "CLIENT_TYPE" not in head_up):
        raise BhavcopyError(f"{p.name}: not a recognised NSE participant-wise OI file")
    title = lines[0]
    day = None
    m = _PART_DATE_MDY.search(title)
    if m:
        day = _parse_month_date(m.group(3), m.group(1), m.group(2))
    if day is None or pd.isna(day):
        m2 = _DATE_DMY_TXT.search(title)
        if m2:
            day = _parse_month_date(m2.group(3), m2.group(2), m2.group(1))
    if day is None or pd.isna(day):
        m3 = _DATE_ISO_TXT.search(title)
        if m3:
            day = pd.to_datetime(m3.group(1), format="%Y-%m-%d", errors="coerce")
    if day is None or pd.isna(day):
        raise BhavcopyError(f"{p.name}: could not parse date from title {title!r}")

    df = pd.read_csv(io.StringIO("\n".join(lines[1:])), dtype=str)
    df.columns = [" ".join(str(c).strip().lower().replace("_", " ").split()) for c in df.columns]
    need = {"client type", "future index long", "future index short", "future stock long", "future stock short",
            "option index call long", "option index put long", "option index call short", "option index put short"}
    if not need <= set(df.columns):
        raise BhavcopyError(f"{p.name}: missing required participant-OI columns")
    df["client type"] = df["client type"].astype(str).str.strip().str.lower()
    by_type = {}
    for _, row in df.iterrows():
        ct = row["client type"]
        if ct in ("client", "dii", "fii", "pro"):
            vals = {}
            for col in need - {"client type"}:
                try:
                    vals[col] = float(str(row[col]).replace(",", "").strip())
                except ValueError:
                    vals[col] = float("nan")
            by_type[ct] = vals
    if not by_type:
        raise BhavcopyError(f"{p.name}: no participant rows found")

    def get(ct: str, col: str) -> float:
        return by_type.get(ct, {}).get(col, float("nan"))

    fii_opt_bull = get("fii", "option index call long") + get("fii", "option index put short")
    fii_opt_bear = get("fii", "option index call short") + get("fii", "option index put long")
    rec = {
        "date": day,
        "mkt_fii_idx_fut_net": _safe_ratio(get("fii", "future index long"), get("fii", "future index short")),
        "mkt_fii_stk_fut_net": _safe_ratio(get("fii", "future stock long"), get("fii", "future stock short")),
        "mkt_fii_idx_opt_net": _safe_ratio(fii_opt_bull, fii_opt_bear),
        "mkt_dii_stk_fut_net": _safe_ratio(get("dii", "future stock long"), get("dii", "future stock short")),
        "mkt_client_idx_fut_net": _safe_ratio(get("client", "future index long"), get("client", "future index short")),
        "mkt_pro_idx_fut_net": _safe_ratio(get("pro", "future index long"), get("pro", "future index short")),
    }
    return pd.DataFrame([rec])


def read_participant_oi_folder(folder: str | Path):
    """Load and concatenate all participant-wise OI files in ``folder`` (or a single file)."""
    import pandas as pd

    p = Path(folder)
    files = sorted(f for f in p.glob("*") if f.is_file() and f.suffix.lower() == ".csv"
                   and not f.name.startswith(".")) if p.is_dir() else [p]
    frames = []
    for f in files:
        try:
            frames.append(read_participant_oi(f))
        except (BhavcopyError, ValueError, UnicodeDecodeError) as exc:
            log.warning("skipped participant OI file %s: %s", f.name, exc)
    if not frames:
        return pd.DataFrame(columns=["date", *_MKT_COLS])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["date"], keep="last").reset_index(drop=True)


def read_fo_ban(path: str | Path):
    """Parse one NSE F&O ban list CSV (``fo_secban_DDMMYYYY.csv``) -> ``(date, set_of_banned_symbols)``.

    Timing: ``fo_secban_DDMMYYYY.csv`` is published on the evening of the previous trading day for
    trade date ``DD-MON-YYYY``, so aligning it to its trade date is conservative with zero look-ahead.
    """
    import pandas as pd

    p = Path(path)
    if p.stat().st_size > MAX_FILE_MB * 2**20:
        raise BhavcopyError(f"{p.name}: larger than {MAX_FILE_MB} MB")
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or "SECURITIES IN BAN" not in lines[0].upper():
        raise BhavcopyError(f"{p.name}: not a recognised NSE F&O ban list")
    head = lines[0]
    day = None
    m = _DATE_DMY_TXT.search(head)
    if m:
        day = _parse_month_date(m.group(3), m.group(2), m.group(1))
    if day is None or pd.isna(day):
        m2 = _DATE_ISO_TXT.search(head)
        if m2:
            day = pd.to_datetime(m2.group(1), format="%Y-%m-%d", errors="coerce")
    if day is None or pd.isna(day):
        raise BhavcopyError(f"{p.name}: could not parse trade date from {head!r}")
    banned: set[str] = set()
    if not _BAN_NIL_RE.search(head):
        for ln in lines[1:]:
            parts = [x.strip() for x in ln.split(",") if x.strip()]
            sym = parts[-1].upper() if len(parts) >= 2 else (parts[0].upper() if parts else "")
            if sym and sym != "NIL" and not sym.isdigit():
                banned.add(sym)
    return day, banned


def read_fo_ban_folder(folder: str | Path) -> dict:
    """Load all F&O ban files in ``folder`` (or a single file) -> ``{Timestamp: set[str]}``."""
    p = Path(folder)
    files = sorted(f for f in p.glob("*") if f.is_file() and f.suffix.lower() == ".csv"
                   and not f.name.startswith(".")) if p.is_dir() else [p]
    out = {}
    for f in files:
        try:
            day, syms = read_fo_ban(f)
            out[day] = syms
        except (BhavcopyError, ValueError, UnicodeDecodeError) as exc:
            log.warning("skipped F&O ban file %s: %s", f.name, exc)
    return out


def import_nse(paths, out: str | Path, series: tuple[str, ...] = ("EQ", "BE"), top: int = 0,
               min_days: int = 20, adv_window: int = 63, sectors: str | Path | None = None,
               actions: str | Path | None = None, etfs: str | Path | None = None,
               isins: str | Path | None = None, delivery_value: bool = False,
               mto: str | Path | None = None, fo: str | Path | None = None,
               participants: str | Path | None = None, fo_ban: str | Path | None = None,
               universe_top_n: int = 0) -> dict:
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
    ``delivery_value`` / ``mto`` / ``fo`` / ``participants`` / ``fo_ban``: optional Upgrade 2
    extras (all off by default so existing behaviour is unchanged), merged by ``(date, ticker)``
    or ``date`` with no look-ahead.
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
    frames.clear()
    if not delivery_value and "turnover" in df.columns:
        df = df.drop(columns=["turnover"])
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
    adj_stats: dict = {}
    df, n_adj = adjust_for_corporate_actions(df, acts, stats=adj_stats)

    # Per-year health summary (sessions, corporate-action files, and inferred split gaps)
    action_files_by_year: dict[int, int] = {}
    if actions and Path(actions).is_dir():
        for f in Path(actions).glob("[Bb][Cc]*.csv"):
            fd = _bc_file_date(f.name)
            if fd != dt.date.min:
                action_files_by_year[fd.year] = action_files_by_year.get(fd.year, 0) + 1
    sess_by_year = df.groupby(df["date"].dt.year)["date"].nunique().to_dict()
    stk_by_year = df.groupby(df["date"].dt.year)["ticker"].nunique().to_dict()
    all_years = sorted(sess_by_year)
    years_summary: dict[int, dict] = {}
    for yr in all_years:
        n_sess = int(sess_by_year[yr])
        n_stk = int(stk_by_year[yr])
        n_ca_files = int(action_files_by_year.get(yr, 0))
        n_rec = int(adj_stats.get("recorded_by_year", {}).get(yr, 0))
        n_gap = int(adj_stats.get("gap_by_year", {}).get(yr, 0))
        years_summary[int(yr)] = {
            "sessions": n_sess,
            "stocks": n_stk,
            "action_files": n_ca_files,
            "recorded_adjustments": n_rec,
            "gap_adjustments": n_gap,
        }
        if len(all_years) >= 3 and all_years[0] < yr < all_years[-1] and n_sess < 200:
            log.warning("year %d has only %d trading sessions (possible missing bhavcopy files)", yr, n_sess)
        if actions and n_ca_files == 0:
            log.warning("year %d has 0 corporate-action (Bc*.csv) files: relying on the gap safety net for splits", yr)
        if n_gap > 10:
            log.warning("year %d had %d unrecorded gap adjustments (check corporate-action files for that year)",
                        yr, n_gap)

    extras_added: list[str] = []
    # Optional delivery backfill (MTO) + derived delivery_value (in rupees, split-invariant)
    if mto is not None:
        mto_df = read_mto_delivery(mto, series=series)
        if not mto_df.empty:
            df["_t_up"] = df["ticker"].str.strip().str.upper()
            mto_df = mto_df.rename(columns={"ticker": "_t_up", "delivery_pct": "_mto_dpct"})
            df = df.merge(mto_df, on=["date", "_t_up"], how="left")
            if "delivery_pct" in df.columns:
                df["delivery_pct"] = df["delivery_pct"].combine_first(df["_mto_dpct"])
            else:
                df["delivery_pct"] = df["_mto_dpct"]
            df = df.drop(columns=["_t_up", "_mto_dpct"])
    if delivery_value and "delivery_pct" in df.columns:
        turn = df["turnover"] if "turnover" in df.columns else pd.Series(np.nan, index=df.index)
        if "volume" in df.columns:
            turn = turn.combine_first(df["volume"] * df["close"])
        df["delivery_value"] = turn * df["delivery_pct"] / 100.0
        extras_added.append("delivery_value")

    # Optional per-stock F&O data (rupee OI, rupee daily OI change from our own totals, put/call OI ratio)
    if fo is not None:
        fo_df = read_fo_folder(fo)
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        # Identify exact ex-dates where adjust_for_corporate_actions scaled prices: NSE converts F&O
        # share-count OI on split/bonus/consolidation ex-dates, so fo_oi_chg must be NaN there while
        # rupee fo_oi stays unaffected.
        adj_ratio = df["adj_close"] / df["close"]
        prev_ratio = adj_ratio.groupby(df["ticker"]).shift(1)
        is_ex_date = prev_ratio.notna() & ~np.isclose(adj_ratio, prev_ratio, rtol=1e-9, atol=0.0)
        if not fo_df.empty:
            df["_t_up"] = df["ticker"].str.strip().str.upper()
            df = df.merge(fo_df.rename(columns={"ticker": "_t_up"}), on=["date", "_t_up"], how="left")
            df = df.drop(columns=["_t_up"])
            prev_shares = df.groupby("ticker")["fo_fut_shares"].shift(1)
            df["fo_oi"] = df["fo_fut_shares"] * df["close"]
            df["fo_oi_chg"] = (df["fo_fut_shares"] - prev_shares) * df["close"]
            df.loc[is_ex_date, "fo_oi_chg"] = np.nan
            df = df.drop(columns=["fo_fut_shares"])
        else:
            df["fo_oi"] = np.nan
            df["fo_oi_chg"] = np.nan
            df["fo_pcr"] = np.nan
        extras_added.extend(["fo_oi", "fo_oi_chg", "fo_pcr"])

    # Optional market-wide participant OI (broadcast by date as mkt_* regime fields)
    if participants is not None:
        part_df = read_participant_oi_folder(participants)
        if not part_df.empty:
            df = df.merge(part_df, on="date", how="left")
        else:
            for col in _MKT_COLS:
                df[col] = np.nan
        extras_added.extend(_MKT_COLS)

    # Optional F&O ban list (0/1 on sessions with a ban file, NaN when no file exists for that day;
    # fo_secban_DDMMYYYY.csv is published evening before trade date t, so aligning to t is no-lookahead)
    if fo_ban is not None:
        ban_map = read_fo_ban_folder(fo_ban)
        up_t = df["ticker"].str.strip().str.upper()
        df["in_fo_ban"] = [
            float("nan") if d not in ban_map else (1.0 if t in ban_map[d] else 0.0)
            for d, t in zip(df["date"], up_t)
        ]
        extras_added.append("in_fo_ban")

    n_sector = 0
    if sectors:
        smap = read_sector_list(sectors)
        df["sector"] = df["ticker"].map(smap).fillna("Other")
        n_sector = int(df.loc[df["sector"] != "Other", "ticker"].nunique())
    cols = [c for c in ("date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "vwap",
                        "delivery_pct", "delivery_value", "fo_oi", "fo_oi_chg", "fo_pcr", "in_fo_ban",
                        *_MKT_COLS, "sector") if c in df.columns]
    df = df[cols].sort_values(["date", "ticker"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp"
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    fsutil.replace(tmp, out)
    out_mb = round(out.stat().st_size / 2**20, 1)
    peak_mem_mb = _peak_rss_mb()
    return {"files": len(files), "skipped": bad, "rows": len(df), "stocks": int(df["ticker"].nunique()),
            "days": int(df["date"].nunique()), "first": str(df["date"].min().date()),
            "last": str(df["date"].max().date()), "adjustments": n_adj, "with_sector": n_sector,
            "etfs_dropped": n_etf, "etfs_dropped_by_list": by_list, "etfs_dropped_by_isin": by_isin,
            "extras": extras_added, "years": years_summary, "out_mb": out_mb, "peak_mem_mb": peak_mem_mb,
            "out": str(out)}

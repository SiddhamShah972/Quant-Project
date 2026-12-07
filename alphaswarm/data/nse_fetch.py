"""Download NSE India's daily bhavcopy files from the exchange's own public archive.

Free, official and exact: these are the files NSE itself publishes after every
session (https://nsearchives.nseindia.com). For each trading day the richest
file available is fetched:

* ``sec_bhavdata_full_DDMMYYYY.csv``  late 2019 onward: prices plus average price and delivery %
* ``BhavCopy_NSE_CM_..._YYYYMMDD_...`` 8 July 2024 onward (UDiFF format)
* ``cmDDMONYYYYbhav.csv.zip``          up to 5 July 2024 (classic format), back to the 1990s

Weekends are checked with a single request each: NSE holds special sessions on
some Saturdays and Sundays (Budget day, disaster-recovery drills, Diwali muhurat),
and missing one would make the next day's prices look like a split. Every file is checked to hold the day it is named for:
on a holiday the archive serves a copy of the previous day's file, and a few
files are mislabelled (``sec_bhavdata_full_30092019.csv`` holds 27 June 2019),
so a file with the wrong date is never used; the next source is tried, and a
day no source has is recorded as a holiday. Files already downloaded are not fetched again,
so a run can be interrupted and resumed, and a daily run only fetches the new day.
The archive is asked politely: one request at a time with a pause between them.
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .. import fsutil

log = logging.getLogger(__name__)

__all__ = [
    "fetch_bhavcopies",
    "fetch_monthly_isins",
    "fetch_fo_bhavcopies",
    "fetch_participant_oi",
    "fetch_fo_ban",
    "fetch_mto_delivery",
    "fetch_sector_list",
    "fetch_etf_list",
    "fetch_corporate_actions",
    "sources_for",
    "isin_source_for",
    "fo_source_for",
]

HOST = "https://nsearchives.nseindia.com"
# NSE's servers refuse requests that do not look like a browser
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36",
           "Accept": "text/csv,application/zip,application/octet-stream,*/*", "Accept-Language": "en-US,en;q=0.9"}
FULL_FROM = dt.date(2019, 7, 1)  # the full bhavcopy (with delivery) exists from late 2019
UDIFF_FROM = dt.date(2024, 7, 8)  # the classic bhavcopy ended on 5 July 2024
MAX_BYTES = 64 * 2**20
MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
MONTH_NAMES = (
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
)


def isin_source_for(day: dt.date) -> tuple[str, str]:
    """(url, file name) of the classic or UDiFF bhavcopy (both carry an ISIN column) for ``day``."""
    if day >= UDIFF_FROM:
        name = f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
        return f"{HOST}/content/cm/{name}", name
    mon = MONTHS[day.month - 1]
    name = f"cm{day:%d}{mon}{day.year}bhav.csv.zip"
    return f"{HOST}/content/historical/EQUITIES/{day.year}/{mon}/{name}", name


def fo_source_for(day: dt.date) -> tuple[str, str]:
    """(url, file name) of NSE's F&O bhavcopy for ``day`` (classic before 8 Jul 2024, UDiFF from 8 Jul 2024)."""
    if day >= UDIFF_FROM:
        name = f"BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
        return f"{HOST}/content/fo/{name}", name
    mon = MONTHS[day.month - 1]
    name = f"fo{day:%d}{mon}{day.year}bhav.csv.zip"
    return f"{HOST}/content/historical/DERIVATIVES/{day.year}/{mon}/{name}", name


def sources_for(day: dt.date) -> list[tuple[str, str]]:
    """(url, file name) to try for a date, best first."""
    out = []
    if day >= FULL_FROM:
        name = f"sec_bhavdata_full_{day:%d%m%Y}.csv"
        out.append((f"{HOST}/products/content/{name}", name))
    out.append(isin_source_for(day))
    return out


_FULL_RE = re.compile(r"(?i)^sec_bhavdata_full_(\d{2})(\d{2})(\d{4})\.csv$")
_UDIFF_RE = re.compile(r"(?i)^bhavcopy_nse_cm_0_0_0_(\d{4})(\d{2})(\d{2})_f_0000\.csv\.zip$")
_CLASSIC_RE = re.compile(r"(?i)^cm(\d{2})([a-z]{3})(\d{4})bhav\.csv\.zip$")


def _file_date(name: str) -> dt.date | None:
    m = _FULL_RE.match(name)
    if m:
        try:
            return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            return None
    m = _UDIFF_RE.match(name)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = _CLASSIC_RE.match(name)
    if m and m.group(2).upper() in MONTHS:
        try:
            return dt.date(int(m.group(3)), MONTHS.index(m.group(2).upper()) + 1, int(m.group(1)))
        except ValueError:
            return None
    return None


class FetchError(RuntimeError):
    pass


def _get(url: str, timeout: float, retries: int, opener=None) -> bytes | None:
    """The file's bytes; None if the archive has no such file (404). Retries network and server errors."""
    opener = opener or urllib.request.build_opener()
    delay = 2.0
    for attempt in range(retries + 1):
        try:
            with opener.open(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as resp:
                data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise FetchError(f"{url}: larger than {MAX_BYTES // 2**20} MB")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 403:
                raise FetchError("NSE refused the request (403): it may be rate-limiting; wait a few minutes and "
                                 "run the same command again (downloaded days are kept)") from None
            err = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            err = exc
        if attempt < retries:
            log.info("retrying %s after %s", url, err)
            time.sleep(delay)
            delay *= 2
    raise FetchError(f"could not download {url}: {err}")


def _head(name: str, data: bytes) -> str | None:
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                return z.read(z.namelist()[0])[:4000].decode("utf-8", "replace").upper()
        return data[:4000].decode("utf-8", "replace").upper()
    except (zipfile.BadZipFile, IndexError, KeyError):
        return None


def _looks_right(name: str, data: bytes) -> bool:
    """A real bhavcopy, not an HTML error page served with status 200."""
    h = _head(name, data)
    return h is not None and ("SYMBOL" in h or "TCKRSYMB" in h)


def _is_for(day: dt.date, name: str, data: bytes) -> bool:
    """The file holds that day's trading. On holidays the archive serves a copy of the previous day's file."""
    h = _head(name, data) or ""
    return day.strftime("%d-%b-%Y").upper() in h or day.isoformat() in h


def fetch_bhavcopies(start: dt.date, end: dt.date, folder: str | Path, pause: float = 0.6, timeout: float = 30.0,
                     retries: int = 3, opener=None, progress=None, actions_dir: str | Path | None = None) -> dict:
    """Download every trading day's bhavcopy in [start, end] into ``folder``. Returns a summary.

    With ``actions_dir`` each session's corporate-action file is saved there as well (splits and
    bonuses: the bhavcopy's prices are not adjusted for them).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if end < start:
        raise ValueError("end date is before start date")
    holidays_file = folder / "holidays.txt"
    known_holidays = set(holidays_file.read_text().split()) if holidays_file.exists() else set()
    got, cached, holidays, n_req, stale, n_ca, bad_files, bad_days = [], 0, [], 0, 0, 0, 0, []

    def actions(d):
        nonlocal n_req, n_ca
        if actions_dir is None or (Path(actions_dir) / f"Bc{d:%d%m%y}.csv").exists():
            return
        if n_req:
            time.sleep(pause)
        n_req += 1
        n_ca += bool(fetch_corporate_actions(d, actions_dir, opener, timeout, retries))

    day = start
    today = dt.date.today()
    while day <= end:
        if day.isoformat() in known_holidays:
            day += dt.timedelta(days=1)
            continue
        srcs = sources_for(day)
        weekend = day.weekday() >= 5
        if weekend:  # special sessions (Budget day, disaster-recovery drills, Diwali muhurat) happen: one request
            srcs = srcs[:1]
        if any((folder / name).exists() for _, name in srcs):
            cached += 1
            actions(day)
            day += dt.timedelta(days=1)
            continue
        found = unusable = False
        for url, name in srcs:
            if n_req:
                time.sleep(pause)
            n_req += 1
            data = _get(url, timeout, retries, opener)
            if data is None:
                continue
            if not _looks_right(name, data):
                # e.g. sec_bhavdata_full_08082022.csv is an Excel file: never saved; the next source is tried
                log.warning("%s from the archive is not a bhavcopy: trying the next source for %s", name, day)
                bad_files += 1
                unusable = True
                continue
            if not _is_for(day, name, data):
                # holds another day's prices: a holiday (the archive repeats the last file) or a mislabelled
                # file (sec_bhavdata_full_30092019 holds 27 June 2019). Try the next source; none = holiday
                log.info("%s holds another day's prices: trying the next source for %s", name, day)
                stale += 1
                continue
            tmp = folder / f".{name}.tmp"
            tmp.write_bytes(data)
            fsutil.replace(tmp, folder / name)
            got.append(name)
            found = True
            break
        if found:
            actions(day)
        if not found and unusable:  # files exist but none is usable: not a holiday, retried on the next run
            bad_days.append(day.isoformat())
        elif not found:
            if not weekend:
                holidays.append(day.isoformat())
            if day < today:  # today's file may simply not be published yet: try again next run
                known_holidays.add(day.isoformat())
        if progress:
            progress(day, found)
        day += dt.timedelta(days=1)
    holidays_file.write_text("\n".join(sorted(known_holidays)) + ("\n" if known_holidays else ""))
    return {"downloaded": len(got), "already_had": cached, "holidays": holidays, "requests": n_req,
            "wrong_date_files": stale, "corporate_action_files": n_ca, "unusable_files": bad_files,
            "days_without_a_usable_file": bad_days, "folder": str(folder)}


def fetch_monthly_isins(start: dt.date, end: dt.date, bhavcopy_dir: str | Path,
                        isin_dir: str | Path | None = None, pause: float = 0.6, timeout: float = 30.0,
                        retries: int = 3, opener=None, progress=None) -> dict:
    """Download one classic (pre-UDiFF) or UDiFF bhavcopy per month into ``bhavcopy/isin/`` for ISIN lookup.

    The full bhavcopy used from late 2019 has no ISIN column, so renamed/delisted ETFs that are no longer
    on today's ETF list cannot be spotted from it alone. Fetching one classic/UDiFF file for the first
    trading day of each month (~12 polite requests/year, cached) gives a symbol -> ISIN map across the
    whole history while keeping those files out of the price folder.
    """
    if end < start:
        raise ValueError("end date is before start date")
    bhavcopy_dir = Path(bhavcopy_dir)
    isin_dir = Path(isin_dir) if isin_dir is not None else bhavcopy_dir / "isin"
    isin_dir.mkdir(parents=True, exist_ok=True)

    # Months already cached under isin_dir (never fetched twice), plus months whose price folder
    # already holds a classic/UDiFF file (those already carry ISINs and are read directly by import_nse).
    have_months: set[tuple[int, int]] = set()
    for p in isin_dir.iterdir():
        if p.is_file() and (_UDIFF_RE.match(p.name) or _CLASSIC_RE.match(p.name)):
            d = _file_date(p.name)
            if d is not None:
                have_months.add((d.year, d.month))

    # Trading days already known from bhavcopy_dir so the first trading day of each month is tried directly
    known_days: dict[tuple[int, int], list[dt.date]] = {}
    if bhavcopy_dir.is_dir():
        for p in bhavcopy_dir.iterdir():
            if p.is_file():
                d = _file_date(p.name)
                if d is not None and start <= d <= end:
                    known_days.setdefault((d.year, d.month), []).append(d)
                    if _UDIFF_RE.match(p.name) or _CLASSIC_RE.match(p.name):
                        have_months.add((d.year, d.month))
    for k in known_days:
        known_days[k] = sorted(set(known_days[k]))

    # Every calendar month overlapping [start, end]
    months: list[tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    got, cached, missing, n_req = [], 0, [], 0
    for ym in months:
        if ym in have_months:
            cached += 1
            continue
        candidates = known_days.get(ym)
        if not candidates:
            # Standalone call with no bhavcopy_dir files for this month: walk weekdays in [start, end]
            first = max(start, dt.date(ym[0], ym[1], 1))
            nxt_y, nxt_m = (ym[0] + 1, 1) if ym[1] == 12 else (ym[0], ym[1] + 1)
            last = min(end, dt.date(nxt_y, nxt_m, 1) - dt.timedelta(days=1))
            candidates = []
            d = first
            while d <= last:
                if d.weekday() < 5:
                    candidates.append(d)
                d += dt.timedelta(days=1)
        found = False
        for day in candidates:
            url, name = isin_source_for(day)
            if (isin_dir / name).exists():
                cached += 1
                found = True
                break
            if n_req:
                time.sleep(pause)
            n_req += 1
            data = _get(url, timeout, retries, opener)
            if data is None or not _looks_right(name, data) or not _is_for(day, name, data):
                continue
            tmp = isin_dir / f".{name}.tmp"
            tmp.write_bytes(data)
            fsutil.replace(tmp, isin_dir / name)
            got.append(name)
            found = True
            break
        if not found:
            missing.append(f"{ym[0]:04d}-{ym[1]:02d}")
            log.warning("no monthly ISIN bhavcopy found for %04d-%02d", ym[0], ym[1])
        if progress:
            progress(ym, found)
    return {"downloaded": len(got), "already_had": cached, "missing_months": missing,
            "requests": n_req, "folder": str(isin_dir)}


def _known_trading_days(start: dt.date, end: dt.date, bhavcopy_dir: str | Path | None = None,
                        only_without_full: bool = False) -> list[dt.date]:
    """Trading dates in ``[start, end]`` from cached bhavcopies (falling back to weekdays if none exist)."""
    if bhavcopy_dir is not None and Path(bhavcopy_dir).is_dir():
        full_days: set[dt.date] = set()
        all_days: set[dt.date] = set()
        for p in Path(bhavcopy_dir).iterdir():
            if not p.is_file():
                continue
            d = _file_date(p.name)
            if d is None or not (start <= d <= end):
                continue
            all_days.add(d)
            if _FULL_RE.match(p.name):
                full_days.add(d)
        if all_days:
            return sorted(all_days - full_days if only_without_full else all_days)
    out: list[dt.date] = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def _fetch_daily_series(
    days: list[dt.date],
    folder: str | Path,
    source_fn,
    looks_right_fn,
    is_for_fn,
    label: str,
    pause: float = 0.6,
    timeout: float = 30.0,
    retries: int = 3,
    opener=None,
    progress=None,
) -> dict:
    """Polite, cached, validated single-request-at-a-time downloader for daily NSE archive files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    holidays_file = folder / "holidays.txt"
    known_holidays = set(holidays_file.read_text().split()) if holidays_file.exists() else set()
    got, cached, holidays, n_req, stale, bad_files, bad_days = [], 0, [], 0, 0, 0, []
    today = dt.date.today()

    for day in days:
        if day.isoformat() in known_holidays:
            continue
        url, name = source_fn(day)
        if (folder / name).exists():
            cached += 1
            continue
        if n_req:
            time.sleep(pause)
        n_req += 1
        data = _get(url, timeout, retries, opener)
        found = unusable = False
        if data is not None:
            if not looks_right_fn(name, data):
                log.warning("%s from the archive is not a valid %s file: skipped for %s", name, label, day)
                bad_files += 1
                unusable = True
            elif not is_for_fn(day, name, data):
                log.info("%s holds another day's %s data: skipped for %s", name, label, day)
                stale += 1
            else:
                tmp = folder / f".{name}.tmp"
                tmp.write_bytes(data)
                fsutil.replace(tmp, folder / name)
                got.append(name)
                found = True
        if not found and unusable:
            bad_days.append(day.isoformat())
        elif not found:
            holidays.append(day.isoformat())
            if day < today:
                known_holidays.add(day.isoformat())
        if progress:
            progress(day, found)

    tmp_h = folder / ".holidays.txt.tmp"
    tmp_h.write_text("\n".join(sorted(known_holidays)) + ("\n" if known_holidays else ""))
    fsutil.replace(tmp_h, holidays_file)
    return {
        "downloaded": len(got),
        "already_had": cached,
        "holidays": holidays,
        "requests": n_req,
        "wrong_date_files": stale,
        "unusable_files": bad_files,
        "days_without_a_usable_file": bad_days,
        "folder": str(folder),
    }


def _fo_looks_right(name: str, data: bytes) -> bool:
    h = _head(name, data)
    return h is not None and ("INSTRUMENT" in h or "FININSTRMTP" in h) and ("OPEN_INT" in h or "OPNINTRST" in h)


def _part_looks_right(name: str, data: bytes) -> bool:
    h = _head(name, data)
    return h is not None and ("CLIENT TYPE" in h or "CLIENT_TYPE" in h) and "FUTURE INDEX LONG" in h


def _part_is_for(day: dt.date, name: str, data: bytes) -> bool:
    """Match title-line date across NSE eras ('January 04, 2012', 'Oct 15 2019', 'Jan 04,2021', 'Mar 21,\"2024\"')."""
    # Normalise commas and stray quotes to spaces so 'Oct 15 2019', 'Jan 04,2021', and 'Mar 21,"2024"' all match.
    h = " ".join(re.sub(r'[,"]+', " ", _head(name, data) or "").split())
    mon = MONTHS[day.month - 1]
    full_mon = MONTH_NAMES[day.month - 1]
    candidates = (
        f"{mon} {day:%d} {day:%Y}",
        f"{mon} {day.day} {day:%Y}",
        f"{full_mon} {day:%d} {day:%Y}",
        f"{full_mon} {day.day} {day:%Y}",
        f"{day:%d}-{mon}-{day:%Y}",
        f"{day:%d}-{full_mon}-{day:%Y}",
        day.isoformat(),
    )
    return any(c in h for c in candidates)


def _ban_looks_right(name: str, data: bytes) -> bool:
    h = _head(name, data)
    return h is not None and "SECURITIES IN BAN" in h


def _ban_is_for(day: dt.date, name: str, data: bytes) -> bool:
    """Match title-line date across NSE eras ('07-December-2010', '02-Jan-2014', '02-JAN-2017')."""
    h = _head(name, data) or ""
    mon = MONTHS[day.month - 1]
    full_mon = MONTH_NAMES[day.month - 1]
    candidates = (
        f"{day:%d}-{mon}-{day:%Y}",
        f"{day.day}-{mon}-{day:%Y}",
        f"{day:%d}-{full_mon}-{day:%Y}",
        f"{day.day}-{full_mon}-{day:%Y}",
        day.isoformat(),
    )
    return any(c in h for c in candidates)


def _mto_looks_right(name: str, data: bytes) -> bool:
    h = _head(name, data)
    return h is not None and ("DELIVERABLE QUANTITY" in h or "10,MTO," in h)


def _mto_is_for(day: dt.date, name: str, data: bytes) -> bool:
    h = _head(name, data) or ""
    return f"10,MTO,{day:%d%m%Y}" in h or day.strftime("%d-%b-%Y").upper() in h


def fetch_fo_bhavcopies(start: dt.date, end: dt.date, folder: str | Path, bhavcopy_dir: str | Path | None = None,
                        pause: float = 0.6, timeout: float = 30.0, retries: int = 3, opener=None,
                        progress=None) -> dict:
    """Download NSE's daily F&O bhavcopies (classic before 8 Jul 2024, UDiFF from 8 Jul 2024) into ``folder``."""
    if end < start:
        raise ValueError("end date is before start date")
    days = _known_trading_days(start, end, bhavcopy_dir)
    return _fetch_daily_series(days, folder, fo_source_for, _fo_looks_right, _is_for, "F&O bhavcopy",
                               pause=pause, timeout=timeout, retries=retries, opener=opener, progress=progress)


def fetch_participant_oi(start: dt.date, end: dt.date, folder: str | Path, bhavcopy_dir: str | Path | None = None,
                         pause: float = 0.6, timeout: float = 30.0, retries: int = 3, opener=None,
                         progress=None) -> dict:
    """Download NSE's daily participant-wise open interest (``fao_participant_oi_DDMMYYYY.csv``) into ``folder``."""
    if end < start:
        raise ValueError("end date is before start date")
    days = _known_trading_days(start, end, bhavcopy_dir)

    def src(d: dt.date) -> tuple[str, str]:
        name = f"fao_participant_oi_{d:%d%m%Y}.csv"
        return f"{HOST}/content/nsccl/{name}", name

    return _fetch_daily_series(days, folder, src, _part_looks_right, _part_is_for, "participant OI",
                               pause=pause, timeout=timeout, retries=retries, opener=opener, progress=progress)


def fetch_fo_ban(start: dt.date, end: dt.date, folder: str | Path, bhavcopy_dir: str | Path | None = None,
                 pause: float = 0.6, timeout: float = 30.0, retries: int = 3, opener=None,
                 progress=None) -> dict:
    """Download NSE's daily F&O ban list (``fo_secban_DDMMYYYY.csv``) into ``folder``.

    Timing: ``fo_secban_DDMMYYYY.csv`` lists securities banned for trade date ``DD-MON-YYYY`` and is
    published on the evening of the previous trading session, so aligning it to its trade date is
    conservative and look-ahead-free.
    """
    if end < start:
        raise ValueError("end date is before start date")
    days = _known_trading_days(start, end, bhavcopy_dir)

    def src(d: dt.date) -> tuple[str, str]:
        name = f"fo_secban_{d:%d%m%Y}.csv"
        return f"{HOST}/archives/fo/sec_ban/{name}", name

    return _fetch_daily_series(days, folder, src, _ban_looks_right, _ban_is_for, "F&O ban list",
                               pause=pause, timeout=timeout, retries=retries, opener=opener, progress=progress)


def fetch_mto_delivery(start: dt.date, end: dt.date, folder: str | Path, bhavcopy_dir: str | Path | None = None,
                       only_missing_delivery: bool = True, pause: float = 0.6, timeout: float = 30.0,
                       retries: int = 3, opener=None, progress=None) -> dict:
    """Download security-wise delivery files (``MTO_DDMMYYYY.DAT``) to backfill missing ``delivery_pct``.

    When ``bhavcopy_dir`` is given and ``only_missing_delivery`` is True, only sessions without a full
    bhavcopy (e.g. pre-2019 classic files or fallback days) are fetched.
    """
    if end < start:
        raise ValueError("end date is before start date")
    days = _known_trading_days(start, end, bhavcopy_dir, only_without_full=only_missing_delivery)

    def src(d: dt.date) -> tuple[str, str]:
        name = f"MTO_{d:%d%m%Y}.DAT"
        return f"{HOST}/archives/equities/mto/{name}", name

    return _fetch_daily_series(days, folder, src, _mto_looks_right, _mto_is_for, "MTO delivery",
                               pause=pause, timeout=timeout, retries=retries, opener=opener, progress=progress)


def fetch_corporate_actions(day: dt.date, folder: str | Path, opener=None, timeout: float = 30.0,
                            retries: int = 3) -> bool | None:
    """Save the day's corporate-action file (``Bcddmmyy.csv``: bonuses, splits, dividends with ex-dates).

    It comes from the day's "PR" archive. True if saved, False if already there, None if NSE has none.
    """
    folder = Path(folder)
    name = f"Bc{day:%d%m%y}.csv"
    if (folder / name).exists():
        return False
    data = _get(f"{HOST}/archives/equities/bhavcopy/pr/PR{day:%d%m%y}.zip", timeout, retries, opener)
    folder.mkdir(parents=True, exist_ok=True)
    text = b"SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
    found = None
    if data is not None:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                bc = [n for n in z.namelist() if n.lower().startswith("bc") and n.lower().endswith(".csv")]
                if bc:
                    info = z.getinfo(bc[0])
                    if info.file_size > MAX_BYTES:
                        raise FetchError(f"PR{day:%d%m%y}.zip: corporate-action file too large")
                    text, found = z.read(info), True
        except zipfile.BadZipFile:
            log.warning("PR%s.zip is not a valid zip: no corporate actions for %s", f"{day:%d%m%y}", day)
    tmp = folder / f".{name}.tmp"
    tmp.write_bytes(text)  # an empty file (header only) remembers that the day has none: not fetched again
    fsutil.replace(tmp, folder / name)
    return found


def fetch_sector_list(folder: str | Path, index: str = "nifty500", opener=None, timeout: float = 30.0) -> Path:
    """NSE's constituent list of an index (company, industry, symbol), for ``import-nse --sectors``."""
    name = f"ind_{index}list.csv"
    data = _get(f"{HOST}/content/indices/{name}", timeout, 3, opener)
    if data is None or b"Symbol" not in data[:200]:
        raise FetchError(f"NSE has no index list {name}")
    out = Path(folder) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{name}.tmp"
    tmp.write_bytes(data)
    fsutil.replace(tmp, out)
    return out


def fetch_etf_list(folder: str | Path, opener=None, timeout: float = 30.0) -> Path:
    """NSE's official list of listed ETFs (``eq_etfseclist.csv``), for ``import-nse --etfs``."""
    name = "eq_etfseclist.csv"
    data = _get(f"{HOST}/content/equities/{name}", timeout, 3, opener)
    if data is None or b"Symbol" not in data[:400]:
        raise FetchError(f"NSE has no ETF list {name}")
    out = Path(folder) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{name}.tmp"
    tmp.write_bytes(data)
    fsutil.replace(tmp, out)
    return out

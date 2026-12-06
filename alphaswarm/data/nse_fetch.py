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
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .. import fsutil

log = logging.getLogger(__name__)

__all__ = ["fetch_bhavcopies", "fetch_sector_list", "fetch_etf_list", "fetch_corporate_actions", "sources_for"]

HOST = "https://nsearchives.nseindia.com"
# NSE's servers refuse requests that do not look like a browser
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36",
           "Accept": "text/csv,application/zip,application/octet-stream,*/*", "Accept-Language": "en-US,en;q=0.9"}
FULL_FROM = dt.date(2019, 7, 1)  # the full bhavcopy (with delivery) exists from late 2019
UDIFF_FROM = dt.date(2024, 7, 8)  # the classic bhavcopy ended on 5 July 2024
MAX_BYTES = 64 * 2**20
MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def sources_for(day: dt.date) -> list[tuple[str, str]]:
    """(url, file name) to try for a date, best first."""
    out = []
    if day >= FULL_FROM:
        name = f"sec_bhavdata_full_{day:%d%m%Y}.csv"
        out.append((f"{HOST}/products/content/{name}", name))
    if day >= UDIFF_FROM:
        name = f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
        out.append((f"{HOST}/content/cm/{name}", name))
    else:
        mon = MONTHS[day.month - 1]
        name = f"cm{day:%d}{mon}{day.year}bhav.csv.zip"
        out.append((f"{HOST}/content/historical/EQUITIES/{day.year}/{mon}/{name}", name))
    return out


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

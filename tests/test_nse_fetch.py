"""NSE archive downloader, offline: a fake archive stands in for nsearchives.nseindia.com."""

import datetime as dt
import io
import urllib.error
import zipfile

import pytest

from alphaswarm.data import nse_fetch
from alphaswarm.data.nse_fetch import FetchError, fetch_bhavcopies, sources_for


def _full(day, ref=None):
    ref = ref or day
    return (f"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, "
            f"TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
            f"AAA, EQ, {ref:%d-%b-%Y}, 10, 10, 11, 9, 10, 10.5, 10.2, 100, 0.01, 5, 50, 50.00\n").encode()


def _classic_zip(day):
    text = ("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
            f"AAA,EQ,10,11,9,10.5,10.5,10,100,1000,{day:%d-%b-%Y}".upper() + ",5,INE1,\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", text)
    return buf.getvalue()


class FakeArchive:
    """Serves files by name; records every request (and its headers)."""

    def __init__(self, files):
        self.files, self.requests = files, []

    def open(self, req, timeout=None):
        self.requests.append(req)
        name = req.full_url.rsplit("/", 1)[1]
        if name not in self.files:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        body = self.files[name]
        if isinstance(body, Exception):
            raise body
        return io.BytesIO(body)


def test_sources_by_date():
    assert [n for _, n in sources_for(dt.date(2018, 1, 2))] == ["cm02JAN2018bhav.csv.zip"]
    assert [n for _, n in sources_for(dt.date(2024, 7, 5))] == ["sec_bhavdata_full_05072024.csv",
                                                                 "cm05JUL2024bhav.csv.zip"]
    assert [n for _, n in sources_for(dt.date(2024, 7, 8))] == ["sec_bhavdata_full_08072024.csv",
                                                                 "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip"]


def test_download_skips_weekends_holidays_and_wrong_date_files(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_fetch.time, "sleep", lambda s: None)
    mon, tue, wed, thu = (dt.date(2019, 9, 30) + dt.timedelta(days=i) for i in range(4))
    arc = FakeArchive({
        f"sec_bhavdata_full_{mon:%d%m%Y}.csv": _full(mon, ref=dt.date(2019, 6, 27)),  # mislabelled in the archive
        f"cm{mon:%d}SEP2019bhav.csv.zip": _classic_zip(mon),
        f"sec_bhavdata_full_{tue:%d%m%Y}.csv": _full(tue),
        f"sec_bhavdata_full_{wed:%d%m%Y}.csv": _full(tue),  # holiday: a copy of the day before
        f"sec_bhavdata_full_{thu:%d%m%Y}.csv": _full(thu),
    })
    r = fetch_bhavcopies(mon, dt.date(2019, 10, 6), tmp_path, opener=arc)  # through Sunday
    assert r["downloaded"] == 3 and r["holidays"] == ["2019-10-02", "2019-10-04"] and r["wrong_date_files"] == 2
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix != ".txt") == [
        "cm30SEP2019bhav.csv.zip", "sec_bhavdata_full_01102019.csv", "sec_bhavdata_full_03102019.csv"]
    assert all("Mozilla" in q.headers["User-agent"] for q in arc.requests), "NSE refuses non-browser clients"
    n = len(arc.requests)
    r = fetch_bhavcopies(mon, dt.date(2019, 10, 6), tmp_path, opener=arc)
    assert r["downloaded"] == 0 and len(arc.requests) == n, "a rerun downloads nothing: files and holidays kept"


def test_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_fetch.time, "sleep", lambda s: None)
    day = dt.date(2025, 11, 3)
    html = FakeArchive({f"sec_bhavdata_full_{day:%d%m%Y}.csv": b"PK\x03\x04 an Excel file named .csv"})
    r = fetch_bhavcopies(day, day, tmp_path / "a", opener=html)
    assert not list((tmp_path / "a").glob("*.csv")), "nothing saved"
    assert r["days_without_a_usable_file"] == [day.isoformat()] and not r["holidays"], "not mistaken for a holiday"
    assert day.isoformat() not in (tmp_path / "a" / "holidays.txt").read_text(), "retried on the next run"
    old = dt.date(2022, 8, 8)  # the real case: the full file is Excel, the classic file is fine
    arc = FakeArchive({f"sec_bhavdata_full_{old:%d%m%Y}.csv": b"PK\x03\x04 xlsx", "cm08AUG2022bhav.csv.zip":
                       _classic_zip(old)})
    r = fetch_bhavcopies(old, old, tmp_path / "e", opener=arc)
    assert r["downloaded"] == 1 and r["unusable_files"] == 1 and (tmp_path / "e" / "cm08AUG2022bhav.csv.zip").exists()
    blocked = FakeArchive({f"sec_bhavdata_full_{day:%d%m%Y}.csv":
                           urllib.error.HTTPError("u", 403, "Forbidden", {}, None)})
    with pytest.raises(FetchError, match="403"):
        fetch_bhavcopies(day, day, tmp_path / "b", opener=blocked)
    down = FakeArchive({f"sec_bhavdata_full_{day:%d%m%Y}.csv": urllib.error.URLError("timed out")})
    with pytest.raises(FetchError, match="could not download"):
        fetch_bhavcopies(day, day, tmp_path / "c", opener=down, retries=2)
    assert len(down.requests) == 3, "retried before giving up"
    with pytest.raises(ValueError):
        fetch_bhavcopies(day, day - dt.timedelta(days=1), tmp_path / "d")


def test_corporate_action_files_saved_once_per_session(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_fetch.time, "sleep", lambda s: None)
    day = dt.date(2025, 6, 13)  # a Friday
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Pd130625.csv", "prices")
        z.writestr("Bc130625.csv", "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,"
                                   "PURPOSE\nEQ,BAJFINANCE,Bajaj Finance,16/06/2025, , ,16/06/2025, , ,BONUS 4:1\n")
    arc = FakeArchive({f"sec_bhavdata_full_{day:%d%m%Y}.csv": _full(day), "PR130625.zip": buf.getvalue()})
    r = fetch_bhavcopies(day, dt.date(2025, 6, 15), tmp_path / "b", opener=arc, actions_dir=tmp_path / "ca")
    assert r["corporate_action_files"] == 1
    assert "BONUS 4:1" in (tmp_path / "ca" / "Bc130625.csv").read_text()
    assert not list((tmp_path / "ca").glob("Bc14*")), "no file for the weekend without a session"
    n = len(arc.requests)
    fetch_bhavcopies(day, dt.date(2025, 6, 15), tmp_path / "b", opener=arc, actions_dir=tmp_path / "ca")
    assert len(arc.requests) == n, "already saved: not fetched again"
    from alphaswarm.data.nse import read_corporate_actions

    acts = read_corporate_actions(tmp_path / "ca")
    assert list(acts["ticker"]) == ["BAJFINANCE"] and acts["factor"].iloc[0] == pytest.approx(0.2)


def test_fetch_etf_list(tmp_path):
    from alphaswarm.data.nse_fetch import fetch_etf_list

    body = b"Symbol,Underlying Asset,SecurityName\nNIFTYBEES,Nifty 50,NIPINDETFNIFTYBEES\n"
    arc = FakeArchive({"eq_etfseclist.csv": body})
    out = fetch_etf_list(tmp_path, opener=arc)
    assert out == tmp_path / "eq_etfseclist.csv" and out.read_bytes() == body
    assert all("Mozilla" in q.headers["User-agent"] for q in arc.requests)

    html = FakeArchive({"eq_etfseclist.csv": b"<html><body>Error</body></html>"})
    with pytest.raises(FetchError):
        fetch_etf_list(tmp_path / "bad", opener=html)
    with pytest.raises(FetchError):
        fetch_etf_list(tmp_path / "missing", opener=FakeArchive({}))


def _udiff_zip(day):
    text = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,"
            "LastPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal\n"
            f"{day:%Y-%m-%d},{day:%Y-%m-%d},CM,NSE,STK,1,INE000,AAA,EQ,10,11,9,10.5,10.5,10,100,1000\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", text)
    return buf.getvalue()


def test_fetch_monthly_isins(tmp_path, monkeypatch):
    from alphaswarm.data.nse_fetch import fetch_monthly_isins

    monkeypatch.setattr(nse_fetch.time, "sleep", lambda s: None)
    bhav = tmp_path / "bhavcopy"
    bhav.mkdir()
    # Pretend full bhavcopies were already downloaded for trading days in June and August 2024
    # (spanning the 8 Jul 2024 classic -> UDiFF switch).
    for d in (dt.date(2024, 6, 3), dt.date(2024, 6, 4), dt.date(2024, 8, 1)):
        (bhav / f"sec_bhavdata_full_{d:%d%m%Y}.csv").write_bytes(_full(d))

    # June 3 classic file is missing (404), so it falls back to June 4; July has no files; August uses UDiFF.
    arc = FakeArchive({
        "cm04JUN2024bhav.csv.zip": _classic_zip(dt.date(2024, 6, 4)),
        "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip": _udiff_zip(dt.date(2024, 7, 8)),
        "BhavCopy_NSE_CM_0_0_0_20240801_F_0000.csv.zip": _udiff_zip(dt.date(2024, 8, 1)),
    })
    r = fetch_monthly_isins(dt.date(2024, 6, 1), dt.date(2024, 8, 5), bhav, opener=arc)
    assert r["downloaded"] == 3 and r["already_had"] == 0 and not r["missing_months"]
    isin_dir = bhav / "isin"
    assert sorted(p.name for p in isin_dir.iterdir()) == [
        "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip",
        "BhavCopy_NSE_CM_0_0_0_20240801_F_0000.csv.zip",
        "cm04JUN2024bhav.csv.zip",
    ]
    n_req = len(arc.requests)
    r2 = fetch_monthly_isins(dt.date(2024, 6, 1), dt.date(2024, 8, 5), bhav, opener=arc)
    assert r2["downloaded"] == 0 and r2["already_had"] == 3 and len(arc.requests) == n_req, "cached months skipped"

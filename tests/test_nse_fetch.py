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

    # A month that already has a classic bhavcopy in bhavcopy_dir is NOT fetched again into bhavcopy/isin/
    d_old = dt.date(2018, 5, 2)
    (bhav / "cm02MAY2018bhav.csv.zip").write_bytes(_classic_zip(d_old))
    before = len(arc.requests)
    r3 = fetch_monthly_isins(dt.date(2018, 5, 1), dt.date(2018, 5, 31), bhav, opener=arc)
    assert r3["downloaded"] == 0 and r3["already_had"] == 1 and len(arc.requests) == before


def _fo_classic_zip(day, ref=None):
    ref = ref or day
    text = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
        "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,\n"
        f"FUTSTK,RELIANCE,28-Jan-2021,0,XX,1990,2000,1980,1995,1995,100,500,250000,5000,{ref:%d-%b-%Y}".upper() + ",\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"fo{ref:%d%b%Y}bhav.csv", text)
    return buf.getvalue()


def _fo_udiff_zip(day, ref=None):
    ref = ref or day
    text = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
        "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
        "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal\n"
        f"{ref:%Y-%m-%d},{ref:%Y-%m-%d},FO,NSE,STF,1,,RELIANCE,,2024-07-25,2024-07-25,0.00,,RELIANCE24JULFUT,"
        "3000,3010,2990,3005,3005,2995,3000,3005,500000,10000,200,1000000\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"BhavCopy_NSE_FO_0_0_0_{ref:%Y%m%d}_F_0000.csv", text)
    return buf.getvalue()


def _part_oi_csv(date_label: str):
    return (
        f'""Participant wise Open Interest (no. of contracts) in Equity Derivatives as on {date_label}"",,,,,,,,,,,,,,\n'
        "Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short\t,"
        "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,"
        "Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Put Short,"
        "Total Long Contracts,Total Short Contracts\n"
        "FII,100,50,200,100,10,20,30,40,5,5,5,5,320,200\n"
    ).encode()


def _ban_csv(day, syms=(), ref=None):
    ref = ref or day
    if not syms:
        return f"Securities in Ban For Trade Date {ref:%d-%b-%Y}: NIL\n".upper().encode()
    lines = [f"Securities in Ban For Trade Date {ref:%d-%b-%Y}:".upper()]
    lines += [f"{i},{s}" for i, s in enumerate(syms, 1)]
    return ("\n".join(lines) + "\n").encode()


def _mto_dat(day, ref=None):
    ref = ref or day
    return (
        "Security Wise Delivery Position - Compulsory Rolling Settlement\n"
        f"10,MTO,{ref:%d%m%Y},1000,0000001\n"
        f"Trade Date <{ref:%d-%b-%Y}>,Settlement Type <N>\n".upper()
        + "Record Type,Sr No,Name of Security,Quantity Traded,Deliverable Quantity,% of Deliverable Quantity\n"
        "20,1,RELIANCE,EQ,10000,6000,60.00\n"
    ).encode()


def test_fetch_fo_participant_ban_and_mto_with_validation(tmp_path, monkeypatch):
    from alphaswarm.data.nse_fetch import (
        fetch_fo_ban,
        fetch_fo_bhavcopies,
        fetch_mto_delivery,
        fetch_participant_oi,
        fo_source_for,
    )

    monkeypatch.setattr(nse_fetch.time, "sleep", lambda s: None)
    assert fo_source_for(dt.date(2024, 7, 5))[1] == "fo05JUL2024bhav.csv.zip"
    assert fo_source_for(dt.date(2024, 7, 8))[1] == "BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip"

    # 4 weekdays across the classic -> UDiFF switch: Fri Jul 5 (valid), Mon Jul 8 (valid),
    # Tue Jul 9 (wrong date), Wed Jul 10 (HTML error page), Thu Jul 11 (404 holiday)
    d5, d8, d9, d10, d11 = (dt.date(2024, 7, 5), dt.date(2024, 7, 8), dt.date(2024, 7, 9),
                            dt.date(2024, 7, 10), dt.date(2024, 7, 11))
    arc = FakeArchive({
        "fo05JUL2024bhav.csv.zip": _fo_classic_zip(d5),
        "BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip": _fo_udiff_zip(d8),
        "BhavCopy_NSE_FO_0_0_0_20240709_F_0000.csv.zip": _fo_udiff_zip(d9, ref=d8),  # wrong date!
        "BhavCopy_NSE_FO_0_0_0_20240710_F_0000.csv.zip": b"<html>502 Bad Gateway</html>",
        "fao_participant_oi_05072024.csv": _part_oi_csv("Jul 05,2024"),   # no space after comma (2021 style)
        "fao_participant_oi_08072024.csv": _part_oi_csv("Jul 08, 2024"),  # space after comma (2026 style)
        "fao_participant_oi_09072024.csv": _part_oi_csv("Jul 08, 2024"),  # wrong date!
        "fao_participant_oi_10072024.csv": b"<html>error</html>",
        "fo_secban_05072024.csv": _ban_csv(d5, syms=()),
        "fo_secban_08072024.csv": _ban_csv(d8, syms=("AMBUJACEM",)),
        "fo_secban_09072024.csv": _ban_csv(d9, ref=d8),  # wrong date!
        "fo_secban_10072024.csv": b"<html>error</html>",
        "MTO_05072024.DAT": _mto_dat(d5),
        "MTO_08072024.DAT": _mto_dat(d8),
        "MTO_09072024.DAT": _mto_dat(d9, ref=d8),
        "MTO_10072024.DAT": b"<html>error</html>",
    })

    for fn, sub in (
        (fetch_fo_bhavcopies, "fo"),
        (fetch_participant_oi, "part"),
        (fetch_fo_ban, "ban"),
        (fetch_mto_delivery, "mto"),
    ):
        r = fn(d5, d11, tmp_path / sub, opener=arc)
        assert r["downloaded"] == 2, f"{sub}: {r}"
        assert r["wrong_date_files"] == 1
        assert r["unusable_files"] == 1
        assert r["days_without_a_usable_file"] == [d10.isoformat()]
        assert d9.isoformat() in r["holidays"] and d11.isoformat() in r["holidays"]
        # Rerun skips cached days and known holidays; only bad day d10 is retried
        before = len(arc.requests)
        r2 = fn(d5, d11, tmp_path / sub, opener=arc)
        assert r2["already_had"] == 2 and len(arc.requests) - before == 1

    # MTO only_missing_delivery skips days that already have a full bhavcopy
    bhav = tmp_path / "bhav"
    bhav.mkdir()
    (bhav / f"sec_bhavdata_full_{d8:%d%m%Y}.csv").write_bytes(_full(d8))
    (bhav / f"cm{d5:%d}JUL2024bhav.csv.zip").write_bytes(_classic_zip(d5))
    rm = fetch_mto_delivery(d5, d8, tmp_path / "mto_missing", bhavcopy_dir=bhav, opener=arc)
    assert rm["downloaded"] == 1 and (tmp_path / "mto_missing" / "MTO_05072024.DAT").exists()
    assert not (tmp_path / "mto_missing" / "MTO_08072024.DAT").exists()


def test_per_source_holidays_isolated_participant_404s_do_not_block_other_sources(tmp_path, monkeypatch):
    """Participant-OI 404s in 2010-2011 record only in participants/holidays.txt, never affecting other sources."""
    from alphaswarm.data.nse_fetch import (
        fetch_bhavcopies,
        fetch_fo_ban,
        fetch_fo_bhavcopies,
        fetch_mto_delivery,
        fetch_participant_oi,
    )

    monkeypatch.setattr(nse_fetch.time, "sleep", lambda s: None)
    d2011 = dt.date(2011, 1, 4)
    d2012 = dt.date(2012, 1, 4)
    part_2012 = (
        '"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on January 04, 2012",,,,,,,,,,,,,,\n'
        "CLIENT_TYPE,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short,"
        "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,"
        "Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Put Short,"
        "Total Long Contracts,Total Short Contracts\n"
        "FII,100,50,200,100,10,20,30,40,5,5,5,5,320,200\n"
    ).encode()
    ban_2011 = b"Securities in Ban For Trade Date 04-January-2011: NIL\n"

    arc = FakeArchive({
        "cm04JAN2011bhav.csv.zip": _classic_zip(d2011),
        "fo04JAN2011bhav.csv.zip": _fo_classic_zip(d2011),
        "MTO_04012011.DAT": _mto_dat(d2011),
        "fo_secban_04012011.csv": ban_2011,
        # Note: fao_participant_oi_04012011.csv intentionally absent (404, as on NSE before 2012)
        "fao_participant_oi_04012012.csv": part_2012,
    })

    bhav_dir = tmp_path / "bhavcopy"
    part_dir = tmp_path / "participants"
    fo_dir = tmp_path / "fo"
    mto_dir = tmp_path / "mto"
    ban_dir = tmp_path / "fo_ban"

    # Run participant OI first so its 404 holiday file is already populated for 2011-01-04
    rp = fetch_participant_oi(d2011, d2011, part_dir, opener=arc)
    assert rp["downloaded"] == 0 and rp["holidays"] == [d2011.isoformat()]
    assert d2011.isoformat() in (part_dir / "holidays.txt").read_text()

    # None of bhavcopy, F&O, MTO, or ban list may treat 2011-01-04 as a holiday
    rb = fetch_bhavcopies(d2011, d2011, bhav_dir, opener=arc)
    rf = fetch_fo_bhavcopies(d2011, d2011, fo_dir, bhavcopy_dir=bhav_dir, opener=arc)
    rm = fetch_mto_delivery(d2011, d2011, mto_dir, bhavcopy_dir=bhav_dir, opener=arc)
    rban = fetch_fo_ban(d2011, d2011, ban_dir, bhavcopy_dir=bhav_dir, opener=arc)

    assert rb["downloaded"] == 1 and rb["holidays"] == []
    assert rf["downloaded"] == 1 and rf["holidays"] == []
    assert rm["downloaded"] == 1 and rm["holidays"] == []
    assert rban["downloaded"] == 1 and rban["holidays"] == []
    for sub in (bhav_dir, fo_dir, mto_dir, ban_dir):
        hf = sub / "holidays.txt"
        assert d2011.isoformat() not in (hf.read_text() if hf.exists() else "")

    # Early-2012 participant OI (CLIENT_TYPE + full month name) downloads cleanly
    rp2012 = fetch_participant_oi(d2012, d2012, part_dir, opener=arc)
    assert rp2012["downloaded"] == 1 and (part_dir / "fao_participant_oi_04012012.csv").exists()

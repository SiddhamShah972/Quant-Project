"""Upgrade 2 NSE extra datasets: delivery backfill/value, F&O OI & PCR, participant OI, F&O ban list."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from alphaswarm.data.loaders import load_table
from alphaswarm.data.nse import (
    BhavcopyError,
    import_nse,
    read_fo_ban,
    read_fo_bhavcopy,
    read_mto_delivery,
    read_participant_oi,
)


def _full_cm(day, rows):
    lines = [
        "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, "
        "AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER"
    ]
    for t, c, p, v, dpct in rows:
        lines.append(
            f"{t}, EQ, {day:%d-%b-%Y}, {p}, {c}, {c}, {c}, {c}, {c}, {c}, {v}, {v * c / 1e5:.4f}, 10, "
            f"{int(v * dpct / 100)}, {dpct:.2f}"
        )
    return "\n".join(lines) + "\n"


def _classic_cm(day, rows):
    lines = ["SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,"]
    for t, c, p, v in rows:
        lines.append(f"{t},EQ,{c},{c},{c},{c},{c},{p},{v},{v * c},{day:%d-%b-%Y},10,INE000,")
    return "\n".join(lines) + "\n"


def _fo_classic(day, fut_rows, opt_rows):
    lines = [
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
        "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,"
    ]
    for sym, exp, oi, chg in fut_rows:
        lines.append(f"FUTSTK,{sym},{exp},0,XX,100,100,100,100,100,10,10,{oi},{chg},{day:%d-%b-%Y}".upper() + ",")
    for sym, exp, typ, oi in opt_rows:
        lines.append(f"OPTSTK,{sym},{exp},100,{typ},5,5,5,5,5,10,1,{oi},0,{day:%d-%b-%Y}".upper() + ",")
    # Index futures/options must be ignored by per-stock parser
    lines.append(f"FUTIDX,NIFTY,28-Jan-2024,0,XX,20000,20000,20000,20000,20000,100,100,999999,1000,{day:%d-%b-%Y}".upper() + ",")
    return "\n".join(lines) + "\n"


def _fo_udiff(day, fut_rows, opt_rows):
    lines = [
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
        "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
        "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal"
    ]
    for sym, exp, oi, chg in fut_rows:
        lines.append(
            f"{day:%Y-%m-%d},{day:%Y-%m-%d},FO,NSE,STF,1,,{sym},,{exp},{exp},0.00,,{sym}FUT,"
            f"100,100,100,100,100,100,100,100,{oi},{chg},10,1000"
        )
    for sym, exp, typ, oi in opt_rows:
        lines.append(
            f"{day:%Y-%m-%d},{day:%Y-%m-%d},FO,NSE,STO,2,,{sym},,{exp},{exp},100.00,{typ},{sym}OPT,"
            f"5,5,5,5,5,5,100,5,{oi},0,10,100"
        )
    lines.append(
        f"{day:%Y-%m-%d},{day:%Y-%m-%d},FO,NSE,IDF,3,,NIFTY,,2024-07-25,2024-07-25,0.00,,NIFTYFUT,"
        f"20000,20000,20000,20000,20000,20000,20000,20000,999999,1000,100,10000"
    )
    return "\n".join(lines) + "\n"


def _part_oi(date_label: str, fii_fut_l=300, fii_fut_s=100, dii_stk_l=100, dii_stk_s=300):
    return (
        f'""Participant wise Open Interest (no. of contracts) in Equity Derivatives as on {date_label}"",,,,,,,,,,,,,,\n'
        "Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short\t,"
        "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,"
        "Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Put Short,"
        "Total Long Contracts,Total Short Contracts\n"
        f"Client,200,200,500,100,100,100,100,100,10,10,10,10,920,520\n"
        f"DII,50,50,{dii_stk_l},{dii_stk_s},10,10,10,10,1,1,1,1,172,372\n"
        f"FII,{fii_fut_l},{fii_fut_s},400,200,300,100,100,300,5,5,5,5,1110,710\n"
        f"Pro,100,300,200,200,50,50,50,50,2,2,2,2,404,604\n"
        f"TOTAL,650,650,1200,800,460,260,260,460,18,18,18,18,2606,2206\n"
    )


def _ban_text(day, syms=()):
    if not syms:
        return f"Securities in Ban For Trade Date {day:%d-%b-%Y}: NIL\n".upper()
    return "\n".join([f"Securities in Ban For Trade Date {day:%d-%b-%Y}:".upper()] + [f"{i},{s}" for i, s in enumerate(syms, 1)]) + "\n"


def _mto_text(day, rows):
    lines = [
        "Security Wise Delivery Position - Compulsory Rolling Settlement",
        f"10,MTO,{day:%d%m%Y},100000,0000002",
        f"Trade Date <{day:%d-%b-%Y}>,Settlement Type <N>".upper(),
        "Record Type,Sr No,Name of Security,Quantity Traded,Deliverable Quantity,% of Deliverable Quantity",
    ]
    for i, (sym, ser, qty, dqty, pct) in enumerate(rows, 1):
        lines.append(f"20,{i},{sym},{ser},{qty},{dqty},{pct:.2f}")
    return "\n".join(lines) + "\n"


def test_parsers_handle_real_layouts_and_reject_html_error_pages(tmp_path):
    d1, d2 = pd.Timestamp("2024-07-05"), pd.Timestamp("2024-07-08")

    # Classic F&O ZIP + UDiFF F&O ZIP
    c_zip = tmp_path / "fo05JUL2024bhav.csv.zip"
    with zipfile.ZipFile(c_zip, "w") as z:
        z.writestr("fo05JUL2024bhav.csv", _fo_classic(
            d1, [("AAA", "25-Jul-2024", 1000, 100), ("AAA", "29-Aug-2024", 500, 50)],
            [("AAA", "25-Jul-2024", "PE", 600), ("AAA", "25-Jul-2024", "CE", 400)],
        ))
    fc = read_fo_bhavcopy(c_zip)
    assert list(fc["ticker"]) == ["AAA"] and fc["fo_fut_shares"].iloc[0] == 1500.0
    assert fc["fo_pcr"].iloc[0] == pytest.approx(1.5)

    u_zip = tmp_path / "BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip"
    with zipfile.ZipFile(u_zip, "w") as z:
        z.writestr("BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv", _fo_udiff(
            d2, [("AAA", "2024-07-25", 1200, -50), ("AAA", "2024-08-29", 600, 100)],
            [("AAA", "2024-07-25", "PE", 300), ("AAA", "2024-07-25", "CE", 600)],
        ))
    fu = read_fo_bhavcopy(u_zip)
    assert list(fu["ticker"]) == ["AAA"] and fu["fo_fut_shares"].iloc[0] == 1800.0
    assert fu["fo_pcr"].iloc[0] == pytest.approx(0.5)

    # Participant OI (both 2021 no-space and 2026 spaced dates)
    p1 = tmp_path / "fao_participant_oi_05072024.csv"
    p1.write_text(_part_oi("Jul 05,2024", fii_fut_l=300, fii_fut_s=100, dii_stk_l=100, dii_stk_s=300))
    dfp1 = read_participant_oi(p1)
    assert dfp1["date"].iloc[0] == d1
    assert dfp1["mkt_fii_idx_fut_net"].iloc[0] == pytest.approx(0.5)
    assert dfp1["mkt_dii_stk_fut_net"].iloc[0] == pytest.approx(-0.5)
    assert dfp1["mkt_fii_idx_opt_net"].iloc[0] == pytest.approx(0.5)  # (300+300 - 100-100) / 800

    p2 = tmp_path / "fao_participant_oi_08072024.csv"
    p2.write_text(_part_oi("Jul 08, 2024"))
    assert read_participant_oi(p2)["date"].iloc[0] == d2

    # Ban list (NIL and populated)
    b1 = tmp_path / "fo_secban_05072024.csv"
    b1.write_text(_ban_text(d1, syms=()))
    assert read_fo_ban(b1) == (d1, set())
    b2 = tmp_path / "fo_secban_08072024.csv"
    b2.write_text(_ban_text(d2, syms=("AMBUJACEM", "APLAPOLLO")))
    assert read_fo_ban(b2) == (d2, {"AMBUJACEM", "APLAPOLLO"})

    # MTO delivery
    m1 = tmp_path / "MTO_05072024.DAT"
    m1.write_text(_mto_text(d1, [("AAA", "EQ", 1000, 650, 65.0), ("JUNK", "N1", 100, 100, 100.0)]))
    dfm = read_mto_delivery(m1)
    assert list(dfm["ticker"]) == ["AAA"] and dfm["delivery_pct"].iloc[0] == pytest.approx(65.0)

    # HTML error pages rejected by every single-file parser
    html = tmp_path / "err.csv"
    html.write_text("<html><body>403 Forbidden</body></html>")
    for fn in (read_fo_bhavcopy, read_participant_oi, read_fo_ban, read_mto_delivery):
        with pytest.raises(BhavcopyError):
            fn(html)


def test_fo_expiry_rollover_split_masking_and_non_fo_nan(tmp_path):
    """Verify:
    1. Expiry day where near-month disappears gives a continuous fo_oi_chg from our own daily totals.
    2. 1:2 split ex-date sets fo_oi_chg to NaN while fo_oi in rupees stays unchanged.
    3. Non-F&O stock has NaN (not 0) for fo_oi, fo_oi_chg, fo_pcr.
    4. Delivery backfill from MTO fills classic-only days and computes delivery_value.
    5. Default import_nse without extras leaves output unchanged (no extra columns).
    """
    days = pd.bdate_range("2024-06-17", periods=25)
    bhav, fo_dir, part_dir, ban_dir, mto_dir, ca_dir = (
        tmp_path / "bhav", tmp_path / "fo", tmp_path / "part", tmp_path / "ban", tmp_path / "mto", tmp_path / "ca"
    )
    for d in (bhav, fo_dir, part_dir, ban_dir, mto_dir, ca_dir):
        d.mkdir()

    expiry_next = 10  # day 10: near-month contract expires and disappears from the file
    split_day = 15    # day 15: FOSTK undergoes a 1:2 face-value split (raw close 1000 -> 500, OI shares 2x)

    for i, day in enumerate(days):
        px_fo = 500.0 if i >= split_day else 1000.0
        prev_fo = 500.0 if i > split_day else 1000.0
        vol_fo = 20_000 if i >= split_day else 10_000  # Rs 1 Cr turnover every day

        # Day 0 uses classic bhavcopy (no delivery_pct) to test MTO backfill; other days use full bhavcopy.
        if i == 0:
            (bhav / f"cm{day:%d%b%Y}bhav.csv".upper()).write_text(
                _classic_cm(day, [("FOSTK", px_fo, prev_fo, vol_fo), ("CASHONLY", 200.0, 200.0, 50_000)])
            )
            (mto_dir / f"MTO_{day:%d%m%Y}.DAT").write_text(
                _mto_text(day, [("FOSTK", "EQ", vol_fo, int(vol_fo * 0.4), 40.0),
                                ("CASHONLY", "EQ", 50_000, 25_000, 50.0)])
            )
        else:
            (bhav / f"sec_bhavdata_full_{day:%d%m%Y}.csv").write_text(
                _full_cm(day, [("FOSTK", px_fo, prev_fo, vol_fo, 60.0), ("CASHONLY", 200.0, 200.0, 50_000, 50.0)])
            )

        # F&O futures OI in shares for FOSTK (CASHONLY has NO F&O rows at all):
        # - Before expiry_next (days 0..9): near=100_000 + next=20_000 = 120_000 shares
        # - On expiry_next (day 10): near contract disappears, next rises to 115_000 (NSE CHG_IN_OI reports +95_000!)
        #   Our continuous total change is (115_000 - 120_000) * 1000 = -5_000_000 Rs.
        # - Days 11..14: stays 115_000 shares (Rs 11.5 Cr)
        # - On split_day (day 15, 1:2 split, price 1000 -> 500): OI converts to 230_000 shares -> STILL Rs 11.5 Cr!
        # - Days 16..24: 230_000 + (i - 15) * 1000 shares
        if i < expiry_next:
            fut_rows = [("FOSTK", "2024-06-27", 100_000, 0), ("FOSTK", "2024-07-25", 20_000, 0)]
        elif i < split_day:
            fut_rows = [("FOSTK", "2024-07-25", 115_000, 95_000 if i == expiry_next else 0)]
        else:
            fut_rows = [("FOSTK", "2024-07-25", 230_000 + (i - split_day) * 1_000, 115_000 if i == split_day else 1_000)]
        opt_rows = [("FOSTK", "2024-07-25", "PE", 30_000), ("FOSTK", "2024-07-25", "CE", 60_000)]

        # Mix classic (before 8 Jul 2024) and UDiFF (from 8 Jul 2024) seamlessly
        if day < pd.Timestamp("2024-07-08"):
            with zipfile.ZipFile(fo_dir / f"fo{day:%d%b%Y}bhav.csv.zip".upper(), "w") as z:
                z.writestr("fo.csv", _fo_classic(day, fut_rows, opt_rows))
        else:
            with zipfile.ZipFile(fo_dir / f"BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip", "w") as z:
                z.writestr("fo.csv", _fo_udiff(day, fut_rows, opt_rows))

        (part_dir / f"fao_participant_oi_{day:%d%m%Y}.csv").write_text(_part_oi(f"{day:%b %d, %Y}"))
        (ban_dir / f"fo_secban_{day:%d%m%Y}.csv").write_text(_ban_text(day, syms=("FOSTK",) if i == 5 else ()))

    ex = days[split_day]
    (ca_dir / f"Bc{days[split_day - 2]:%d%m%y}.csv").write_text(
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
        f"EQ,FOSTK,FO Stock,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,FV SPLT FRM RS 10 TO RS 5\n"
    )

    # Default import_nse with no extras must leave out all Upgrade 2 columns
    base_out = tmp_path / "base.csv"
    r_base = import_nse([bhav], base_out, actions=ca_dir, min_days=20)
    assert r_base["extras"] == []
    base_cols = set(pd.read_csv(base_out, nrows=1).columns)
    assert not ({"delivery_value", "fo_oi", "fo_oi_chg", "fo_pcr", "in_fo_ban", "mkt_fii_idx_fut_net"} & base_cols)

    # Full Upgrade 2 merge
    u2_out = tmp_path / "u2.csv"
    r_u2 = import_nse(
        [bhav], u2_out, actions=ca_dir, min_days=20,
        delivery_value=True, mto=mto_dir, fo=fo_dir, participants=part_dir, fo_ban=ban_dir,
    )
    assert r_u2["adjustments"] == 1
    panel = load_table(u2_out)
    j_fo = list(panel.assets).index("FOSTK")
    j_cash = list(panel.assets).index("CASHONLY")

    # 1. Delivery backfill on day 0 (classic) + delivery_value = Rs 1 Cr * 40% = Rs 40 lakh (day 0), 60% = Rs 60 lakh (day 1+)
    assert panel.fields["delivery_pct"][0, j_fo] == pytest.approx(40.0)
    assert panel.fields["delivery_value"][0, j_fo] == pytest.approx(4e6)
    assert panel.fields["delivery_value"][1, j_fo] == pytest.approx(6e6)
    assert panel.fields["delivery_value"][split_day, j_fo] == pytest.approx(6e6), "split-invariant rupee delivery_value"

    # 2. First F&O day has NaN fo_oi_chg; expiry rollover day 10 has continuous -5M Rs (NOT NSE's bogus +95M!)
    assert np.isnan(panel.fields["fo_oi_chg"][0, j_fo])
    assert panel.fields["fo_oi"][expiry_next - 1, j_fo] == pytest.approx(120_000 * 1000.0)
    assert panel.fields["fo_oi"][expiry_next, j_fo] == pytest.approx(115_000 * 1000.0)
    assert panel.fields["fo_oi_chg"][expiry_next, j_fo] == pytest.approx(-5_000 * 1000.0)
    assert panel.fields["fo_pcr"][expiry_next, j_fo] == pytest.approx(0.5)

    # 3. 1:2 split ex-date (day 15): fo_oi_chg is NaN, while fo_oi in rupees is completely unchanged (Rs 11.5 Cr)
    assert np.isnan(panel.fields["fo_oi_chg"][split_day, j_fo])
    assert panel.fields["fo_oi"][split_day, j_fo] == pytest.approx(panel.fields["fo_oi"][split_day - 1, j_fo])
    assert panel.fields["fo_oi_chg"][split_day + 1, j_fo] == pytest.approx(1_000 * 500.0), "resumes cleanly next day"

    # 4. Non-F&O stock has NaN, NEVER 0, for F&O columns
    for col in ("fo_oi", "fo_oi_chg", "fo_pcr"):
        assert np.isnan(panel.fields[col][:, j_cash]).all(), f"{col} must be NaN for non-F&O stock"

    # 5. Ban list: 1.0 on day 5 for FOSTK, 0.0 elsewhere
    assert panel.fields["in_fo_ban"][5, j_fo] == 1.0
    assert panel.fields["in_fo_ban"][5, j_cash] == 0.0
    assert panel.fields["in_fo_ban"][6, j_fo] == 0.0

    # 6. Participant OI broadcast identically across stocks on each day, units correct
    assert np.allclose(panel.fields["mkt_fii_idx_fut_net"][:, j_fo], 0.5)
    assert np.allclose(panel.fields["mkt_fii_idx_fut_net"][:, j_cash], 0.5)
    assert panel.field_units["delivery_value"] == "value"
    assert panel.field_units["fo_oi"] == "value"
    assert panel.field_units["fo_oi_chg"] == "value"


def test_extras_no_lookahead_under_truncation(tmp_path):
    """Importing with or without the last 10 days (including a future 1:2 split) gives identical
    Upgrade 2 field values for every day before the cut."""
    days = pd.bdate_range("2024-06-03", periods=35)
    cut = 25
    split_day = 30  # inside the last 10 days that get cut

    def build_tree(root, n_days, with_split: bool):
        bhav, fo_dir, part_dir, ban_dir, ca_dir = (
            root / "bhav", root / "fo", root / "part", root / "ban", root / "ca"
        )
        for d in (bhav, fo_dir, part_dir, ban_dir, ca_dir):
            d.mkdir(parents=True)
        for i, day in enumerate(days[:n_days]):
            px = 500.0 if (with_split and i >= split_day) else 1000.0
            prev = 500.0 if (with_split and i > split_day) else 1000.0
            vol = 20_000 if (with_split and i >= split_day) else 10_000
            oi = 200_000 if (with_split and i >= split_day) else 100_000 + i * 500
            (bhav / f"sec_bhavdata_full_{day:%d%m%Y}.csv").write_text(
                _full_cm(day, [("STK", px, prev, vol, 50.0 + (i % 10)), ("CASH", 100.0, 100.0, 10_000, 40.0)])
            )
            with zipfile.ZipFile(fo_dir / f"BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip", "w") as z:
                z.writestr("fo.csv", _fo_udiff(
                    day, [("STK", "2024-07-25", oi, 500)],
                    [("STK", "2024-07-25", "PE", 1000 + i * 10), ("STK", "2024-07-25", "CE", 2000)],
                ))
            (part_dir / f"fao_participant_oi_{day:%d%m%Y}.csv").write_text(
                _part_oi(f"{day:%b %d, %Y}", fii_fut_l=200 + i * 5, fii_fut_s=100)
            )
            (ban_dir / f"fo_secban_{day:%d%m%Y}.csv").write_text(_ban_text(day, syms=("STK",) if i == 12 else ()))
        if with_split:
            ex = days[split_day]
            (ca_dir / f"Bc{days[split_day - 2]:%d%m%y}.csv").write_text(
                "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
                f"EQ,STK,Stock,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,FV SPLT FRM RS 10 TO RS 5\n"
            )
        out_csv = root / "out.csv"
        import_nse([bhav], out_csv, actions=ca_dir, min_days=20,
                   delivery_value=True, fo=fo_dir, participants=part_dir, fo_ban=ban_dir)
        return load_table(out_csv)

    p_full = build_tree(tmp_path / "full", len(days), with_split=True)
    p_cut = build_tree(tmp_path / "cut", cut, with_split=False)

    check_cols = ("delivery_pct", "delivery_value", "fo_oi", "fo_oi_chg", "fo_pcr", "in_fo_ban",
                  "mkt_fii_idx_fut_net", "mkt_dii_stk_fut_net")
    for col in check_cols:
        a = p_full.fields[col][:cut]
        b = p_cut.fields[col][:cut]
        np.testing.assert_allclose(a, b, rtol=1e-12, equal_nan=True, err_msg=f"look-ahead in {col}")


def test_cli_extras_parsing_and_default_off(tmp_path, monkeypatch):
    from alphaswarm.cli import _parse_extras, main
    from alphaswarm.data import nse_fetch

    assert _parse_extras("") == set()
    assert _parse_extras("fo,participants,ban") == {"fo", "participants", "ban"}
    assert _parse_extras("all") == {"delivery", "fo", "participants", "ban"}
    with pytest.raises(ValueError, match="unknown --extras"):
        _parse_extras("fo,bogus")

    called: list[str] = []
    stub = lambda *a, **kw: {"downloaded": 0, "already_had": 0, "holidays": [], "requests": 0,
                             "wrong_date_files": 0, "corporate_action_files": 0, "unusable_files": 0,
                             "days_without_a_usable_file": [], "missing_months": [], "folder": str(tmp_path)}
    monkeypatch.setattr(nse_fetch, "fetch_bhavcopies", stub)
    monkeypatch.setattr(nse_fetch, "fetch_monthly_isins", stub)
    monkeypatch.setattr(nse_fetch, "fetch_etf_list", lambda folder, **kw: tmp_path / "eq_etfseclist.csv")
    monkeypatch.setattr(nse_fetch, "fetch_fo_bhavcopies", lambda *a, **kw: (called.append("fo"), stub())[1])
    monkeypatch.setattr(nse_fetch, "fetch_participant_oi", lambda *a, **kw: (called.append("part"), stub())[1])
    monkeypatch.setattr(nse_fetch, "fetch_fo_ban", lambda *a, **kw: (called.append("ban"), stub())[1])
    monkeypatch.setattr(nse_fetch, "fetch_mto_delivery", lambda *a, **kw: (called.append("mto"), stub())[1])

    # Default: no extras downloaded
    assert main(["fetch-nse", "--start", "2024-07-01", "--end", "2024-07-10", "--dir", str(tmp_path),
                 "--sectors", "", "--no-import"]) == 0
    assert called == []

    # With --extras delivery,fo,participants,ban: all four called
    assert main(["fetch-nse", "--start", "2024-07-01", "--end", "2024-07-10", "--dir", str(tmp_path),
                 "--sectors", "", "--extras", "delivery,fo,participants,ban", "--no-import"]) == 0
    assert set(called) == {"mto", "fo", "part", "ban"}


def test_historical_era_headers_ban_participants_and_american_fo_options(tmp_path):
    """Real NSE file headers from 2010-2017 parse and validate across all historical format eras."""
    import datetime as dt

    from alphaswarm.data import nse_fetch

    # 1. F&O Ban list: 2010 full-month populated, 2011 full-month NIL, 2008 spaced ' : Nil', 2017 3-letter NIL
    ban_2010 = (
        "Securities in Ban For Trade Date 07-December-2010,\n"
        "1,COREPROTEC\n"
        "2,KFA\n"
        "3,SCI\n"
    )
    ban_2011_nil = "Securities in Ban For Trade Date 04-January-2011: NIL\n"
    ban_2008_nil = "Securities in Ban For Trade Date 04-July-2008 : Nil\n"
    ban_2017_nil = "Securities in Ban For Trade Date 02-JAN-2017: NIL\n"

    for fname, content, exp_date, exp_syms in (
        ("fo_secban_07122010.csv", ban_2010, dt.date(2010, 12, 7), {"COREPROTEC", "KFA", "SCI"}),
        ("fo_secban_04012011.csv", ban_2011_nil, dt.date(2011, 1, 4), set()),
        ("fo_secban_04072008.csv", ban_2008_nil, dt.date(2008, 7, 4), set()),
        ("fo_secban_02012017.csv", ban_2017_nil, dt.date(2017, 1, 2), set()),
    ):
        raw = content.encode()
        assert nse_fetch._ban_looks_right(fname, raw)
        assert nse_fetch._ban_is_for(exp_date, fname, raw)
        assert not nse_fetch._ban_is_for(exp_date + dt.timedelta(days=1), fname, raw)
        fp = tmp_path / fname
        fp.write_bytes(raw)
        day, syms = read_fo_ban(fp)
        assert day == pd.Timestamp(exp_date) and syms == exp_syms

    # 2. Participant OI: early-2012 (CLIENT_TYPE + full month), 2014 (Client Type + full month), 2017 (3-letter)
    p_rows = (
        "Client,241026,245456,581860,225699,456570,432298,460340,543266,61055,43328,43622,26264,1816137,1544647\n"
        "DII,61383,712,47009,29263,76795,52136,0,0,6020,0,0,0,243343,29975\n"
        "FII,300,100,330011,651220,230136,454975,220349,174832,9498,7028,10687,8310,1263726,1281591\n"
        "Pro,63884,136010,105074,157772,226950,194744,309762,416055,18405,12196,40669,27978,621253,1088246\n"
        "TOTAL,366593,382278,1063954,1063954,990451,1134153,990451,1134153,94978,62552,94978,62552,3944459,3944459\n"
    )
    cols_tail = (
        ",Future Index Long,Future Index Short,Future Stock Long,Future Stock Short,"
        "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,"
        "Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Put Short,"
        "Total Long Contracts,Total Short Contracts\n"
    )
    part_2012 = (
        '"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on January 04, 2012",,,,,,,,,,,,,,\n'
        "CLIENT_TYPE" + cols_tail + p_rows
    )
    part_2014 = (
        '"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on January 02, 2014",,,,,,,,,,,,,,\n'
        "Client Type" + cols_tail + p_rows
    )
    part_2017 = (
        '"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Jan 02, 2017",,,,,,,,,,,,,,\n'
        "Client Type" + cols_tail + p_rows
    )
    part_2019 = (
        "Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Oct 15 2019,,,,,,,,,,,,,,\n"
        "Client Type" + cols_tail + p_rows
    )
    part_2024 = (
        'Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Mar 21,"2024""""",,,,,,,,,,,,,\n'
        "Client Type" + cols_tail + p_rows
    )
    for fname, content, exp_date in (
        ("fao_participant_oi_04012012.csv", part_2012, dt.date(2012, 1, 4)),
        ("fao_participant_oi_02012014.csv", part_2014, dt.date(2014, 1, 2)),
        ("fao_participant_oi_02012017.csv", part_2017, dt.date(2017, 1, 2)),
        ("fao_participant_oi_15102019.csv", part_2019, dt.date(2019, 10, 15)),
        ("fao_participant_oi_21032024.csv", part_2024, dt.date(2024, 3, 21)),
    ):
        raw = content.encode()
        assert nse_fetch._part_looks_right(fname, raw), fname
        assert nse_fetch._part_is_for(exp_date, fname, raw), fname
        assert not nse_fetch._part_is_for(exp_date + dt.timedelta(days=1), fname, raw), fname
        fp = tmp_path / fname
        fp.write_bytes(raw)
        dfp = read_participant_oi(fp)
        assert dfp["date"].iloc[0] == pd.Timestamp(exp_date)
        assert dfp["mkt_fii_idx_fut_net"].iloc[0] == pytest.approx(0.5)

    # 3. F&O Dec 2010 classic bhavcopy with American (CA/PA) and mixed (CA/CE/PA/PE) stock options
    d_dec10 = pd.Timestamp("2010-12-07")
    fo_dec10 = _fo_classic(
        d_dec10,
        fut_rows=[("AMONLY", "30-Dec-2010", 5000, 100), ("MIXED", "30-Dec-2010", 8000, 200)],
        opt_rows=[
            ("AMONLY", "30-Dec-2010", "CA", 400),
            ("AMONLY", "30-Dec-2010", "PA", 600),
            ("MIXED", "30-Dec-2010", "CA", 300),
            ("MIXED", "27-Jan-2011", "CE", 200),
            ("MIXED", "30-Dec-2010", "PA", 250),
            ("MIXED", "27-Jan-2011", "PE", 500),
        ],
    )
    fo_zip = tmp_path / "fo07DEC2010bhav.csv.zip"
    with zipfile.ZipFile(fo_zip, "w") as z:
        z.writestr("fo07DEC2010bhav.csv", fo_dec10)
    raw_fo = fo_zip.read_bytes()
    assert nse_fetch._fo_looks_right(fo_zip.name, raw_fo)
    assert nse_fetch._is_for(dt.date(2010, 12, 7), fo_zip.name, raw_fo)
    df_fo = read_fo_bhavcopy(fo_zip).set_index("ticker")
    assert df_fo.loc["AMONLY", "fo_pcr"] == pytest.approx(600 / 400)
    assert df_fo.loc["MIXED", "fo_pcr"] == pytest.approx((250 + 500) / (300 + 200))

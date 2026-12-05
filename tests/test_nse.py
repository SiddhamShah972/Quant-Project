"""NSE bhavcopy import: three file layouts, ZIPs, series filter, split/bonus adjustment."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from alphaswarm.data.loaders import load_table
from alphaswarm.data.nse import BhavcopyError, import_nse, read_bhavcopy

DAYS = pd.bdate_range("2024-01-01", periods=80)


def _prices(seed=0, n=12, days=DAYS):
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(days), n)), axis=0))
    return {f"STK{j}" if j else "M&M": px[:, j] for j in range(n)}


def _classic(day, rows):
    lines = ["SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,"]
    for t, s, o, c, p, v in rows:
        lines.append(f"{t},{s},{o},{max(o, c)},{min(o, c)},{c},{c},{p},{v},{v * c},{day:%d-%b-%Y},10,INE000,")
    return "\n".join(lines) + "\n"


def _udiff(day, rows):
    lines = ["TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,"
             "LastPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal"]
    for t, s, o, c, p, v in rows:
        lines.append(f"{day:%Y-%m-%d},{day:%Y-%m-%d},CM,NSE,STK,1,INE000,{t},{s},{o},{max(o, c)},{min(o, c)},{c},{c},"
                     f"{p},{v},{v * c}")
    return "\n".join(lines) + "\n"


def _full(day, rows):  # NSE pads headers and values with spaces
    lines = ["SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, "
             "AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER"]
    for t, s, o, c, p, v in rows:
        lines.append(f"{t}, {s}, {day:%d-%b-%Y}, {p}, {o}, {max(o, c)}, {min(o, c)}, {c}, {c}, {c}, {v}, "
                     f"{v * c / 1e5:.2f}, 10, {v // 2}, 50.00")
    return "\n".join(lines) + "\n"


def _write_days(folder, prices, bonus_day=40, days=DAYS, writers=None):
    """One file per day, cycling through the three layouts; STK1 has a 1:1 bonus on ``bonus_day``."""
    folder.mkdir(parents=True, exist_ok=True)
    raw = {t: p.copy() for t, p in prices.items()}
    raw["STK1"][bonus_day:] /= 2  # unadjusted prices halve on the ex-date
    writers = writers or [_classic, _udiff, _full]
    for i, day in enumerate(days):
        rows = []
        for t, p in raw.items():
            c = round(float(p[i]), 2)
            prev = round(float(p[i - 1]), 2) if i else c  # NSE's previous close is NOT adjusted on an ex-date
            rows.append((t, "EQ", c, c, prev, 1000 + 10 * len(t)))
        rows.append(("JUNKBOND", "N1", 100, 100, 100, 5))  # other series are dropped
        text = writers[i % len(writers)](day, rows)
        if i % 10 == 0:
            with zipfile.ZipFile(folder / f"day{i:03d}.zip", "w") as z:
                z.writestr(f"day{i:03d}.csv", text)
        else:
            (folder / f"day{i:03d}.csv").write_text(text)
    ex = days[bonus_day]
    ca = folder.parent / "ca"
    ca.mkdir(exist_ok=True)
    (ca / f"Bc{days[bonus_day - 2]:%d%m%y}.csv").write_text(  # NSE's corporate-action file, listed in advance
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
        f"EQ,STK1,Stock One,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,BONUS 1:1   \n"
        f"BE,STK1,Stock One,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,BONUS 1:1   \n"  # same action, other series
        f"EQ,STK2,Stock Two,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,DIV - RS 4 PER SH\n"  # not a share-count change
        f"EQ,STK3,Stock Three,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,FV SPLT FRM RS 10 TO RE 1\n")  # prices disagree


def test_import_all_layouts_and_adjust_a_bonus(tmp_path):
    prices = _prices()
    _write_days(tmp_path / "bhav", prices)
    (tmp_path / "bhav" / "notes.csv").write_text("hello,world\n1,2\n")  # an unrelated file: skipped, not fatal
    r = import_nse([tmp_path / "bhav"], tmp_path / "nse.csv", actions=tmp_path / "ca")
    assert r["days"] == len(DAYS) and r["stocks"] == len(prices)
    assert r["adjustments"] == 1, "the bonus once (two series), not the dividend, not the split the prices contradict"
    assert len(r["skipped"]) == 1 and "notes.csv" in r["skipped"][0]
    panel = load_table(tmp_path / "nse.csv")
    j = list(panel.assets).index("STK1")
    ret = panel.fields["returns"][:, j]
    true = np.diff(prices["STK1"]) / prices["STK1"][:-1]
    assert np.nanmax(np.abs(ret[1:] - true)) < 2e-3, "no fake -50% on the bonus day: returns follow the real stock"
    assert "M&M" in panel.assets and "JUNKBOND" not in panel.assets


def test_full_bhavcopy_keeps_delivery_and_average_price(tmp_path):
    _write_days(tmp_path / "bhav", _prices(n=5), writers=[_full])
    import_nse([tmp_path / "bhav"], tmp_path / "nse.csv")
    panel = load_table(tmp_path / "nse.csv")
    assert "delivery_pct" in panel.fields and "vwap" in panel.fields, "become fields the agents can use"


def test_top_and_min_days_and_errors(tmp_path):
    _write_days(tmp_path / "bhav", _prices(n=6))
    r = import_nse([tmp_path / "bhav"], tmp_path / "o.csv", top=3)
    assert r["stocks"] == 3
    with pytest.raises(BhavcopyError):
        import_nse([tmp_path / "bhav"], tmp_path / "o.csv", min_days=500)
    (tmp_path / "x.csv").write_text("a,b\n1,2\n")
    with pytest.raises(BhavcopyError):
        read_bhavcopy(tmp_path / "x.csv")
    with pytest.raises(FileNotFoundError):
        import_nse([tmp_path / "nope"], tmp_path / "o.csv")


def test_cli_import_then_research(tmp_path, capsys):
    from alphaswarm.cli import main

    days = pd.bdate_range("2022-01-03", periods=500)
    _write_days(tmp_path / "bhav", _prices(n=30, days=days), days=days)
    assert main(["import-nse", str(tmp_path / "bhav"), "--out", str(tmp_path / "nse.csv"),
                 "--actions", str(tmp_path / "ca")]) == 0
    assert "split/bonus adjustments applied: 1" in capsys.readouterr().out
    assert main(["run", "--data", str(tmp_path / "nse.csv"), "--config", "configs/nse.toml", "--state",
                 str(tmp_path / "st"), "--rounds", "1", "--quiet"]) == 0


def test_sector_list_is_attached_without_dropping_stocks(tmp_path):
    _write_days(tmp_path / "bhav", _prices(n=6))
    (tmp_path / "ind_nifty500list.csv").write_text(  # NSE's own index-list layout
        "Company Name,Industry,Symbol,Series,ISIN Code\nMahindra,Automobile,M&M,EQ,INE1\n"
        "Stock One,Financial Services,STK1,EQ,INE2\nStock Two,Financial Services,STK2,EQ,INE3\n")
    r = import_nse([tmp_path / "bhav"], tmp_path / "nse.csv", sectors=tmp_path / "ind_nifty500list.csv")
    assert r["stocks"] == 6 and r["with_sector"] == 3, "stocks off today's list are kept (no survivorship bias)"
    panel = load_table(tmp_path / "nse.csv")
    assert set(panel.group_names) == {"Automobile", "Financial Services", "Other"}
    g = dict(zip(panel.assets, panel.groups))
    assert g["STK1"] == g["STK2"] != g["M&M"]
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(BhavcopyError):
        import_nse([tmp_path / "bhav"], tmp_path / "nse.csv", sectors=tmp_path / "bad.csv")


def test_action_factors_from_nse_descriptions():
    from alphaswarm.data.nse import action_factor

    assert action_factor("BONUS 4:1") == pytest.approx(0.2)
    assert action_factor("FV SPLT FRM RS 2 TO RE 1") == pytest.approx(0.5)
    assert action_factor("FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- PER SHARE TO RS 2/- PER SHARE") == 0.2
    assert action_factor("CONSOLIDATION FROM RS 1 TO RS 10") == pytest.approx(10.0)
    assert action_factor("BONUS 3:2") == pytest.approx(0.4)
    for p in ("DIV - RS 4 PER SH", "INTEREST PAYMENT", "RIGHTS 1:5 @ PREMIUM RS 100", "AGM"):
        assert action_factor(p) is None


def test_unadjusted_without_action_files_is_reported(tmp_path, caplog):
    _write_days(tmp_path / "bhav", _prices(n=4))
    r = import_nse([tmp_path / "bhav"], tmp_path / "nse.csv")
    assert "NOT adjusted" in caplog.text
    assert r["adjustments"] == 1 and "no corporate action in NSE's files" in caplog.text, "the 50% gap is caught"


def _frame(closes, opens=None, ticker="X"):
    d = pd.bdate_range("2025-01-01", periods=len(closes))
    return pd.DataFrame({"ticker": ticker, "date": d, "close": closes, "open": opens or closes})


def test_demerger_iso_dates_and_unrecorded_splits():
    from alphaswarm.data.nse import adjust_for_corporate_actions

    # demerger on day 2, listed with NSE's newer ISO ex-date: the opening gap is the value spun off
    df = _frame([100.0, 101.0, 62.0, 63.0], [100.0, 101.0, 60.6, 62.0])
    acts = pd.DataFrame({"ticker": ["X"], "ex_date": [pd.Timestamp("2025-01-03")], "factor": [np.nan],
                         "purpose": ["DEMERGER"]})
    out, n = adjust_for_corporate_actions(df, acts)
    r = out["adj_close"].pct_change().to_numpy()
    assert n == 1 and abs(r[2] - (62 / 60.6 - 1)) < 1e-9, "the ex-day return is the move after the open"

    # a 1:5 split missing from NSE's files (as Shriram Finance's was): an 80% gap is not a crash
    df = _frame([2830.0, 2810.0, 532.0, 540.0], [2830.0, 2810.0, 566.0, 532.0])
    out, n = adjust_for_corporate_actions(df, None)
    r = out["adj_close"].pct_change().to_numpy()
    assert n == 1 and abs(r[2] - (532 / (2810 * 0.2) - 1)) < 1e-9, "inferred at the standard 1/5 ratio"

    # a real 25% fall (possible for stocks without a price band) is left alone
    df = _frame([100.0, 100.0, 75.0], [100.0, 100.0, 76.0])
    out, n = adjust_for_corporate_actions(df, None)
    assert n == 0 and out["adj_close"].iloc[2] == 75.0


def test_corporate_action_files_with_either_date_format_and_broken_lines(tmp_path):
    from alphaswarm.data.nse import read_corporate_actions

    head = "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
    (tmp_path / "Bc310124.csv").write_text(head + "EQ,AAA,A Ltd,01/02/2024, , ,01/02/2024, , ,BONUS 1:1\n"
                                           "EQ,BAD,Broken, \n, , ,x,y,z,1,2,3,4,5\n")
    (tmp_path / "Bc031125.csv").write_text(head + "EQ,BEML,BEML Ltd,2025-11-03, , ,2025-11-03, , ,"
                                                  "FVSPLT FRM RS 10 TO RS 5\n")
    (tmp_path / "Bc100122.csv").write_bytes(b"")  # NSE serves an empty file on some days
    a = read_corporate_actions(tmp_path).set_index("ticker")
    assert a.loc["AAA", "ex_date"] == pd.Timestamp("2024-02-01") and a.loc["AAA", "factor"] == 0.5
    assert a.loc["BEML", "ex_date"] == pd.Timestamp("2025-11-03") and a.loc["BEML", "factor"] == 0.5


def test_unrecorded_action_ratio_survives_a_distorted_opening():
    from alphaswarm.data.nse import _clean_ratio

    # real ex-dates missing from NSE's files; the ex-date opening comes from a special price-discovery session
    assert _clean_ratio(489.95 / 1773.30, 441.05 / 1773.30) == 0.25, "360 ONE, 2 Mar 2023: opened 10% high"
    assert _clean_ratio(566 / 2809.85, 532 / 2809.85) == 0.2, "Shriram Finance 1:5 split, not a bonus combination"
    assert _clean_ratio(1934.8 / 3837.7, 1889.15 / 3837.7) == 0.5, "HAL 1:2 split"

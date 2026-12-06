"""NSE bhavcopy import: three file layouts, ZIPs, series filter, split/bonus adjustment."""

import zipfile
from pathlib import Path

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
    for row in rows:
        t, s, o, c, p, v = row[:6]
        isin = row[6] if len(row) > 6 else "INE000"
        lines.append(f"{t},{s},{o},{max(o, c)},{min(o, c)},{c},{c},{p},{v},{v * c},{day:%d-%b-%Y},10,{isin},")
    return "\n".join(lines) + "\n"


def _udiff(day, rows):
    lines = ["TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,"
             "LastPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal"]
    for row in rows:
        t, s, o, c, p, v = row[:6]
        isin = row[6] if len(row) > 6 else "INE000"
        lines.append(f"{day:%Y-%m-%d},{day:%Y-%m-%d},CM,NSE,STK,1,{isin},{t},{s},{o},{max(o, c)},{min(o, c)},{c},{c},"
                     f"{p},{v},{v * c}")
    return "\n".join(lines) + "\n"


def _full(day, rows):  # NSE pads headers and values with spaces
    lines = ["SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, "
             "AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER"]
    for row in rows:
        t, s, o, c, p, v = row[:6]
        lines.append(f"{t}, {s}, {day:%d-%b-%Y}, {p}, {o}, {max(o, c)}, {min(o, c)}, {c}, {c}, {c}, {v}, "
                     f"{v * c / 1e5:.2f}, 10, {v // 2}, 50.00")
    return "\n".join(lines) + "\n"


def _write_days(folder, prices, bonus_day=40, days=DAYS, writers=None, volumes=None):
    """One file per day, cycling through the three layouts; STK1 has a 1:1 bonus on ``bonus_day``."""
    folder.mkdir(parents=True, exist_ok=True)
    raw = {t: p.copy() for t, p in prices.items()}
    if "STK1" in raw and bonus_day is not None:
        raw["STK1"][bonus_day:] /= 2  # unadjusted prices halve on the ex-date
    writers = writers or [_classic, _udiff, _full]
    for i, day in enumerate(days):
        rows = []
        for t, p in raw.items():
            if np.isnan(p[i]):
                continue
            c = round(float(p[i]), 2)
            prev = round(float(p[i - 1]), 2) if i and np.isfinite(p[i - 1]) else c  # NSE prev close is unadjusted
            if isinstance(volumes, dict):
                v_spec = volumes[t]
                v = int(v_spec[i]) if np.ndim(v_spec) else int(v_spec)
            elif volumes is not None:
                v = int(volumes)
            else:
                v = 1000 + 10 * len(t)
            rows.append((t, "EQ", c, c, prev, v))
        rows.append(("JUNKBOND", "N1", 100, 100, 100, 5))  # other series are dropped
        text = writers[i % len(writers)](day, rows)
        if i % 10 == 0:
            with zipfile.ZipFile(folder / f"day{i:03d}.zip", "w") as z:
                z.writestr(f"day{i:03d}.csv", text)
        else:
            (folder / f"day{i:03d}.csv").write_text(text)
    if bonus_day is not None and "STK1" in raw:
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
    prices = _prices(n=6)
    # Distinct volumes by orders of magnitude so the daily top-3 ranking is unambiguous on every session.
    vols = {t: 10 ** (j + 2) for j, t in enumerate(prices)}
    _write_days(tmp_path / "bhav", prices, volumes=vols)
    r = import_nse([tmp_path / "bhav"], tmp_path / "o.csv", top=3)
    assert r["stocks"] == 3
    assert set(load_table(tmp_path / "o.csv").assets) == {"STK3", "STK4", "STK5"}
    with pytest.raises(BhavcopyError):
        import_nse([tmp_path / "bhav"], tmp_path / "o.csv", min_days=500)
    (tmp_path / "x.csv").write_text("a,b\n1,2\n")
    with pytest.raises(BhavcopyError):
        read_bhavcopy(tmp_path / "x.csv")
    with pytest.raises(FileNotFoundError):
        import_nse([tmp_path / "nope"], tmp_path / "o.csv")


def test_cli_import_then_research(tmp_path, capsys):
    from alphaswarm.cli import main

    # Realistic NSE history/liquidity so configs/nse.toml's [universe] (min_history=120, min_dollar_volume=5e7)
    # leaves enough tradable names during the training split.
    days = pd.bdate_range("2022-01-03", periods=700)
    _write_days(tmp_path / "bhav", _prices(n=80, days=days), days=days, volumes=1_500_000)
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
    # Combined actions separated by / or & (real example: TIDEWATER, ex-date 26-Jul-2021)
    assert action_factor("BON1:1/FVSPLTFRMRS5TORS2") == pytest.approx(0.2)
    assert action_factor("BONUS 1:1 & FV SPLT FRM RS 5 TO RE 2") == pytest.approx(0.2)
    assert action_factor("BONUS 3:1/DIV-RS30 PERSH") == pytest.approx(0.25)
    assert action_factor("BONUS2:1/FVSPLIT10TO2") == pytest.approx(1 / 15)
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
    # Earlier Bc file has combined wording; later Bc file splits into separate rows for the same ex-date (TIDEWATER)
    (tmp_path / "Bc010721.csv").write_text(head + "EQ,TIDEWATER,Tide Water,26/07/2021, , ,26/07/2021, , ,"
                                                  "BON1:1/FVSPLTFRMRS5TORS2\n")
    (tmp_path / "Bc260721.csv").write_text(head + "EQ,TIDEWATER,Tide Water,26/07/2021, , ,26/07/2021, , ,BONUS 1:1\n"
                                                  "EQ,TIDEWATER,Tide Water,26/07/2021, , ,26/07/2021, , ,"
                                                  "FVSPLT FRM RS 5 TO RE 2\n")
    # Earlier Bc file lists BONUS 1:1; latest Bc file for the same ex-date lists only a dividend -> bonus must stay
    (tmp_path / "Bc010524.csv").write_text(head + "EQ,DIVBONUS,DivBonus Ltd,15/05/2024, , ,15/05/2024, , ,BONUS 1:1\n")
    (tmp_path / "Bc140524.csv").write_text(head + "EQ,DIVBONUS,DivBonus Ltd,15/05/2024, , ,15/05/2024, , ,"
                                                  "DIV - RS 5 PER SH\n")
    acts = read_corporate_actions(tmp_path)
    a = acts[~acts["ticker"].isin(["TIDEWATER", "DIVBONUS"])].set_index("ticker")
    assert a.loc["AAA", "ex_date"] == pd.Timestamp("2024-02-01") and a.loc["AAA", "factor"] == 0.5
    assert a.loc["BEML", "ex_date"] == pd.Timestamp("2025-11-03") and a.loc["BEML", "factor"] == 0.5
    tw = acts[acts["ticker"] == "TIDEWATER"]
    assert len(tw) == 2 and tw["factor"].prod() == pytest.approx(0.2), "all rows of latest share-count Bc file kept"
    db = acts[acts["ticker"] == "DIVBONUS"]
    assert len(db) == 1 and db["factor"].iloc[0] == pytest.approx(0.5), "later dividend-only Bc file keeps earlier bonus"


def test_unrecorded_action_ratio_survives_a_distorted_opening():
    from alphaswarm.data.nse import _clean_ratio

    # real ex-dates missing from NSE's files; the ex-date opening comes from a special price-discovery session
    assert _clean_ratio(489.95 / 1773.30, 441.05 / 1773.30) == 0.25, "360 ONE, 2 Mar 2023: opened 10% high"
    assert _clean_ratio(566 / 2809.85, 532 / 2809.85) == 0.2, "Shriram Finance 1:5 split, not a bonus combination"
    assert _clean_ratio(1934.8 / 3837.7, 1889.15 / 3837.7) == 0.5, "HAL 1:2 split"


def test_rising_stock_kept_in_file_but_not_tradable_in_first_half(tmp_path):
    from alphaswarm.data.panel import UniverseConfig, build_universe

    days = pd.bdate_range("2023-01-02", periods=160)
    half = len(days) // 2
    rng = np.random.default_rng(11)
    prices = {f"BIG{j}": 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days)))) for j in range(7)}
    prices["RISER"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
    vols = {f"BIG{j}": 1_000_000 + j * 50_000 for j in range(7)}
    riser_v = np.empty(len(days), dtype=int)
    riser_v[:half] = 1_000        # tiny in the first half (~Rs 1 lakh/day)
    riser_v[half:] = 5_000_000    # huge in the second half (~Rs 50 crore/day)
    vols["RISER"] = riser_v

    _write_days(tmp_path / "bhav", prices, bonus_day=None, days=days, volumes=vols)
    import_nse([tmp_path / "bhav"], tmp_path / "nse.csv", top=5, min_days=20, adv_window=20)

    panel = load_table(tmp_path / "nse.csv")
    assert "RISER" in panel.assets, "rising stock must be present in the imported file"
    ucfg = UniverseConfig(top_n=5, adv_window=20, min_history=20, min_price=0.0, min_dollar_volume=5e7)
    uni = build_universe(panel, ucfg)
    j = list(panel.assets).index("RISER")
    assert not uni[:half, j].any(), "rising stock must not be tradable in the first half"
    assert uni[half + 20 :, j].all(), "rising stock becomes tradable once trailing liquidity catches up"


def test_truncation_universe_mask_identical_with_future_split(tmp_path):
    from alphaswarm.config import RunConfig
    from alphaswarm.data.panel import UniverseConfig, build_universe

    # Verify configs/nse.toml carries the expected point-in-time universe settings (min_price = 0.0).
    nse_cfg = RunConfig.load("configs/nse.toml")
    assert nse_cfg.universe.top_n == 300
    assert nse_cfg.universe.adv_window == 63
    assert nse_cfg.universe.min_history == 120
    assert nse_cfg.universe.min_price == 0.0
    assert nse_cfg.universe.min_dollar_volume == 5e7

    days = pd.bdate_range("2023-01-02", periods=260)
    cut = len(days) - 100  # 160 sessions before the cut; last 100 sessions removed in truncated run
    split_day = cut + 50   # 1:5 split inside the last 100 days
    rng = np.random.default_rng(23)

    prices: dict[str, np.ndarray] = {}
    vols: dict[str, np.ndarray | int] = {}
    for j in range(7):
        prices[f"BIG{j}"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
        vols[f"BIG{j}"] = 1_000_000 + j * 100_000
    # Two stocks tiny before the cut, huge in the last 100 days
    for j in range(2):
        prices[f"LATE{j}"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
        v = np.full(len(days), 500, dtype=int)
        v[cut:] = 5_000_000 + j * 100_000
        vols[f"LATE{j}"] = v
    # One stock large before the cut, tiny after
    prices["FADE"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
    v_fade = np.full(len(days), 2_000_000, dtype=int)
    v_fade[cut:] = 500
    vols["FADE"] = v_fade
    # One stock delisted before the cut
    p_gone = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
    p_gone[100:] = np.nan
    prices["GONE"] = p_gone
    vols["GONE"] = 2_000_000
    # One IPO starting 10 days before the cut (dropped by min_days=20 in cut, kept in full)
    p_ipo = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
    p_ipo[: cut - 10] = np.nan
    prices["IPO"] = p_ipo
    vols["IPO"] = 3_000_000
    # One stock trading around Rs 40 with a 1:5 split inside the last 100 days (back-adjusted to ~Rs 8)
    p_splt = 40 * np.exp(np.cumsum(rng.normal(0, 0.004, len(days))))
    p_splt[split_day:] /= 5.0
    v_splt = np.full(len(days), 6_000_000, dtype=int)  # ~Rs 24 crore/day, comfortably inside top_n=5
    v_splt[split_day:] *= 5
    prices["SPLT"] = p_splt
    vols["SPLT"] = v_splt

    full_dir, cut_dir = tmp_path / "full", tmp_path / "cut"
    _write_days(full_dir / "bhav", prices, bonus_day=None, days=days, volumes=vols)
    ca_full = full_dir / "ca"
    ca_full.mkdir(exist_ok=True)
    ex = days[split_day]
    (ca_full / f"Bc{days[split_day - 2]:%d%m%y}.csv").write_text(
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
        f"EQ,SPLT,Split Co,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,FV SPLT FRM RS 10 TO RS 2\n"
    )

    cut_prices = {t: p[:cut] for t, p in prices.items()}
    cut_vols = {t: (v[:cut] if np.ndim(v) else v) for t, v in vols.items()}
    _write_days(cut_dir / "bhav", cut_prices, bonus_day=None, days=days[:cut], volumes=cut_vols)
    ca_cut = cut_dir / "ca"
    ca_cut.mkdir(exist_ok=True)

    r_full = import_nse([full_dir / "bhav"], tmp_path / "full.csv", top=8, min_days=20, adv_window=63, actions=ca_full)
    r_cut = import_nse([cut_dir / "bhav"], tmp_path / "cut.csv", top=8, min_days=20, adv_window=63, actions=ca_cut)
    assert r_full["adjustments"] == 1 and r_cut["adjustments"] == 0

    panel_full = load_table(tmp_path / "full.csv")
    panel_cut = load_table(tmp_path / "cut.csv")
    assert {"LATE0", "LATE1", "IPO"} <= set(panel_full.assets)
    assert not ({"LATE0", "LATE1", "IPO"} & set(panel_cut.assets))

    # Confirm SPLT was actually back-adjusted below Rs 10 in the full panel (where min_price=10 would have failed).
    j_splt_full = list(panel_full.assets).index("SPLT")
    j_splt_cut = list(panel_cut.assets).index("SPLT")
    assert np.nanmax(panel_full.close[:cut, j_splt_full]) < 10.0
    assert np.nanmin(panel_cut.close[:cut, j_splt_cut]) > 30.0

    ucfg = UniverseConfig(top_n=5, adv_window=63, min_history=40, min_price=0.0, min_dollar_volume=5e7)
    uni_full = build_universe(panel_full, ucfg)
    uni_cut = build_universe(panel_cut, ucfg)
    assert uni_full[:cut, j_splt_full].any(), "SPLT must be tradable before the cut"

    # For every single day before the cut, the tradable stock set must be identical.
    for t in range(cut):
        tradable_full = set(panel_full.assets[uni_full[t]])
        tradable_cut = set(panel_cut.assets[uni_cut[t]])
        assert tradable_full == tradable_cut, f"universe differed on day {t}: {tradable_full ^ tradable_cut}"


def test_delisted_stock_keeps_history_and_nan_forward_returns(tmp_path):
    from alphaswarm.data.panel import UniverseConfig, build_universe

    days = pd.bdate_range("2023-01-02", periods=100)
    stop = 50
    rng = np.random.default_rng(31)
    prices = {f"ALIVE{j}": 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days)))) for j in range(4)}
    p_del = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
    p_del[stop:] = np.nan
    prices["DELIST"] = p_del
    vols = {t: 1_000_000 for t in prices}
    vols["DELIST"] = 2_000_000

    _write_days(tmp_path / "bhav", prices, bonus_day=None, days=days, volumes=vols)
    import_nse([tmp_path / "bhav"], tmp_path / "nse.csv", top=3, min_days=20, adv_window=20)

    out_df = pd.read_csv(tmp_path / "nse.csv")
    del_rows = out_df[out_df["ticker"] == "DELIST"]
    assert len(del_rows) == stop, "delisted stock keeps all sessions up to its last trading day"
    assert del_rows["date"].max() == str(days[stop - 1].date())

    panel = load_table(tmp_path / "nse.csv")
    j = list(panel.assets).index("DELIST")
    assert np.isfinite(panel.close[:stop, j]).all()
    assert np.isnan(panel.close[stop:, j]).all()
    fwd = panel.forward_returns(delay=1)
    assert np.isfinite(fwd[stop - 3, j])          # last tradable close-to-close return is days[stop-2] -> days[stop-1]
    assert np.isnan(fwd[stop - 2 :, j]).all()     # after last price, forward_returns is NaN
    uni = build_universe(panel, UniverseConfig(top_n=3, adv_window=20, min_history=20, min_price=0.0))
    assert uni[20:stop, j].all()
    assert not uni[stop:, j].any()


def test_warns_when_top_smaller_than_universe_top_n(tmp_path, caplog):
    from alphaswarm.cli import main

    prices = _prices(n=6)
    vols = {t: 10 ** (j + 2) for j, t in enumerate(prices)}
    _write_days(tmp_path / "bhav", prices, volumes=vols)

    with caplog.at_level("WARNING"):
        import_nse([tmp_path / "bhav"], tmp_path / "o.csv", top=2, universe_top_n=5)
    assert "smaller than universe.top_n=5" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        import_nse([tmp_path / "bhav"], tmp_path / "o.csv", top=5, universe_top_n=5)
        import_nse([tmp_path / "bhav"], tmp_path / "o.csv", top=0, universe_top_n=5)
    assert "smaller than universe.top_n" not in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        assert main(["import-nse", str(tmp_path / "bhav"), "--out", str(tmp_path / "cli.csv"), "--top", "2"]) == 0
    assert "smaller than universe.top_n=300" in caplog.text


def test_stock_present_from_first_day_tradable_after_min_history(tmp_path):
    from alphaswarm.config import RunConfig
    from alphaswarm.data.panel import build_universe

    ucfg = RunConfig.load("configs/nse.toml").universe
    assert ucfg.min_history == 120
    days = pd.bdate_range("2023-01-02", periods=180)
    prices = _prices(n=5, days=days)
    _write_days(tmp_path / "bhav", prices, bonus_day=None, days=days, volumes=1_500_000)
    import_nse([tmp_path / "bhav"], tmp_path / "nse.csv", top=0, min_days=20)

    panel = load_table(tmp_path / "nse.csv")
    uni = build_universe(panel, ucfg)
    # Stock present from day 0 has hist = 1..119 on indices 0..118 (not tradable) and >= 120 from index 119 onward.
    assert not uni[: ucfg.min_history - 1].any(), "must not be tradable before min_history sessions"
    assert uni[ucfg.min_history - 1 :].all(), "stock present from the first day must be tradable after min_history days"


def test_fetch_nse_downloads_one_extra_warmup_year(tmp_path, monkeypatch):
    import datetime as dt

    from alphaswarm.cli import main
    from alphaswarm.data import nse_fetch

    seen: list[tuple[dt.date, dt.date]] = []

    def fake_fetch(start, end, folder, **kw):
        seen.append((start, end))
        return {
            "downloaded": 0, "already_had": 0, "holidays": [], "requests": 0, "wrong_date_files": 0,
            "corporate_action_files": 0, "unusable_files": 0, "days_without_a_usable_file": [], "folder": str(folder),
        }

    monkeypatch.setattr(nse_fetch, "fetch_bhavcopies", fake_fetch)
    monkeypatch.setattr(nse_fetch, "fetch_monthly_isins", lambda *a, **kw: {
        "downloaded": 0, "already_had": 0, "missing_months": [], "requests": 0, "folder": str(tmp_path / "isin"),
    })
    monkeypatch.setattr(nse_fetch, "fetch_etf_list", lambda folder, **kw: Path(folder) / "eq_etfseclist.csv")
    assert main(["fetch-nse", "--start", "2024-01-01", "--end", "2025-01-01", "--dir", str(tmp_path),
                 "--sectors", "", "--no-import"]) == 0
    assert seen[-1] == (dt.date(2023, 1, 1), dt.date(2025, 1, 1))

    assert main(["fetch-nse", "--years", "5", "--end", "2026-12-05", "--dir", str(tmp_path),
                 "--sectors", "", "--no-import"]) == 0
    expected_req = dt.date(2026, 12, 5) - dt.timedelta(days=round(365.25 * 5))
    assert seen[-1] == (expected_req - dt.timedelta(days=365), dt.date(2026, 12, 5))


def test_etf_list_and_inf_isin_dropped_without_touching_gold_companies(tmp_path):
    days = pd.bdate_range("2024-01-01", periods=30)
    bhav = tmp_path / "bhav"
    bhav.mkdir()
    writers = [_classic, _udiff, _full]
    equities = ("GOLDIAM", "SKYGOLD", "SHANTIGOLD", "DECNGOLD")
    listed_etfs = ("LIQUIDBEES", "GOLDBEES", "NIFTYBEES", "SILVERBEES")

    for i, day in enumerate(days):
        rows = []
        for t in equities:
            rows.append((t, "EQ", 200.0, 200.0 + i * 0.1, 200.0, 100_000, "INE001A01012"))
        # ETFs have 10x larger turnover so they would steal top=4 slots if not excluded before ranking.
        for t in listed_etfs:
            rows.append((t, "EQ", 100.0, 100.0, 100.0, 5_000_000, "INE999999999"))  # dropped via ETF list
        # A delisted/unlisted ETF not on today's ETF list, identified by INF* ISIN on classic/UDiFF days
        # and also present on full-bhavcopy days (which carry no ISIN column).
        rows.append(("OLDMFETF", "EQ", 50.0, 50.0, 50.0, 5_000_000, "INF204KB14I2"))
        (bhav / f"day{i:03d}.csv").write_text(writers[i % len(writers)](day, rows))

    # Direct read_bhavcopy drops INF* ISIN rows when an ISIN column is present.
    direct_classic = read_bhavcopy(bhav / "day000.csv")
    assert "OLDMFETF" not in set(direct_classic["ticker"])
    assert set(equities) <= set(direct_classic["ticker"])

    etf_csv = bhav / "eq_etfseclist.csv"  # also checks _NOT_BHAVCOPY ignores eq_etfseclist.csv inside folder
    etf_csv.write_text(
        "Symbol,Underlying Asset,SecurityName,DateofListing,MarketLot,ISINNumber,FaceValue\n"
        "LIQUIDBEES,Government Securities,NIPINDETFLIQUIDBEES,16-Jul-03,1,INF732E01037,1000\n"
        "GOLDBEES,Gold,NIPINDETFGOLDBEES,19-Mar-07,1,INF204KB17I5,1\n"
        "NIFTYBEES,Nifty 50,NIPINDETFNIFTYBEES,08-Jan-02,1,INF204KB14I2,1\n"
        "SILVERBEES,Silver,NIPINDETFSILVERBEES,24-Jan-22,1,INF204KC1402,1\n"
    )

    r = import_nse([bhav], tmp_path / "nse.csv", top=4, min_days=20, etfs=etf_csv)
    assert r["skipped"] == [], "eq_etfseclist.csv in folder must be ignored as non-bhavcopy"
    assert r["etfs_dropped"] == 5, "4 listed ETFs + 1 INF*-ISIN symbol dropped"
    panel = load_table(tmp_path / "nse.csv")
    assert set(panel.assets) == set(equities), "real gold/silver companies kept; all ETFs dropped across all layouts"

    bad = tmp_path / "bad_etfs.csv"
    bad.write_text("Name,Price\nX,10\n")
    with pytest.raises(BhavcopyError):
        import_nse([bhav], tmp_path / "nse.csv", etfs=bad)


def test_monthly_isin_file_drops_renamed_etf_from_full_bhavcopies(tmp_path):
    days = pd.bdate_range("2024-01-01", periods=30)
    bhav = tmp_path / "bhav"
    bhav.mkdir()
    equities = ("GOLDIAM", "SKYGOLD", "SHANTIGOLD", "DECNGOLD")

    # Price files are full-format ONLY (no ISIN column at all).
    for i, day in enumerate(days):
        rows = [(t, "EQ", 200.0, 200.0 + i * 0.1, 200.0, 100_000) for t in equities]
        rows.append(("GOLDBEES", "EQ", 60.0, 60.0, 60.0, 5_000_000))    # on official ETF list
        rows.append(("SETFNIF50", "EQ", 220.0, 220.0, 220.0, 5_000_000))  # renamed ETF, not on list
        rows.append(("AXISILVER", "EQ", 80.0, 80.0, 80.0, 5_000_000))     # renamed ETF, not on list
        (bhav / f"sec_bhavdata_full_{day:%d%m%Y}.csv").write_text(_full(day, rows))

    # Monthly classic bhavcopy under bhav/isin/ carrying ISINs (dated earlier so we also prove
    # bhav/isin/ is NOT read as a price file).
    isin_dir = bhav / "isin"
    isin_dir.mkdir()
    snap_day = pd.Timestamp("2023-12-29")
    snap_rows = [
        ("GOLDIAM", "EQ", 190.0, 190.0, 190.0, 100_000, "INE025B01025"),
        ("SKYGOLD", "EQ", 190.0, 190.0, 190.0, 100_000, "INE01IU01018"),
        ("SHANTIGOLD", "EQ", 190.0, 190.0, 190.0, 100_000, "INE000A01011"),
        ("DECNGOLD", "EQ", 190.0, 190.0, 190.0, 100_000, "INE945F01025"),
        ("SETFNIF50", "EQ", 215.0, 215.0, 215.0, 5_000_000, "INF200KA1FS1"),
        ("AXISILVER", "EQ", 78.0, 78.0, 78.0, 5_000_000, "INF846K017T5"),
    ]
    with zipfile.ZipFile(isin_dir / "cm29DEC2023bhav.csv.zip", "w") as z:
        z.writestr("cm29DEC2023bhav.csv", _classic(snap_day, snap_rows))

    etf_csv = tmp_path / "eq_etfseclist.csv"
    etf_csv.write_text("Symbol,Underlying Asset,SecurityName\nGOLDBEES,Gold,NIPINDETFGOLDBEES\n")

    r = import_nse([bhav], tmp_path / "nse.csv", top=4, min_days=20, etfs=etf_csv)
    assert r["files"] == len(days) and r["days"] == len(days), "bhav/isin/ must not be read as price files"
    assert r["etfs_dropped"] == 3
    assert r["etfs_dropped_by_list"] == ["GOLDBEES"]
    assert r["etfs_dropped_by_isin"] == ["AXISILVER", "SETFNIF50"]
    panel = load_table(tmp_path / "nse.csv")
    assert set(panel.assets) == set(equities), "real GOLD companies (INE ISIN) kept; renamed ETFs (INF ISIN) dropped"


def test_old_classic_bhavcopy_no_isin_missing_ca_year_warning_and_gap_safety_net(tmp_path, caplog):
    """Pre-2012 classic bhavcopies (no ISIN) + a year missing Bc files log warnings and still catch splits."""
    bhav = tmp_path / "bhav"
    bhav.mkdir()
    ca = tmp_path / "ca"
    ca.mkdir()

    # 2011 (25 sessions, no ISIN column, NO Bc files, unrecorded 1:2 split on day 12) + 2012 (5 sessions, Bc file)
    days_2011 = pd.bdate_range("2011-11-21", periods=25)
    days_2012 = pd.bdate_range("2012-01-02", periods=5)
    all_days = list(days_2011) + list(days_2012)
    split_day = days_2011[12]

    for d in all_days:
        px = 100.0 if d < split_day else 50.0  # unrecorded 1:2 split in 2011
        # 2010-2011 classic layout (11 cols, no TOTALTRADES / ISIN)
        text = (
            "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,\n"
            f"OLDCO,EQ,{px},{px},{px},{px},{px},{px},100000,{px * 100000},{d:%d-%b-%Y},\n".upper()
        )
        name = f"cm{d:%d}{d:%b}{d:%Y}bhav.csv.zip".upper().replace("CM", "cm").replace("BHAV.CSV.ZIP", "bhav.csv.zip")
        with zipfile.ZipFile(bhav / name, "w") as z:
            z.writestr(name[:-4], text)

    # Provide a Bc corporate-action file ONLY for 2012, leaving 2011 with 0 Bc files
    (ca / "Bc020112.csv").write_text(
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
    )

    with caplog.at_level("WARNING"):
        r = import_nse([bhav], tmp_path / "out.csv", min_days=10, actions=ca)

    assert "year 2011 has 0 corporate-action" in caplog.text
    assert r["years"][2011]["action_files"] == 0
    assert r["years"][2011]["gap_adjustments"] == 1
    assert r["years"][2012]["action_files"] == 1
    assert r["out_mb"] >= 0.0 and r["peak_mem_mb"] >= 0.0

    # Unrecorded split in 2011 was still adjusted smoothly by the gap safety net
    panel = load_table(tmp_path / "out.csv")
    rets = panel.returns()[:, 0]
    assert np.nanmax(np.abs(rets)) < 0.01, "gap safety net must remove the unrecorded -50% split jump"

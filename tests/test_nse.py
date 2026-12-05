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
            prev = round(float(p[i - 1]), 2) if i else c
            if t == "STK1" and i == bonus_day:
                prev = round(float(raw["STK1"][i - 1]) / 2, 2)  # the exchange quotes the adjusted previous close
            rows.append((t, "EQ", c, c, prev, 1000 + 10 * len(t)))
        rows.append(("JUNKBOND", "N1", 100, 100, 100, 5))  # other series are dropped
        text = writers[i % len(writers)](day, rows)
        if i % 10 == 0:
            with zipfile.ZipFile(folder / f"day{i:03d}.zip", "w") as z:
                z.writestr(f"day{i:03d}.csv", text)
        else:
            (folder / f"day{i:03d}.csv").write_text(text)


def test_import_all_layouts_and_adjust_a_bonus(tmp_path):
    prices = _prices()
    _write_days(tmp_path / "bhav", prices)
    (tmp_path / "bhav" / "notes.csv").write_text("hello,world\n1,2\n")  # an unrelated file: skipped, not fatal
    r = import_nse([tmp_path / "bhav"], tmp_path / "nse.csv")
    assert r["days"] == len(DAYS) and r["stocks"] == len(prices) and r["adjustments"] == 1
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
    assert main(["import-nse", str(tmp_path / "bhav"), "--out", str(tmp_path / "nse.csv")]) == 0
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

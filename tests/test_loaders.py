import numpy as np
import pandas as pd
import pytest

from alphaswarm.data.loaders import from_long_frame, load_table
from alphaswarm.data.panel import DataQualityError, MarketPanel


def _long(n_days=30, tickers=("AAA", "BBB", "CCC")):
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    rng = np.random.default_rng(0)
    for t in tickers:
        px = 50 * np.cumprod(1 + rng.normal(0, 0.01, n_days))
        for d, p in zip(dates, px):
            rows.append({"Date": d, "Symbol": t, "Open": p, "High": p * 1.01, "Low": p * 0.99, "Close": p,
                         "Volume": 1e6, "Sector": "Tech" if t != "CCC" else "Energy", "book_to_price": 0.5})
    return pd.DataFrame(rows)


def test_long_frame_to_panel_with_aliases_extra_fields_and_sectors():
    p = from_long_frame(_long())
    assert p.N == 3 and p.T == 30
    assert {"open", "high", "low", "close", "volume", "returns", "book_to_price"} <= set(p.fields)
    assert p.group_names == ["Energy", "Tech"]
    assert list(p.groups) == [1, 1, 0]
    assert p.field_units["book_to_price"] == "dimensionless"


def test_cleaning_duplicates_bad_prices_and_extreme_returns():
    df = _long()
    df = pd.concat([df, df.iloc[[0]]])  # duplicate row
    df.loc[df.index[5], "Close"] = -1.0  # bad price
    df.loc[df.index[10], "Close"] = df.loc[df.index[10], "Close"] * 10  # bad tick
    p = from_long_frame(df)
    q = p.quality
    assert q["duplicate_rows_dropped"] == 1
    assert q["non_positive_prices"] >= 1
    assert q["extreme_returns_removed"] >= 1
    assert np.nanmax(np.abs(p.fields["returns"])) <= 0.8


def test_adjusted_close_rescales_ohlc():
    df = _long(n_days=5, tickers=("AAA",))
    df["adj_close"] = df["Close"] * 0.5
    p = from_long_frame(df)
    np.testing.assert_allclose(p.fields["close"][:, 0], df["adj_close"].to_numpy())
    np.testing.assert_allclose(p.fields["open"][:, 0], df["Open"].to_numpy() * 0.5)


def test_csv_and_parquet_roundtrip(tmp_path):
    df = _long()
    df.to_csv(tmp_path / "px.csv", index=False)
    a = load_table(tmp_path / "px.csv")
    assert a.N == 3
    try:
        df.to_parquet(tmp_path / "px.parquet")
    except ImportError:
        pytest.skip("pyarrow not installed")
    b = load_table(tmp_path / "px.parquet")
    np.testing.assert_allclose(a.close, b.close)


def test_missing_columns_and_bad_shapes_raise():
    with pytest.raises(DataQualityError):
        from_long_frame(pd.DataFrame({"date": ["2024-01-01"], "close": [1.0]}))
    with pytest.raises(DataQualityError):
        MarketPanel(dates=np.array(["2024-01-02", "2024-01-01"], dtype="datetime64[D]"), assets=np.array(["A"]),
                    fields={"close": np.ones((2, 1))})
    with pytest.raises(FileNotFoundError):
        load_table("does/not/exist.csv")


def test_sparse_numeric_columns_load_while_text_and_empty_columns_are_ignored():
    df = _long(n_days=20, tickers=("AAA", "BBB", "CCC", "DDD", "EEE"))
    # Only 1 of 5 stocks (20% of rows) has F&O data; the rest are NaN (like NSE F&O stocks in a broad universe).
    df["fo_oi"] = np.where(df["Symbol"] == "AAA", 5e8, np.nan)
    df["delivery_value"] = 1e7
    df["notes"] = np.where(df["Symbol"] == "AAA", "liquid", "")
    df["all_empty"] = np.nan
    p = from_long_frame(df)
    assert "fo_oi" in p.fields and p.field_units["fo_oi"] == "value"
    assert "delivery_value" in p.fields and p.field_units["delivery_value"] == "value"
    assert "notes" not in p.fields and "all_empty" not in p.fields
    j_aaa = list(p.assets).index("AAA")
    j_bbb = list(p.assets).index("BBB")
    assert np.all(p.fields["fo_oi"][:, j_aaa] == 5e8)
    assert np.isnan(p.fields["fo_oi"][:, j_bbb]).all(), "missing F&O stays NaN, never 0"

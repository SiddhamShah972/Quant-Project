"""Market data container, cleaning, splitting and point-in-time universe."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

__all__ = ["MarketPanel", "UniverseConfig", "build_universe", "universe_mask", "normalise_timestamps",
           "DataQualityError", "PRICE_FIELDS"]

PRICE_FIELDS = ("open", "high", "low", "close", "vwap")
_DEFAULT_UNITS = {
    "open": "price",
    "high": "price",
    "low": "price",
    "close": "price",
    "vwap": "price",
    "volume": "volume",
    "delivery_value": "value",
    "fo_oi": "value",
    "fo_oi_chg": "value",
    "returns": "dimensionless",
}


class DataQualityError(ValueError):
    """Raised when data cannot be used safely."""


@dataclass
class MarketPanel:
    """Wide (dates x assets) market data.

    ``fields`` maps field name -> float64 array of shape (T, N). ``close`` is
    required and must be split/dividend adjusted. ``returns`` is derived from
    ``close`` during :meth:`clean`.
    """

    dates: np.ndarray
    assets: np.ndarray
    fields: dict[str, np.ndarray]
    groups: np.ndarray | None = None
    group_names: list[str] | None = None
    field_units: dict[str, str] = field(default_factory=dict)
    quality: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dates = normalise_timestamps(self.dates)
        self.assets = np.asarray(self.assets).astype(str)
        T, N = len(self.dates), len(self.assets)
        if "close" not in self.fields:
            raise DataQualityError("panel needs a 'close' field")
        for k, v in list(self.fields.items()):
            a = np.asarray(v, dtype=np.float64)
            if not a.flags.writeable or not a.flags.c_contiguous:
                a = np.ascontiguousarray(a).copy()  # e.g. pandas copy-on-write views are read-only
            if a.shape != (T, N):
                raise DataQualityError(f"field {k!r} has shape {a.shape}, expected {(T, N)}")
            self.fields[k] = a
        if T > 1 and not np.all(self.dates[1:] > self.dates[:-1]):
            raise DataQualityError("dates must be strictly increasing (sorted, no duplicates)")
        if len(set(self.assets.tolist())) != N:
            raise DataQualityError("asset identifiers must be unique")
        if self.groups is not None:
            self.groups = np.asarray(self.groups, dtype=int)
            if self.groups.shape != (N,):
                raise DataQualityError("groups must have one code per asset")
        for k in self.fields:
            self.field_units.setdefault(k, _DEFAULT_UNITS.get(k, "dimensionless"))

    # ------------------------------------------------------------------
    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.assets)

    @property
    def close(self) -> np.ndarray:
        return self.fields["close"]

    def returns(self) -> np.ndarray:
        if "returns" in self.fields:
            return self.fields["returns"]
        return _simple_returns(self.close)

    def forward_returns(self, delay: int = 1) -> np.ndarray:
        """``fwd[t]`` = return earned by a position decided at close ``t``.

        With ``delay=1`` the trade executes at the close of ``t+1`` and earns the
        close-to-close return of ``t+2``. The last ``1 + delay`` rows are NaN.
        """
        r = self.returns()
        k = 1 + int(delay)
        fwd = np.full_like(r, np.nan)
        if k < self.T:
            fwd[:-k] = r[k:]
        return fwd

    # ------------------------------------------------------------------
    def clean(self, max_abs_return: float = 0.8) -> "MarketPanel":
        """Fix common vendor problems in place and record a quality report."""
        q: dict = {}
        bad_price = 0
        for k in PRICE_FIELDS:
            if k in self.fields:
                a = self.fields[k]
                m = np.isfinite(a) & (a <= 0)
                bad_price += int(m.sum())
                a[m | ~np.isfinite(a)] = np.nan
        q["non_positive_prices"] = bad_price
        if "volume" in self.fields:
            v = self.fields["volume"]
            neg = np.isfinite(v) & (v < 0)
            q["negative_volume"] = int(neg.sum())
            v[neg] = np.nan
        # OHLC consistency
        if {"high", "low"} <= self.fields.keys():
            hi, lo = self.fields["high"], self.fields["low"]
            stack = [self.close] + [self.fields[k] for k in ("open",) if k in self.fields]
            ref_hi = np.fmax.reduce(stack)
            ref_lo = np.fmin.reduce(stack)
            fix = (hi < ref_hi) | (lo > ref_lo) | (hi < lo)
            q["ohlc_inconsistent"] = int(np.nansum(fix))
            self.fields["high"] = np.fmax(hi, ref_hi)
            self.fields["low"] = np.fmin(lo, ref_lo)
        r = _simple_returns(self.close)
        extreme = np.isfinite(r) & (np.abs(r) > max_abs_return)
        q["extreme_returns_removed"] = int(extreme.sum())
        r[extreme] = np.nan
        self.fields["returns"] = r
        self.field_units["returns"] = "dimensionless"
        q["missing_close_fraction"] = float(np.mean(~np.isfinite(self.close)))
        q["n_dates"], q["n_assets"] = self.T, self.N
        q["start"], q["end"] = str(self.dates[0]), str(self.dates[-1])
        self.quality.update(q)
        return self

    def slice(self, start: int, stop: int | None) -> "MarketPanel":
        sl = slice(start, stop)
        return MarketPanel(
            dates=self.dates[sl],
            assets=self.assets.copy(),
            fields={k: v[sl].copy() for k, v in self.fields.items()},
            groups=None if self.groups is None else self.groups.copy(),
            group_names=self.group_names,
            field_units=dict(self.field_units),
            quality=dict(self.quality),
        )

    def fingerprint(self) -> str:
        h = hashlib.sha1()
        h.update(self.dates.astype("int64").tobytes())
        h.update("|".join(self.assets.tolist()).encode())
        c = np.nan_to_num(self.close[:: max(1, self.T // 50)], nan=-1.0)
        h.update(np.round(c, 6).tobytes())
        return h.hexdigest()[:16]

    def date_index(self, date) -> int:
        """Index of the last row on or before ``date``."""
        d = np.datetime64(date).astype(self.dates.dtype)
        i = int(np.searchsorted(self.dates, d, side="right")) - 1
        if i < 0:
            raise IndexError(f"{date} is before the first date {self.dates[0]}")
        return i


def normalise_timestamps(values) -> np.ndarray:
    """Daily data -> ``datetime64[D]``; intraday bars keep second resolution."""
    d = np.asarray(values)
    if d.dtype.kind != "M":
        d = np.array(d, dtype="datetime64[s]")
    days = d.astype("datetime64[D]")
    if d.size and (d.astype("datetime64[s]") != days.astype("datetime64[s]")).any():
        return d.astype("datetime64[s]")
    return days


def _simple_returns(close: np.ndarray) -> np.ndarray:
    r = np.full_like(close, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = close[1:] / close[:-1] - 1.0
    r[~np.isfinite(r)] = np.nan
    return r


# --------------------------------------------------------------------------
# universe
# --------------------------------------------------------------------------


@dataclass
class UniverseConfig:
    min_price: float = 1.0
    min_dollar_volume: float = 0.0  # average daily traded value threshold
    adv_window: int = 20
    top_n: int = 0  # keep only the N most liquid names each day (0 = no cap)
    min_history: int = 20  # days of price history required before trading a name


def build_universe(panel: MarketPanel, cfg: UniverseConfig) -> np.ndarray:
    """Point-in-time tradable mask: row ``t`` only uses data up to ``t``."""
    return universe_mask(panel.close, panel.fields.get("volume"), cfg)


def universe_mask(close: np.ndarray, volume: np.ndarray | None, cfg: UniverseConfig,
                  prior_counts: np.ndarray | None = None) -> np.ndarray:
    """Tradable mask from raw arrays.

    ``prior_counts`` (per asset) is the number of valid prices *before* the
    first row, so a trailing window gives exactly the same answer as the full
    history (used by the real-time engine).
    """
    T = close.shape[0]
    ok = np.isfinite(close) & (close >= cfg.min_price)
    hist = np.cumsum(np.isfinite(close), axis=0)
    if prior_counts is not None:
        hist = hist + prior_counts[None, :]
    ok &= hist >= cfg.min_history
    if volume is not None:
        vol = volume
        ok &= np.isfinite(vol) & (vol > 0)
        dv = np.where(np.isfinite(vol * close), vol * close, 0.0)
        c = np.cumsum(dv, axis=0)
        adv = c.copy()
        w = cfg.adv_window
        if w < T:
            adv[w:] -= c[:-w]
        adv /= np.minimum(np.arange(1, T + 1), w)[:, None]
        if cfg.min_dollar_volume > 0:
            ok &= adv >= cfg.min_dollar_volume
        if cfg.top_n and cfg.top_n < close.shape[1]:
            score = np.where(ok, adv, -np.inf)
            rank = np.argsort(np.argsort(-score, axis=1, kind="stable"), axis=1, kind="stable")
            ok &= rank < cfg.top_n
    return ok

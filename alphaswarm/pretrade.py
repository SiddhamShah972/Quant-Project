"""Pre-trade controls: a kill switch and hard limits checked on every order batch.

The model proposes target weights; these controls decide what is actually sent.
They run after the risk overlay, on the orders themselves, in both the real-time
engine and the autopilot. The paper book records what was *sent*, so the track
record shows the effect of the limits instead of the model's wishes.

* **Kill switch.** A file named ``KILL`` in the state directory (written by
  ``alphaswarm halt``) stops trading on the next bar: ``flatten`` sends orders to
  close every position, ``freeze`` sends nothing and keeps what is held. Research
  and monitoring carry on. ``alphaswarm resume`` deletes the file.
* **Hard limits** (``[limits]``, all off by default):

  - ``max_weight``: per-name cap on the absolute position, as a fraction of capital;
  - ``max_gross``: cap on gross exposure (sum of absolute weights);
  - ``max_participation``: a trade in one name may not exceed this fraction of its
    20-bar average traded value. Names with unknown liquidity are not traded;
  - ``max_turnover``: cap on the sum of absolute trades in one rebalance.

  A binding limit moves the book only part of the way to the target; it gets
  there over the next rebalances. Positions are never pushed beyond the target or
  beyond the limits by a partial move.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import LimitsConfig

__all__ = ["LimitsConfig", "KILL_FILE", "kill_status", "halt", "resume", "apply_limits", "limits_enabled",
           "trailing_adv"]

KILL_FILE = "KILL"
_ACTIONS = ("flatten", "freeze")


def limits_enabled(cfg: LimitsConfig | None) -> bool:
    return bool(cfg) and any(v > 0 for v in (cfg.max_weight, cfg.max_gross, cfg.max_participation, cfg.max_turnover))


# =============================================================================
# kill switch
# =============================================================================


def kill_status(state_dir) -> dict | None:
    """``None`` if trading is allowed, else ``{"action", "reason", "at"}``. An unreadable file still halts."""
    p = Path(state_dir) / KILL_FILE
    if not p.exists():
        return None
    try:
        info = json.loads(p.read_text(encoding="utf-8") or "{}")
    except (OSError, ValueError):
        info = {}
    if not isinstance(info, dict):
        info = {}
    action = info.get("action", "flatten")
    return {"action": action if action in _ACTIONS else "flatten", "reason": str(info.get("reason", "")),
            "at": info.get("at")}


def halt(state_dir, reason: str = "", action: str = "flatten") -> Path:
    if action not in _ACTIONS:
        raise ValueError(f"action must be one of {_ACTIONS}, got {action!r}")
    from .memory import atomic_write_json

    p = Path(state_dir) / KILL_FILE
    atomic_write_json(p, {"action": action, "reason": reason, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return p


def resume(state_dir) -> bool:
    p = Path(state_dir) / KILL_FILE
    if p.exists():
        p.unlink()
        return True
    return False


# =============================================================================
# limits
# =============================================================================


def trailing_adv(close: np.ndarray, volume: np.ndarray | None, window: int = 20) -> np.ndarray | None:
    """Average traded value over the last ``window`` rows of ``close``/``volume`` (``None`` without volume)."""
    if volume is None:
        return None
    c, v = np.asarray(close[-window:], dtype=float), np.asarray(volume[-window:], dtype=float)
    dv = c * v
    ok = np.isfinite(dv)
    n = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(ok, dv, 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)


def _clean(x, n) -> np.ndarray:
    a = np.zeros(n) if x is None else np.asarray(x, dtype=float)
    return np.where(np.isfinite(a), a, 0.0)


def apply_limits(target, held, cfg: LimitsConfig | None, capital: float = 0.0, adv=None,
                 kill: dict | None = None) -> tuple[np.ndarray, dict]:
    """Weights to actually send, given the model's ``target`` and the ``held`` (last sent) weights."""
    target = _clean(target, len(target))
    held = _clean(held, len(target))
    rep: dict = {"status": "ok", "binding": []}
    if kill:
        w = np.zeros_like(target) if kill["action"] == "flatten" else held.copy()
        rep.update(status="halted", action=kill["action"], reason=kill.get("reason", ""))
        return w, rep
    if not limits_enabled(cfg):
        return target, rep
    w = target.copy()
    if cfg.max_weight > 0 and (np.abs(w) > cfg.max_weight).any():
        rep["binding"].append(f"max_weight: {int((np.abs(w) > cfg.max_weight).sum())} names capped")
        w = np.clip(w, -cfg.max_weight, cfg.max_weight)
    g = np.abs(w).sum()
    if cfg.max_gross > 0 and g > cfg.max_gross:
        rep["binding"].append(f"max_gross: target gross {g:.3f} scaled to {cfg.max_gross:.3f}")
        w *= cfg.max_gross / g
    trade = w - held
    if cfg.max_participation > 0 and adv is not None and capital > 0:
        with np.errstate(invalid="ignore", divide="ignore"):
            lim = cfg.max_participation * np.asarray(adv, dtype=float) / capital  # max |trade| in weight units
        lim = np.where(np.isfinite(lim) & (lim > 0), lim, 0.0)  # unknown liquidity: do not trade the name
        over = np.abs(trade) > lim + 1e-15
        if over.any():
            rep["binding"].append(f"max_participation: {int(over.sum())} trades cut to "
                                  f"{cfg.max_participation:.1%} of average traded value")
            trade = np.clip(trade, -lim, lim)
    t = np.abs(trade).sum()
    if cfg.max_turnover > 0 and t > cfg.max_turnover:
        rep["binding"].append(f"max_turnover: {t:.3f} scaled to {cfg.max_turnover:.3f}")
        trade *= cfg.max_turnover / t
    w = held + trade
    if cfg.max_gross > 0 and np.abs(w).sum() > cfg.max_gross * (1 + 1e-12):
        # per-name partial moves can add gross (new names entered, illiquid ones not yet exited):
        # shrink only the trades that increase a position until the cap holds
        w = _cap_gross(held, trade, cfg.max_gross)
        rep["binding"].append("max_gross: position increases scaled while exits complete")
    rep["turnover"] = float(np.abs(w - held).sum())
    rep["gross"] = float(np.abs(w).sum())
    return w, rep


def _cap_gross(held: np.ndarray, trade: np.ndarray, cap: float) -> np.ndarray:
    inc = np.abs(held + trade) > np.abs(held)  # trades that grow a position
    fixed = np.where(inc, held, held + trade)  # positions with only the reducing trades applied
    if np.abs(fixed).sum() >= cap:
        return fixed  # cannot get under the cap without forcing exits faster than allowed
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if np.abs(np.where(inc, held + mid * trade, fixed)).sum() <= cap:
            lo = mid
        else:
            hi = mid
    return np.where(inc, held + lo * trade, fixed)

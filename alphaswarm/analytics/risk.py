"""Point-in-time statistical risk model and a risk overlay for target weights.

The model is a rolling PCA factor model, re-estimated every ``model_refresh``
bars on the trailing ``model_window`` bars of returns (data up to and including
the current bar only)::

    cov = B F B' + diag(D)      B: loadings (N x k), F: factor covariance, D: specific variance

The overlay turns any dollar-neutral target into a risk-managed book:

1. **beta-neutral**: remove exposure to the equal-weighted market while staying
   dollar-neutral (projection onto the null space of [1, beta]);
2. **position caps**: no name above ``max_weight`` of gross;
3. **volatility target**: scale so ex-ante annualised volatility equals
   ``target_vol``, never above ``max_gross`` leverage.

A long-only book (``long_only=True``) is never made market- or beta-neutral,
which would need shorts: capped weight goes to the other held names, and the
volatility target can only move money into cash (no leverage).

The same function runs in backtests, the autopilot and the real-time engine,
so research, deployment and trading see the same book.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import periods_per_year

__all__ = ["RiskModel", "estimate_model", "overlay_row", "apply_risk", "risk_enabled"]


def risk_enabled(cfg) -> bool:
    return bool(cfg) and (cfg.target_vol > 0 or cfg.beta_neutral or cfg.max_weight > 0)


@dataclass
class RiskModel:
    B: np.ndarray  # (N, k) loadings, zero for names without enough history
    F: np.ndarray  # (k, k) factor covariance per bar
    D: np.ndarray  # (N,) specific variance per bar
    beta: np.ndarray  # (N,) beta to the equal-weighted market

    def variance(self, w: np.ndarray) -> float:
        x = self.B.T @ w
        return float(x @ self.F @ x + np.sum(self.D * w * w))


def estimate_model(returns: np.ndarray, k: int = 5, min_valid: float = 0.8) -> RiskModel | None:
    """Fit the factor model on a (window x N) block of returns; None if too little data."""
    W, N = returns.shape
    valid = np.isfinite(returns)
    cols = valid.mean(axis=0) >= min_valid
    if W < 30 or cols.sum() < max(k + 5, 10):
        return None
    X = returns[:, cols]
    mu = np.nanmean(X, axis=0)
    X = np.where(np.isfinite(X), X - mu, 0.0)
    mkt = X.mean(axis=1)
    beta_c = X.T @ mkt / max(float(mkt @ mkt), 1e-18)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = int(min(k, len(S) - 1))
    f = U[:, :k] * S[:k]
    Bc = Vt[:k].T
    resid = X - f @ Bc.T
    Dc = resid.var(axis=0, ddof=1)
    Dc = np.maximum(Dc, 0.1 * float(np.median(Dc)) + 1e-12)  # floor: no name looks riskless
    F = np.atleast_2d(np.cov(f, rowvar=False))
    B = np.zeros((N, k))
    B[cols] = Bc
    D = np.full(N, float(np.max(Dc)))  # names without history are treated as the riskiest
    D[cols] = Dc
    beta = np.ones(N)
    beta[cols] = beta_c
    return RiskModel(B=B, F=F, D=D, beta=beta)


def _project_neutral(w: np.ndarray, adjust: np.ndarray, beta: np.ndarray | None) -> np.ndarray:
    """Restore zero net (and zero beta) exposure by the smallest change to the ``adjust`` names.

    Names outside ``adjust`` (e.g. those pinned at their cap) keep their weight.
    """
    rows = [np.ones_like(w)]
    if beta is not None:
        rows.append(beta)
    A = np.vstack(rows)
    resid = A @ w  # current exposures, all names included
    Aa = A[:, adjust]
    try:
        x = w[adjust] - Aa.T @ np.linalg.solve(Aa @ Aa.T + 1e-12 * np.eye(len(rows)), resid)
    except np.linalg.LinAlgError:
        return w
    out = w.copy()
    out[adjust] = x
    return out


def _overlay_long_only(w: np.ndarray, model: RiskModel | None, cfg, ann: float | None) -> np.ndarray:
    total = w.sum()
    active = w > 0
    if cfg.max_weight > 0 and active.sum() * cfg.max_weight >= 1.0:  # caps are feasible: pin and redistribute
        pinned = np.zeros_like(active)
        for _ in range(100):
            cap = cfg.max_weight * total
            over = active & ~pinned & (w > cap * (1 + 1e-12))
            if not over.any():
                break
            pinned |= over
            w = np.where(pinned, cap, w)
            free = active & ~pinned
            room = total - w[pinned].sum()
            if free.any() and w[free].sum() > 0:
                w = np.where(free, w * room / w[free].sum(), w)
    if cfg.target_vol > 0 and model is not None:
        vol = np.sqrt(max(model.variance(w), 0.0) * (ann or periods_per_year()))
        if vol > 0:
            w = w * min(cfg.target_vol / vol, 1.0)  # the rest stays in cash: a long-only account does not borrow
    return w


def overlay_row(w: np.ndarray, model: RiskModel | None, cfg, ann: float | None = None,
                long_only: bool = False) -> np.ndarray:
    gross0 = np.abs(w).sum()
    if gross0 == 0:
        return w
    if long_only:
        return _overlay_long_only(w, model, cfg, ann)
    active = w != 0
    beta = model.beta if (model is not None and cfg.beta_neutral) else None
    if beta is not None:
        w = _project_neutral(w, active, beta)
    if cfg.max_weight > 0:
        pinned = np.zeros_like(active)
        for _ in range(100):  # pin offenders at the cap, re-neutralise with the free names, repeat
            cap = cfg.max_weight * np.abs(w).sum()
            over = active & (np.abs(w) > cap * (1 + 1e-12))
            if not over.any():
                break
            pinned |= over
            w = np.where(pinned, np.sign(w) * cap, w)
            free = active & ~pinned
            if free.sum() < 3:
                break
            w = _project_neutral(w, free, beta)
    g = np.abs(w).sum()
    if g == 0:
        return w
    w = w * (gross0 / g)  # keep the original gross before any vol targeting
    if cfg.target_vol > 0 and model is not None:
        vol = np.sqrt(max(model.variance(w), 0.0) * (ann or periods_per_year()))
        if vol > 0:
            scale = min(cfg.target_vol / vol, cfg.max_gross / np.abs(w).sum())
            w = w * scale
    return w


def model_schedule(T: int, cfg, offset: int = 0) -> list[int]:
    """Row indices (relative to the panel) at which the model is re-estimated.

    ``offset`` is the absolute bar index of row 0, so streaming and batch runs
    refresh on the same bars.
    """
    first = cfg.model_window - 1
    return [t for t in range(T) if (t + offset) >= first and (t + offset) % cfg.model_refresh == 0]


def models_for(returns: np.ndarray, cfg, offset: int = 0, cache: dict | None = None) -> dict[int, RiskModel | None]:
    key = (returns.shape, cfg.model_window, cfg.model_refresh, cfg.model_factors, offset)
    if cache is not None and key in cache:
        return cache[key]
    out = {}
    for t in model_schedule(returns.shape[0], cfg, offset):
        lo = t - cfg.model_window + 1
        if lo >= 0:
            out[t] = estimate_model(returns[lo : t + 1], cfg.model_factors)
    if cache is not None:
        cache[key] = out
    return out


def apply_risk(W: np.ndarray, returns: np.ndarray, cfg, offset: int = 0, cache: dict | None = None,
               long_only: bool = False, rebal: np.ndarray | None = None) -> np.ndarray:
    """Overlay every row of a (T x N) weight matrix with the model in force at that row.

    When ``rebal`` is provided, only rebalance rows are overlaid and intermediate rows carry
    forward the rebalance-day target (held shares then drift in :func:`drift_weights`).
    """
    if not risk_enabled(cfg):
        return W
    models = models_for(returns, cfg, offset, cache)
    refresh = sorted(models)
    out = np.zeros_like(W)
    j, model = -1, None
    ann = periods_per_year()
    for t in range(W.shape[0]):
        while j + 1 < len(refresh) and refresh[j + 1] <= t:
            j += 1
            model = models[refresh[j]]
        if rebal is None or rebal[t]:
            out[t] = overlay_row(W[t], model, cfg, ann, long_only=long_only)
        elif t > 0:
            out[t] = out[t - 1]
    return out

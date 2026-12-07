"""Persistent and working memory shared by the agents.

``KnowledgeBase`` (on disk, survives runs)
    * factor library (accepted factors with full provenance),
    * trial ledger: every hypothesis ever evaluated. This makes multiple-testing
      corrections honest across runs and stops the swarm re-testing old ideas,
    * validation-trial statistics used by the Deflated Sharpe Ratio,
    * learned agent state (priors, bandits, meta policy), so a second run starts
      smarter than the first,
    * holdout-usage counter, so repeated peeking at the test set is visible.

``ResultStore`` (in memory, one run)
    Full daily series of evaluated factors. It exposes a *train-only* view to
    the research agents and a *sealed* view (train + validation) to the critic,
    enforcing the information barrier between search and validation.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import fsutil
from .analytics.backtest import FactorRun, Segments

__all__ = ["FactorRecord", "KnowledgeBase", "ResultStore", "atomic_write_json"]


def atomic_write_json(path: Path, obj, compact: bool = False, durable: bool = True) -> None:
    """Write JSON so readers see the old or the new file, never half of one; ``durable`` also flushes it to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # json.dumps (not json.dump) so the C encoder is used: json.dump streams through
    # the pure-Python encoder and is ~10x slower, which matters on per-bar checkpoints
    if compact:
        text = json.dumps(obj, separators=(",", ":"), default=_default)
    else:
        text = json.dumps(obj, indent=2, default=_default)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            if durable:
                fh.flush()
                os.fsync(fh.fileno())
        fsutil.replace(tmp, path)  # retried on Windows while a reader holds the file
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)


def _clean_floats(d):
    if isinstance(d, dict):
        return {k: _clean_floats(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_clean_floats(v) for v in d]
    if isinstance(d, (float, np.floating)):
        v = float(d)
        return v if np.isfinite(v) else None
    if isinstance(d, np.integer):
        return int(d)
    return d


@dataclass
class FactorRecord:
    expr: str  # oriented, canonical expression (higher value = buy)
    key: str  # sign-free hypothesis identity
    origin: str  # "gp" | "llm" | "seed" | ...
    operator: str
    round: int
    run_id: str
    train: dict
    validation: dict
    dsr: float
    accepted_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    rationale: str = ""
    accepted_through: str | None = None  # last data date used to accept it; later data is out-of-sample
    status: str = "active"  # active | retired
    retired_reason: str = ""
    long_only: dict | None = None  # optional long-only active validation metrics when portfolio.long_only is on

    def to_dict(self) -> dict:
        d = _clean_floats(asdict(self))
        if d.get("long_only") is None:
            d.pop("long_only", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FactorRecord":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


class KnowledgeBase:
    def __init__(self, state_dir: str | Path):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.library: dict[str, FactorRecord] = {}
        self.ledger: dict[str, dict] = {}
        # every validation trial: per-period Sharpe + the validation window it was tested on
        self.validation_trials: list[dict] = []
        self.validation_avg_corr: float = 0.0
        self.agent_state: dict[str, dict] = {}
        self.meta: dict = {"runs": [], "holdout_views": 0, "fingerprint": None}
        self.portfolio_spec: dict | None = None
        self._new_trials: list[dict] = []
        self._load()

    # ---- persistence -------------------------------------------------------
    @property
    def _paths(self):
        d = self.dir
        return {
            "library": d / "library.json",
            "ledger": d / "ledger.jsonl",
            "state": d / "agent_state.json",
            "meta": d / "meta.json",
            "validation": d / "validation_trials.json",
            "portfolio": d / "portfolio.json",
        }

    def _load(self) -> None:
        p = self._paths
        if p["library"].exists():
            for d in json.loads(p["library"].read_text()):
                rec = FactorRecord.from_dict(d)
                self.library[rec.key] = rec
        if p["ledger"].exists():
            with open(p["ledger"], encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # tolerate a torn last line after a crash
                    self.ledger[rec["key"]] = {**self.ledger.get(rec["key"], {}), **rec}
        if p["state"].exists():
            self.agent_state = json.loads(p["state"].read_text())
        if p["meta"].exists():
            self.meta.update(json.loads(p["meta"].read_text()))
        if p["validation"].exists():
            v = json.loads(p["validation"].read_text())
            self.validation_trials = [t for t in v.get("trials", []) if t.get("sr") is not None]
            self.validation_trials += [{"sr": float(x), "start": None, "end": None} for x in v.get("srs", [])
                                       if x is not None]  # older format
            self.validation_avg_corr = float(v.get("avg_corr", 0.0))
        if p["portfolio"].exists():
            self.portfolio_spec = json.loads(p["portfolio"].read_text())

    def save(self) -> None:
        p = self._paths
        atomic_write_json(p["library"], [r.to_dict() for r in self.library.values()])
        atomic_write_json(p["state"], _clean_floats(self.agent_state))
        atomic_write_json(p["meta"], _clean_floats(self.meta))
        atomic_write_json(
            p["validation"], {"trials": _clean_floats(self.validation_trials), "avg_corr": self.validation_avg_corr}
        )
        if self.portfolio_spec is not None:
            atomic_write_json(p["portfolio"], _clean_floats(self.portfolio_spec))
        elif p["portfolio"].exists():
            p["portfolio"].unlink()  # book halted: never leave a stale portfolio behind
        if self._new_trials:
            with open(p["ledger"], "a", encoding="utf-8") as fh:
                for rec in self._new_trials:
                    fh.write(json.dumps(_clean_floats(rec), default=_default) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._new_trials.clear()

    # ---- trials --------------------------------------------------------------
    def seen(self, key: str) -> bool:
        return key in self.ledger

    def record_trial(self, rec: dict) -> None:
        rec = _clean_floats(rec)
        self.ledger[rec["key"]] = {**self.ledger.get(rec["key"], {}), **rec}
        self._new_trials.append(rec)

    def record_validation(self, key: str, verdict: str, reasons: list[str], val_sr_per_period: float,
                          start: str | None = None, end: str | None = None) -> None:
        if np.isfinite(val_sr_per_period):
            self.validation_trials.append({"sr": float(val_sr_per_period), "start": start, "end": end})
        self.record_trial({"key": key, "submitted": True, "verdict": verdict, "reasons": reasons})

    def overlapping_trials(self, start: str | None) -> list[dict]:
        """Validation trials whose window overlaps one starting at ``start``.

        Multiple-testing penalties apply to tests run on the *same* data. When the
        validation window rolls forward onto new data, trials run on windows that
        ended before it began no longer inflate the bar.
        """
        if start is None:
            return list(self.validation_trials)
        return [t for t in self.validation_trials if t.get("end") is None or t["end"] >= start]

    @property
    def validation_srs(self) -> list[float]:
        return [t["sr"] for t in self.validation_trials]

    @property
    def n_trials(self) -> int:
        return len(self.ledger)

    @property
    def n_validation_trials(self) -> int:
        return len(self.validation_trials)

    # ---- library -------------------------------------------------------------
    def active_factors(self) -> list[FactorRecord]:
        return [r for r in self.library.values() if r.status == "active"]

    def add_factor(self, rec: FactorRecord) -> None:
        self.library[rec.key] = rec

    def retire(self, key: str, reason: str) -> None:
        if key in self.library:
            self.library[key].status = "retired"
            self.library[key].retired_reason = reason


class ResultStore:
    """Daily series of evaluated factors for the current run (bounded memory)."""

    def __init__(self, segments: Segments, capacity: int = 4000, materializer=None):
        self.seg = segments
        self.capacity = capacity
        self._runs: dict[str, dict] = {}
        self._protected: set[str] = set()
        # computes the full (train + validation) series on demand for entries that
        # were only screened on training rows: fn(key, expr) -> FactorRun
        self.materializer = materializer

    def __contains__(self, key: str) -> bool:
        return key in self._runs

    def put(self, key: str, expr: str, run: FactorRun, fitness: float) -> None:
        self._runs[key] = {
            "expr": expr,
            "fitness": float(fitness) if np.isfinite(fitness) else -np.inf,
            "pnl_gross": run.pnl_gross.astype(np.float32),
            "cost": run.cost.astype(np.float32),
            "turnover": run.turnover.astype(np.float32),
            "ic": run.ic.astype(np.float32),
            "coverage": run.coverage.astype(np.float32),
        }
        if len(self._runs) > self.capacity:
            self._evict()

    def _evict(self) -> None:
        victims = sorted(
            (k for k in self._runs if k not in self._protected), key=lambda k: self._runs[k]["fitness"]
        )
        for k in victims[: max(1, len(self._runs) - self.capacity)]:
            del self._runs[k]

    def protect(self, key: str) -> None:
        self._protected.add(key)

    def unprotect(self, key: str) -> None:
        self._protected.discard(key)

    def expr(self, key: str) -> str:
        return self._runs[key]["expr"]

    def _run(self, key: str, upto: int | None) -> FactorRun:
        r = self._runs[key]
        sl = slice(0, upto)
        return FactorRun(
            pnl_gross=r["pnl_gross"][sl].astype(np.float64),
            cost=r["cost"][sl].astype(np.float64),
            turnover=r["turnover"][sl].astype(np.float64),
            ic=r["ic"][sl].astype(np.float64),
            coverage=r["coverage"][sl].astype(np.float64),
        )

    def train_view(self, key: str) -> FactorRun:
        """What research agents may see: training rows only."""
        return self._run(key, self.seg.train.stop)

    def train_pnl(self, key: str) -> np.ndarray:
        r = self._runs[key]
        tr = self.seg.train
        return (r["pnl_gross"][tr] - r["cost"][tr]).astype(np.float64)

    def sealed(self, key: str) -> FactorRun:
        """Train + validation rows: for the critic and portfolio agent only."""
        r = self._runs[key]
        if len(r["pnl_gross"]) < self.seg.validation.stop:
            if self.materializer is None:
                raise RuntimeError(f"{key}: only screened on training rows and no materializer is set")
            self.put(key, r["expr"], self.materializer(key, r["expr"]), r["fitness"])
        return self._run(key, self.seg.validation.stop)

"""Integrity: signed orders and a tamper-evident audit log.

**Signed orders.** Every order manifest (``outbox/latest_orders.json``) carries
the SHA-256 of the targets file it describes and an increasing sequence number.
With a signing key it also carries an HMAC-SHA256 signature over both. An OMS
that checks the signature knows the orders came from this engine and were not
changed in the outbox, a bucket or in transit; one that checks the sequence
number refuses old orders replayed to it.

**Audit log.** ``audit.log`` records every order batch, every paper P&L row,
every deployment (with the full portfolio spec) and every event. Each entry
carries the hash of the one before it (an HMAC when a key is set), so editing,
deleting, inserting or re-ordering any past entry breaks the chain, and without
the key nobody can forge a consistent replacement. ``alphaswarm verify`` checks
the chain, and that ``track_record.csv`` and the latest orders match it: the
out-of-sample track record can be shown to be the one the engine wrote.

The key comes from an environment variable (``security.signing_key_env``), never
from a file in the state directory; ``alphaswarm keygen`` makes one.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import logging
import os
import time
from pathlib import Path

from .config import SecurityConfig

log = logging.getLogger("alphaswarm.security")

__all__ = ["load_key", "canonical", "file_sha256", "seal_manifest", "verify_manifest", "AuditLog", "verify_audit",
           "verify_state", "spec_digest", "MIN_KEY_CHARS"]

MIN_KEY_CHARS = 32


def load_key(cfg: SecurityConfig | None) -> bytes | None:
    """The signing key from the environment, or ``None``. A key that is set but too short is an error."""
    if cfg is None:
        return None
    value = os.environ.get(cfg.signing_key_env or "", "")
    if not value:
        if cfg.require_signing:
            raise ValueError(f"security.require_signing is on but ${cfg.signing_key_env} is not set "
                             "(make a key with: alphaswarm keygen)")
        return None
    if len(value) < MIN_KEY_CHARS:
        raise ValueError(f"${cfg.signing_key_env} is shorter than {MIN_KEY_CHARS} characters; "
                         "make a key with: alphaswarm keygen")
    return value.encode()


def canonical(obj) -> bytes:
    """One byte string per JSON value: sorted keys, no whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode()


def _mac(key: bytes | None, data: bytes) -> str:
    return hmac.new(key, data, hashlib.sha256).hexdigest() if key else hashlib.sha256(data).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spec_digest(spec) -> str | None:
    return None if spec is None else hashlib.sha256(canonical(spec)).hexdigest()


# =============================================================================
# signed orders
# =============================================================================


def seal_manifest(manifest: dict, targets_path: Path, key: bytes | None, seq: int) -> dict:
    """Bind the manifest to its targets file (hash), number it, and sign it if there is a key."""
    m = {k: v for k, v in manifest.items() if k != "signature"}
    m.update(seq=int(seq), targets_file=Path(targets_path).name, targets_sha256=file_sha256(targets_path),
             signed=key is not None)
    if key is not None:
        m["signature"] = _mac(key, canonical(m))
    return m


def verify_manifest(manifest_path, key: bytes | None = None, min_seq: int | None = None) -> list[str]:
    """Problems with an order manifest (empty list = good). For the OMS side; needs only the standard library.

    ``key``: the signing key, if orders are signed (then an unsigned manifest is a problem).
    ``min_seq``: the last sequence number already executed; anything not newer is a replay.
    """
    path = Path(manifest_path)
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"cannot read manifest: {type(exc).__name__}"]
    problems = []
    if "targets_sha256" not in m:
        return ["manifest is not sealed (no targets_sha256)"]
    target = path.parent / str(m.get("targets_file", "latest_targets.csv"))
    if target.parent != path.parent:
        return ["targets_file must be next to the manifest"]
    try:
        if not hmac.compare_digest(file_sha256(target), str(m["targets_sha256"])):
            problems.append(f"{target.name} does not match the manifest (changed, or replaced since: re-read both)")
    except OSError:
        problems.append(f"{target.name} is missing")
    if key is not None:
        sig = m.get("signature")
        body = {k: v for k, v in m.items() if k != "signature"}
        if not sig:
            problems.append("manifest is not signed")
        elif not hmac.compare_digest(str(sig), _mac(key, canonical(body))):
            problems.append("bad signature: not written by an engine holding this key, or altered")
    if min_seq is not None and int(m.get("seq", -1)) <= int(min_seq):
        problems.append(f"sequence {m.get('seq')} is not newer than {min_seq}: old orders replayed")
    return problems


# =============================================================================
# audit log
# =============================================================================


class AuditLog:
    """Append-only, hash-chained log. Entries: ``{seq, at, kind, data, prev, alg, hash}``, one JSON per line."""

    def __init__(self, path, key: bytes | None = None):
        self.path = Path(path)
        self.key = key
        self.alg = "hmac-sha256" if key else "sha256"
        self.seq, self.prev = 0, "0" * 64
        self._fh = None
        self._resume()

    def _resume(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "rb") as fh:
            data = fh.read()
        if not data:
            return
        end = len(data)
        if not data.endswith(b"\n"):  # a crash mid-write left half a line: it was never a complete entry
            cut = data.rfind(b"\n") + 1
            log.warning("audit log: removing an incomplete last entry (%d bytes) left by a crash", end - cut)
            with open(self.path, "r+b") as fh:
                fh.truncate(cut)
            data = data[:cut]
            if not data:
                return
        last = data.rstrip(b"\n").rsplit(b"\n", 1)[-1]
        entry = json.loads(last)
        self.seq, self.prev = int(entry["seq"]), str(entry["hash"])
        if entry.get("alg") != self.alg:
            log.warning("audit log was written with %s, continuing with %s (a signing key was added or removed)",
                        entry.get("alg"), self.alg)

    def append(self, kind: str, data: dict) -> str:
        entry = {"seq": self.seq + 1, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind,
                 "data": json.loads(canonical(data)), "prev": self.prev, "alg": self.alg}
        h = _mac(self.key, canonical(entry))
        entry["hash"] = h
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")
        self._fh.write(canonical(entry).decode() + "\n")
        self._fh.flush()
        self.seq, self.prev = entry["seq"], h
        return h

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def verify_audit(path, key: bytes | None = None) -> dict:
    """Walk the chain. Returns ``{ok, entries, keyed, problems, pnl_rows, last_orders}``."""
    path = Path(path)
    out = {"ok": True, "entries": 0, "keyed": False, "unsigned_prefix": 0, "problems": [], "pnl_rows": [],
           "last_orders": None}
    if not path.exists():
        out.update(ok=False, problems=["no audit log"])
        return out
    prev, seq = "0" * 64, 0
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.endswith("\n"):
                out["problems"].append(f"line {n}: incomplete last entry")
                break
            try:
                e = json.loads(line)
                body = {k: v for k, v in e.items() if k != "hash"}
                keyed = e.get("alg") == "hmac-sha256"
            except (ValueError, AttributeError):
                out["problems"].append(f"line {n}: not a valid entry")
                break
            if keyed and key is None:
                out["problems"].append("the log is signed: give the signing key to verify it")
                break
            if out["keyed"] and not keyed:  # downgrade: unsigned entries after signed ones
                out["problems"].append(f"line {n}: unsigned entry after signed ones")
            out["keyed"] |= keyed
            if not out["keyed"]:
                out["unsigned_prefix"] += 1
            if e.get("seq") != seq + 1:
                out["problems"].append(f"line {n}: sequence {e.get('seq')} after {seq} (entries removed or inserted)")
            if e.get("prev") != prev:
                out["problems"].append(f"line {n}: does not follow the entry before it (history changed)")
            if not hmac.compare_digest(str(e.get("hash")), _mac(key if keyed else None, canonical(body))):
                out["problems"].append(f"line {n}: entry altered (hash mismatch)")
            prev, seq = str(e.get("hash")), int(e.get("seq", seq + 1))
            out["entries"] += 1
            if e.get("kind") == "pnl":
                out["pnl_rows"].append(e["data"])
            elif e.get("kind") == "orders":
                out["last_orders"] = e["data"]
            if len(out["problems"]) > 20:
                out["problems"].append("... stopping after 20 problems")
                break
    if key is not None and out["entries"] and not out["keyed"]:
        out["problems"].append("a signing key was given but no entry is signed (log rewritten without the key?)")
    out["ok"] = not out["problems"]
    return out


def verify_state(state_dir, key: bytes | None = None) -> dict:
    """Audit chain + track record + latest orders, for a state directory."""
    sd = Path(state_dir)
    rep = verify_audit(sd / "audit.log", key)
    problems = list(rep["problems"])
    track = sd / "track_record.csv"
    rows = []
    if track.exists():
        with open(track, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    logged = rep["pnl_rows"]
    if rows or logged:
        if len(rows) != len(logged):
            problems.append(f"track_record.csv has {len(rows)} rows, the audit log {len(logged)}")
        for i, (a, b) in enumerate(zip(rows, logged)):
            if a != b:
                problems.append(f"track_record.csv row {i + 1} differs from the audited row (edited)")
                break
    manifest = sd / "outbox" / "latest_orders.json"
    if manifest.exists():
        problems += [f"latest orders: {p}" for p in verify_manifest(manifest, key)]
        lo = rep["last_orders"]
        try:
            m = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            m = {}
        if lo is None:
            problems.append("latest orders: not in the audit log")
        elif (m.get("seq"), m.get("targets_sha256")) != (lo.get("seq"), lo.get("targets_sha256")):
            problems.append("latest orders: differ from the last audited order batch")
    rep.update(problems=problems, ok=not problems, track_rows=len(rows))
    return rep

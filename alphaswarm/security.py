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
           "verify_state", "spec_digest", "MIN_KEY_CHARS", "secure_state_dir", "posture", "open_audit"]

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


def secure_state_dir(path, private: bool = True) -> Path:
    """Create the state directory; with ``private``, other users get no access and the group cannot write.

    The group keeps read access so that an OMS account in the same group can read the outbox.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    if private and os.name == "posix":
        try:
            st = p.stat()
            if st.st_uid == os.getuid():
                mode = st.st_mode & 0o777
                safe = mode & ~0o027  # no group write, nothing for others
                if safe != mode:
                    os.chmod(p, safe)
        except OSError as exc:  # e.g. a mount that does not support chmod: say so, carry on
            log.warning("cannot restrict permissions of %s: %s", p, exc)
    return p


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
        """Continue the chain from the last complete entry (reads only the end of the file)."""
        if not self.path.exists():
            return
        with open(self.path, "r+b") as fh:
            size = fh.seek(0, os.SEEK_END)
            if size == 0:
                return
            chunk, tail = 1 << 16, b""
            pos = size
            while pos > 0:  # read backwards until the tail holds a complete last line
                step = min(chunk, pos)
                pos -= step
                fh.seek(pos)
                tail = fh.read(step) + tail
                if tail.rstrip(b"\n").count(b"\n") >= 1 or pos == 0:
                    break
            if not tail.endswith(b"\n"):  # a crash mid-write left half a line: it was never a complete entry
                cut = tail.rfind(b"\n") + 1
                log.warning("audit log: removing an incomplete last entry (%d bytes) left by a crash", len(tail) - cut)
                fh.truncate(pos + cut)
                tail = tail[:cut]
        lines = tail.rstrip(b"\n").rsplit(b"\n", 1)
        if not lines[-1]:
            return
        entry = json.loads(lines[-1])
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


def _read_track(sd: Path) -> list[dict]:
    track = sd / "track_record.csv"
    if not track.exists():
        return []
    with open(track, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def open_audit(state_dir, key: bytes | None = None) -> AuditLog:
    """The book's audit log. A book that already has history when its log is created gets a baseline entry
    (row count and hash of the existing track record), so that history is checked too from then on."""
    sd = Path(state_dir)
    path = sd / "audit.log"
    new = not path.exists() or path.stat().st_size == 0
    audit = AuditLog(path, key)
    if new:
        rows = _read_track(sd)
        if rows:
            audit.append("baseline", {"track_rows": len(rows), "track_sha256": hashlib.sha256(canonical(rows)).hexdigest()})
    return audit


def verify_audit(path, key: bytes | None = None) -> dict:
    """Walk the chain. Returns ``{ok, entries, keyed, problems, pnl_rows, last_orders}``."""
    path = Path(path)
    out = {"ok": True, "entries": 0, "keyed": False, "unsigned_prefix": 0, "problems": [], "pnl_rows": [],
           "last_orders": None, "baseline": None}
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
            elif e.get("kind") == "baseline":
                if out["entries"] == 1 and out["baseline"] is None:
                    out["baseline"] = e["data"]
                else:
                    out["problems"].append(f"line {n}: a baseline may only be the first entry")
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
    rows = _read_track(sd)
    logged = rep["pnl_rows"]
    base = rep["baseline"] or {}
    n0 = int(base.get("track_rows", 0))
    if n0:  # rows written before the audit log existed: checked against the baseline snapshot
        if len(rows) < n0 or hashlib.sha256(canonical(rows[:n0])).hexdigest() != base.get("track_sha256"):
            problems.append(f"the {n0} track-record rows that predate the audit log were changed")
    if rows or logged:
        if len(rows) != n0 + len(logged):
            problems.append(f"track_record.csv has {len(rows)} rows, the audit log accounts for {n0 + len(logged)}")
        for i, (a, b) in enumerate(zip(rows[n0:], logged)):
            if a != b:
                problems.append(f"track_record.csv row {n0 + i + 1} differs from the audited row (edited)")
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
    rep.update(problems=problems, ok=not problems, track_rows=len(rows), baseline_rows=n0)
    return rep


# =============================================================================
# posture check
# =============================================================================


def posture(state_dir, cfg, config_path=None) -> list[tuple[str, str]]:
    """Security findings for a deployment: ``[(level, message)]`` with level ``FAIL`` / ``WARN`` / ``OK`` / ``INFO``."""
    import re
    import stat as st

    out: list[tuple[str, str]] = []
    sd = Path(state_dir)

    def add(level, msg):
        out.append((level, msg))

    # who runs it
    if os.name == "posix" and os.geteuid() == 0:
        add("WARN", "running as root: run the engine as an unprivileged user (the container image does)")
    # state directory
    if sd.exists() and os.name == "posix":
        mode = sd.stat().st_mode
        if mode & st.S_IWOTH:
            add("FAIL", f"{sd} is writable by every user: anyone could drop a KILL file or change orders")
        elif mode & st.S_IWGRP:
            add("WARN", f"{sd} is writable by its group (security.private_state removes this)")
        if mode & st.S_IROTH:
            add("WARN", f"{sd} is readable by every user: positions and P&L are visible")
        if not mode & (st.S_IWOTH | st.S_IWGRP | st.S_IROTH):
            add("OK", f"{sd}: no access for other users")
    elif not sd.exists():
        add("INFO", f"{sd} does not exist yet")
    # signing key and audit log
    try:
        key = load_key(cfg.security)
    except ValueError as exc:
        key = None
        add("FAIL", str(exc))
    else:
        if key is None:
            add("WARN", f"no signing key (${cfg.security.signing_key_env}): orders are not signed and the audit "
                        "log is only hash-chained; make one with: alphaswarm keygen")
        else:
            add("OK", "signing key present: orders and the audit log are signed")
    if not cfg.security.audit_log:
        add("WARN", "security.audit_log is off: no tamper-evident record")
    elif (sd / "audit.log").exists():
        rep = verify_state(sd, key)
        if rep["ok"]:
            add("OK", f"audit log intact ({rep['entries']} entries), track record and latest orders match it")
        else:
            add("FAIL", "integrity: " + "; ".join(rep["problems"][:3]))
    elif (sd / "track_record.csv").exists():
        add("WARN", "trading history without an audit log (written by an older version): history so far is "
                    "not tamper-evident; new entries will be")
    # secrets in files
    if cfg.alerts.webhook_url:
        add("WARN", "alerts.webhook_url is written in the config file: it is a secret, use alerts.webhook_url_env")
    if config_path and Path(config_path).exists() and os.name == "posix":
        text = Path(config_path).read_text(encoding="utf-8", errors="replace")
        if re.search(r"hooks\.slack\.com|webhook\.office\.com|discord(app)?\.com/api/webhooks", text):
            add("WARN", f"{config_path} contains a webhook URL")
        if Path(config_path).stat().st_mode & st.S_IWOTH:
            add("FAIL", f"{config_path} is writable by every user")
    for p in (sd / "config.json",):
        if p.exists() and cfg.alerts.webhook_url and os.name == "posix" and p.stat().st_mode & st.S_IROTH:
            add("WARN", f"{p} holds the webhook URL and is readable by every user")
    # controls
    from .pretrade import kill_status, limits_enabled

    if kill_status(sd):
        add("INFO", "kill switch is ON")
    if not limits_enabled(cfg.limits):
        add("INFO", "no hard pre-trade limits set ([limits]): consider max_weight, max_gross and max_participation")
    else:
        add("OK", "hard pre-trade limits set")
    if not cfg.security.private_state:
        add("WARN", "security.private_state is off")
    # dependencies
    try:
        import pyarrow

        v = tuple(int(re.match(r"\d*", x).group() or 0) for x in pyarrow.__version__.split(".")[:3])
        if v < (14, 0, 1):
            add("FAIL", f"pyarrow {pyarrow.__version__} is open to CVE-2023-47248: upgrade to >= 14.0.1")
    except ImportError:
        pass
    return out

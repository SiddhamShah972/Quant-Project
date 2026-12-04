# Security

AlphaSwarm decides positions and writes orders, so a compromise could move money. This page covers what is protected, how, and what you have to do yourself.

## What is protected, and how

| Threat | Control |
|---|---|
| Someone alters orders between the engine and your OMS (outbox folder, Cloud Storage bucket, transfer) | **Signed orders.** Each `latest_orders.json` carries the SHA-256 of its targets file, a sequence number and, with a signing key, an HMAC-SHA256 signature. Your OMS verifies before it trades (see below). |
| Old orders replayed to the OMS | The sequence number increases with every batch; the OMS refuses one that is not newer than the last it executed. |
| The paper track record or history edited after the fact | **Audit log.** `audit.log` chains every order batch, P&L row, deployment (with the full portfolio spec) and event by hash; with a key, each link is an HMAC. `alphaswarm verify --state DIR` detects an edited, deleted, inserted or re-ordered entry, a track record that differs from the audited rows, and a log rewritten without the key. |
| A runaway model or bad data sends huge orders | Hard pre-trade limits (`[limits]`) and the kill switch (`alphaswarm halt`), checked on every batch. See the README. |
| Someone reads positions and P&L from the dashboard | Access token per start (HttpOnly, SameSite=Strict session cookie; Bearer header for scripts), localhost by default, `--no-token` refused off loopback, optional TLS. |
| A web page attacks the localhost dashboard (DNS rebinding, framing, script injection) | Host-header allowlist, Content-Security-Policy pinned to the page script's hash, no third-party requests, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, `no-store`. Every value from data files is escaped; snapshots embed data so no string can end the script block. |
| Hostile data files (a compromised vendor feed, a shared inbox) | Ticker names with control characters, separators, quotes or a leading `= + - @` are dropped at load, so order files cannot carry spreadsheet formulas. Column names become plain identifiers. Inbox symlinks and oversized files are rejected unread. Unparseable files are quarantined. Text in numeric columns becomes missing values. Bars can only update tickers already known. Parquet reading refuses pyarrow versions open to CVE-2023-47248. |
| Expressions from outside the search (the LLM agent, the CLI) | Parsed by AlphaSwarm's own grammar: there is no `eval`, no `exec` and no pickle of external data. Length, nesting and size are bounded, and units and degeneracy are checked before any computation. |
| Secrets leak | The webhook URL and signing key come from environment variables (Secret Manager on Google Cloud), never the state directory or instance metadata. The webhook URL is never logged, and plain `http` webhooks are refused except to localhost. |
| Other users on the machine read or tamper with the state | `security.private_state` (on by default) removes all access for other users and group write access from the state directory. JSON state is written atomically with owner-only permissions. One process per book, enforced by a lock. |
| A compromised process inside the container | The container runs as an unprivileged user. On Google Cloud it also runs with a read-only root filesystem, all Linux capabilities dropped, `no-new-privileges` and a process limit. |

`alphaswarm security-check --state DIR` reports on most of this for a given deployment.

## Keys

```bash
alphaswarm keygen                      # prints a 256-bit key
export ALPHASWARM_SIGNING_KEY=<key>    # the engine signs orders and the audit log
alphaswarm verify --state runs/live    # chain, track record and latest orders
```

* Give the same key to your OMS, through its own secret store.
* Set `security.require_signing = true` to make an engine refuse to start without a key. A key shorter than 32 characters is always refused.
* On Google Cloud, store the key in Secret Manager and deploy with `SIGNING_SECRET=<secret name>`. The VM is granted read access to that one secret. It reads the key at boot into a root-only file, and keeps the engine stopped if the key cannot be read.
* Adding a key to an existing book is fine. Entries written before the key existed stay hash-chained and are protected by the first signed entry after them. A log may never go back from signed to unsigned.
* Rotating the key: stop the engine, start a new state directory or accept that `verify` needs the old key for older entries. A key change inside one log shows up as a signature mismatch at the point of change.

## Verifying orders in your OMS

With AlphaSwarm installed:

```python
from alphaswarm.security import verify_manifest

problems = verify_manifest("outbox/latest_orders.json", key=KEY_BYTES, min_seq=last_executed_seq)
if problems:
    raise RuntimeError(problems)   # do not trade; alert someone
```

Without it (standard library only):

```python
import hashlib, hmac, json, pathlib

def verify(manifest_path, key: bytes, min_seq: int) -> dict:
    """Return the manifest if the orders are authentic and new; raise ValueError otherwise."""
    p = pathlib.Path(manifest_path)
    m = json.loads(p.read_text())
    if pathlib.Path(m["targets_file"]).name != m["targets_file"]:
        raise ValueError("targets file must sit next to the manifest")
    targets = (p.parent / m["targets_file"]).read_bytes()
    if not hmac.compare_digest(hashlib.sha256(targets).hexdigest(), m["targets_sha256"]):
        raise ValueError("targets changed")
    body = {k: v for k, v in m.items() if k != "signature"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    if not hmac.compare_digest(hmac.new(key, canon, hashlib.sha256).hexdigest(), m.get("signature", "")):
        raise ValueError("bad signature")
    if m["seq"] <= min_seq:
        raise ValueError("replayed orders")
    return m
```

If the targets hash does not match, the engine may simply have written a new batch between your two reads. Read both files again before treating it as tampering.

## What you are responsible for

* **Access to the machine and the state directory.** Anyone who can run commands as the engine's user can stop it, halt it or change its configuration. Signing and the audit log make tampering detectable; they cannot stop someone who also holds the key.
* **Key custody.** Keep the signing key out of the repository, the state directory and shell history.
* **Data provenance.** AlphaSwarm sanitises the format of incoming data, not its truth. A feed that lies about prices will be traded on, within your limits.
* **Dependencies.** Keep the image rebuilt and updated: `pip install -U` and a rebuild pick up security fixes in numpy, pandas, numba and pyarrow.
* **The dashboard on a network.** Prefer an SSH tunnel. If you expose it, use `--tls-cert/--tls-key`, keep the token secret, and use `--allow-host` with the name you reach it by.

## Reporting a vulnerability

Please report security problems privately, through a GitHub security advisory on this repository, rather than in a public issue.

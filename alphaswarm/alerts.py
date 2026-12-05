"""Alerts: tell a person when the unattended system does something that matters.

Every engine event goes through one place (the real-time engine's ``_event``, the
autopilot's ``PipelineContext.event``). Events of the kinds listed in
``[alerts].events`` are:

* appended to ``alerts.jsonl`` in the state directory (always; a full history
  that other tools can tail), and
* posted as JSON to a webhook, if one is configured. The body has a ``text``
  field, which Slack, Microsoft Teams (workflows), Mattermost and most chat tools
  display as is, plus the structured event.

Delivery never touches the decision path: posts go through a bounded queue to a
background thread, with a timeout and retries, and a failure is logged, never
raised. Bursts of one kind are rate limited; the next alert says how many were
suppressed. The webhook URL is a secret: give it through the environment
variable named by ``webhook_url_env`` rather than in a config file. Plain http is
accepted for loopback addresses only.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import queue
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .config import AlertsConfig

log = logging.getLogger("alphaswarm.alerts")

__all__ = ["Alerter", "format_text", "resolve_webhook"]

_SKIP = {"bar", "ts", "cycle", "date", "kind"}


def resolve_webhook(cfg: AlertsConfig) -> str:
    """The webhook URL to use, or ``""``. Raises ``ValueError`` for an unsafe URL."""
    url = (cfg.webhook_url or os.environ.get(cfg.webhook_url_env or "", "")).strip()
    if not url:
        return ""
    u = urllib.parse.urlparse(url)
    if u.scheme == "https" and u.hostname:
        return url
    if u.scheme == "http" and u.hostname:
        try:
            loopback = ipaddress.ip_address(u.hostname).is_loopback
        except ValueError:
            loopback = u.hostname == "localhost"
        if loopback:
            return url
    raise ValueError("alerts webhook must be an https:// URL (plain http only for localhost)")


def format_text(source: str, kind: str, event: dict, suppressed: int = 0) -> str:
    when = event.get("ts") or event.get("date") or ""
    parts = []
    for k, v in event.items():
        if hasattr(v, "item") and not isinstance(v, (str, bytes)):  # numpy scalar -> plain Python value
            try:
                v = v.item()
            except (ValueError, TypeError):
                v = str(v)
        if k in _SKIP or v is None or (isinstance(v, (str, list, tuple, dict)) and len(v) == 0):
            continue
        if isinstance(v, float):
            v = f"{v:.4g}"
        elif isinstance(v, (list, dict)):
            v = json.dumps(v, default=str)
        parts.append(f"{k}={v}")
    detail = ", ".join(parts)
    if len(detail) > 400:
        detail = detail[:397] + "..."
    text = f"AlphaSwarm [{source}] {kind}" + (f" at {when}" if when else "") + (f": {detail}" if detail else "")
    if suppressed:
        text += f" ({suppressed} earlier {kind} alert(s) suppressed by the rate limit)"
    return text


class Alerter:
    def __init__(self, cfg: AlertsConfig, state_dir, source: str, clock=time.monotonic):
        self.cfg = cfg
        self.source = source
        self.path = Path(state_dir) / "alerts.jsonl"
        self.kinds = set(cfg.events)
        self.clock = clock
        self._last: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}
        self.sent = 0
        self.failed = 0
        try:
            self.url = resolve_webhook(cfg)
        except ValueError as exc:  # a bad alert setting must not stop trading: log it, keep the local log
            log.error("%s; webhook alerts are off", exc)
            self.url = ""
        self._q: queue.Queue | None = None
        self._worker: threading.Thread | None = None
        if self.url:
            self._q = queue.Queue(maxsize=200)
            self._worker = threading.Thread(target=self._run, args=(self._q,), name="alphaswarm-alerts", daemon=True)
            self._worker.start()

    # ---- producer side (called from the engines) --------------------------
    def notify(self, kind: str, event: dict, force: bool = False) -> bool:
        """Record and send an alert for ``kind`` if it is one of the configured kinds. Never raises."""
        if not force and kind not in self.kinds:
            return False
        try:
            now = self.clock()
            last = self._last.get(kind)
            if not force and last is not None and now - last < self.cfg.min_interval_seconds:
                self._suppressed[kind] = self._suppressed.get(kind, 0) + 1
                return False
            self._last[kind] = now
            suppressed = self._suppressed.pop(kind, 0)
            text = format_text(self.source, kind, event, suppressed)
            body = {"text": text, "source": self.source, "kind": kind, "event": event, "suppressed": suppressed,
                    "sent_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, default=str) + "\n")
            if self._q is not None:
                try:
                    self._q.put_nowait(body)
                except queue.Full:
                    log.warning("alert queue full: dropping %s alert", kind)
            return True
        except Exception:  # alerts are best effort; trading continues whatever happens here
            log.exception("could not record %s alert", kind)
            return False

    # ---- delivery (background thread) ---------------------------------------
    def _post(self, body: dict) -> None:
        data = json.dumps(body, default=str).encode()
        req = urllib.request.Request(self.url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": "alphaswarm-alerts"})
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as resp:
            resp.read(1024)

    def _run(self, q: queue.Queue) -> None:  # its own reference: close() may drop self._q while it still runs
        while True:
            body = q.get()
            if body is None:
                q.task_done()
                return
            for attempt in range(self.cfg.retries + 1):
                try:
                    self._post(body)
                    self.sent += 1
                    break
                except Exception as exc:  # never log the URL: it is a secret
                    if attempt == self.cfg.retries:
                        self.failed += 1
                        log.warning("alert %s not delivered after %d attempt(s): %s", body["kind"], attempt + 1,
                                    type(exc).__name__)
                    else:
                        time.sleep(min(2.0 ** attempt, 8.0))
            q.task_done()

    def close(self, timeout: float = 5.0) -> None:
        """Deliver what is queued (up to ``timeout`` seconds), then stop the worker."""
        if self._q is None or self._worker is None:
            return
        try:
            self._q.put(None, timeout=timeout)
        except queue.Full:
            return
        self._worker.join(timeout)
        self._q = None
        self._worker = None

"""File operations that survive Windows file locking.

On Windows a file cannot be replaced or moved while another process has it open,
even for a moment: the dashboard reading the state, an OMS reading the orders,
Windows Defender or the search indexer scanning a file just written. The call
fails with ``PermissionError`` (WinError 5/32). These locks last milliseconds,
so the operation is retried with a short backoff before giving up. Elsewhere
(Linux, macOS) a replace never conflicts with readers, so nothing is retried.

Flushing to disk (``fsync``) is what makes a write survive a power cut, and it is
slow: ~1 ms on Linux, often 10-30 ms on a Windows laptop. Files rewritten every
bar are therefore synced at most every few seconds (``SyncThrottle``), and the
order files are synced right after the decision instead of inside it
(``BackgroundSync``). An atomic replace already guarantees that a reader never sees
a half-written file; the sync only matters if the machine itself goes down.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import logging
import time

log = logging.getLogger("alphaswarm.fsutil")

__all__ = ["replace", "move", "safe_filename", "fsync_path", "SyncThrottle", "BackgroundSync"]

_WINDOWS = os.name == "nt"
TIMEOUT = 2.0  # seconds of retrying before the error is raised


def _retry(fn, *args):
    if not _WINDOWS:
        return fn(*args)
    delay, deadline = 0.002, time.monotonic() + TIMEOUT
    while True:
        try:
            return fn(*args)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.1)


def replace(src, dst) -> None:
    """``os.replace`` that waits out a reader briefly holding ``dst`` open on Windows."""
    _retry(os.replace, src, dst)


def move(src, dst) -> None:
    """``shutil.move`` that waits out a writer briefly holding ``src`` open on Windows."""
    _retry(shutil.move, str(src), str(dst))


def safe_filename(text: str) -> str:
    """A string usable in a file name on every system (timestamps contain ':' which Windows forbids)."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", str(text))


def fsync_path(path) -> bool:
    """Flush a file that was already written and closed to disk. False (logged) if it could not be."""
    try:
        # Windows flushes only through a handle with write access; "r+b" neither truncates nor moves data
        with open(path, "r+b" if _WINDOWS else "rb") as fh:
            os.fsync(fh.fileno())
        return True
    except OSError as exc:
        log.debug("could not sync %s to disk: %s", path, exc)
        return False


class SyncThrottle:
    """Says when a frequently rewritten file is due a flush to disk: at most once every ``seconds``."""

    def __init__(self, seconds: float = 2.0):
        self.seconds = float(seconds)
        self._last = float("-inf")

    def due(self) -> bool:
        now = time.monotonic()
        if now - self._last >= self.seconds:
            self._last = now
            return True
        return False


class BackgroundSync:
    """Flushes files to disk on a worker thread, so the caller never waits for the disk.

    Paths submitted while a flush is pending are coalesced: a file rewritten every
    bar is flushed as often as the disk allows, never queued without bound.
    ``close`` waits for the pending flushes.
    """

    def __init__(self):
        self._pending: dict[str, None] = {}  # ordered set
        self._cv = threading.Condition()
        self._busy = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="alphaswarm-fsync", daemon=True)
        self._thread.start()

    def submit(self, *paths) -> None:
        with self._cv:
            for p in paths:
                self._pending[str(p)] = None
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._pending and not self._closed:
                    self._cv.wait()
                if not self._pending:
                    return
                batch = list(self._pending)
                self._pending.clear()
                self._busy = True
            for p in batch:
                fsync_path(p)
            with self._cv:
                self._busy = False
                self._cv.notify_all()

    def flush(self, timeout: float = 10.0) -> None:
        """Wait until everything submitted so far is on disk."""
        with self._cv:
            self._cv.wait_for(lambda: not self._pending and not self._busy, timeout=timeout)

    def close(self, timeout: float = 10.0) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout)

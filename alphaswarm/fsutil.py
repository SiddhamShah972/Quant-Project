"""File operations that survive Windows file locking.

On Windows a file cannot be replaced or moved while another process has it open,
even for a moment: the dashboard reading the state, an OMS reading the orders,
Windows Defender or the search indexer scanning a file just written. The call
fails with ``PermissionError`` (WinError 5/32). These locks last milliseconds,
so the operation is retried with a short backoff before giving up. Elsewhere
(Linux, macOS) a replace never conflicts with readers, so nothing is retried.
"""

from __future__ import annotations

import os
import re
import shutil
import time

__all__ = ["replace", "move", "safe_filename"]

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

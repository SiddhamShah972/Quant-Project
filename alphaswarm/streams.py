"""Bar streams feeding the real-time engine.

A bar is one timestamped cross-section: for every ticker the latest open,
high, low, close, volume (and any other fields). Sources:

``ReplayStream``     replay history bar by bar (optionally paced in real time)
``DirectoryStream``  watch an inbox folder; any process (a vendor download, a
                     broker websocket bridge, a cron job) drops one CSV/Parquet
                     file per bar and the engine reacts within ``poll_seconds``
``QueueStream``      push bars from Python, e.g. inside a websocket callback
"""

from __future__ import annotations

import logging
import queue
import shutil
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .data.panel import MarketPanel

__all__ = ["ReplayStream", "DirectoryStream", "QueueStream"]

log = logging.getLogger("alphaswarm.streams")


class ReplayStream:
    def __init__(self, panel: MarketPanel, start: int, speed: float = 0.0, stop: int | None = None):
        self.panel, self.start, self.speed = panel, int(start), float(speed)
        self.stop = panel.T if stop is None else min(int(stop), panel.T)

    def __iter__(self) -> Iterator[tuple[np.datetime64, dict]]:
        fields = [k for k in self.panel.fields if k != "returns"]
        next_t = time.perf_counter()
        for t in range(self.start, self.stop):
            if self.speed > 0:
                next_t += 1.0 / self.speed
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            yield self.panel.dates[t], {k: self.panel.fields[k][t] for k in fields}


class _Reject(Exception):
    """A bar file that must be rejected without retrying."""


class DirectoryStream:
    """One file per bar in ``inbox`` (``*.csv`` / ``*.parquet``), processed in name order.

    Columns: ``ticker`` plus fields (``close`` required); the timestamp comes from
    a ``timestamp``/``date`` column or, failing that, the file name stem. Processed
    files move to ``inbox/processed``. A file named ``STOP`` ends the stream.

    A file that still cannot be read after ``settle_seconds`` (so it is not just
    half-written) moves to ``inbox/rejected`` and the stream carries on: one bad
    file never blocks the bars behind it or crashes the engine. If no bar arrives
    for ``stale_after`` seconds the stream reports ``feed_stale`` (once), and
    ``feed_resumed`` when bars come back. Reports go to ``on_status(kind, **info)``;
    the real-time engine connects it to its event log and alerts.

    Inbox files are untrusted input: symbolic links and files over ``max_file_mb``
    are rejected without being read, and bars can only update tickers already in
    the history (others are ignored).
    """

    def __init__(self, inbox: str | Path, poll_seconds: float = 0.2, idle_timeout: float | None = None,
                 stale_after: float | None = None, settle_seconds: float = 5.0,
                 on_status: Callable[..., None] | None = None, max_file_mb: float = 64.0):
        self.inbox = Path(inbox)
        self.inbox.mkdir(parents=True, exist_ok=True)
        (self.inbox / "processed").mkdir(exist_ok=True)
        self.poll, self.idle_timeout = poll_seconds, idle_timeout
        self.stale_after = stale_after if stale_after and stale_after > 0 else None
        self.settle = settle_seconds
        self.on_status = on_status
        self.max_bytes = int(max_file_mb * 1024 * 1024)
        self._failing: dict[str, float] = {}

    def _files(self):
        out = []
        for p in self.inbox.iterdir():
            if p.suffix.lower() not in (".csv", ".parquet"):
                continue
            if p.is_symlink():  # could point anywhere on the machine: never follow it
                self._reject(p, "symbolic links are not accepted")
            elif p.is_file():
                out.append(p)
        return sorted(out)

    def _status(self, kind: str, **info) -> None:
        log.warning("%s %s", kind, info)
        if self.on_status is not None:
            try:
                self.on_status(kind, **info)
            except Exception:  # reporting must never stop the feed
                log.exception("on_status callback failed for %s", kind)

    def _read(self, f: Path):
        import pandas as pd

        from .data.loaders import read_parquet

        size = f.stat().st_size
        if size > self.max_bytes:
            raise _Reject(f"{size / 2**20:.1f} MB is over the {self.max_bytes / 2**20:g} MB limit")
        df = read_parquet(f) if f.suffix.lower() == ".parquet" else pd.read_csv(f)
        df.columns = [str(c).strip().lower() for c in df.columns]
        missing = [c for c in ("ticker", "close") if c not in df.columns]
        if missing:
            raise ValueError(f"missing column(s) {missing}")
        if df.empty:
            raise ValueError("no rows")
        ts_col = next((c for c in ("timestamp", "datetime", "date") if c in df.columns), None)
        ts = pd.to_datetime(df[ts_col].iloc[0]) if ts_col else pd.to_datetime(f.stem.replace("_", " "))
        if pd.isna(ts):
            raise ValueError("no timestamp")
        return np.datetime64(ts.to_datetime64()), df

    def _reject(self, f: Path, why: str) -> None:
        dest = self.inbox / "rejected"
        dest.mkdir(exist_ok=True)
        shutil.move(str(f), dest / f.name)
        self._status("bar_rejected", file=f.name, error=why[:300])

    def __iter__(self):
        idle_since = time.monotonic()
        stale = False
        while True:
            if (self.inbox / "STOP").exists():
                return
            files = self._files()
            if not files:
                now = time.monotonic()
                if self.idle_timeout is not None and now - idle_since > self.idle_timeout:
                    return
                if self.stale_after and not stale and now - idle_since > self.stale_after:
                    stale = True
                    self._status("feed_stale", seconds=round(now - idle_since, 1))
                time.sleep(self.poll)
                continue
            for f in files:
                try:
                    ts, df = self._read(f)
                except _Reject as exc:  # final: no point waiting for it to settle
                    self._failing.pop(f.name, None)
                    self._reject(f, str(exc))
                    continue
                except Exception as exc:
                    first = self._failing.setdefault(f.name, time.monotonic())
                    if time.monotonic() - first >= self.settle:  # not a half-written file: quarantine it
                        self._failing.pop(f.name, None)
                        self._reject(f, f"{type(exc).__name__}: {exc}")
                        continue
                    time.sleep(self.poll)  # maybe still being written: try again next poll
                    break
                self._failing.pop(f.name, None)
                shutil.move(str(f), self.inbox / "processed" / f.name)
                now = time.monotonic()
                if stale:
                    self._status("feed_resumed", seconds=round(now - idle_since, 1))
                    stale = False
                idle_since = now
                yield ts, df


class QueueStream:
    """Thread-safe push source: ``stream.push(ts, bar)``; ``stream.close()`` ends it."""

    _END = object()

    def __init__(self, maxsize: int = 10_000):
        self.q: queue.Queue = queue.Queue(maxsize)

    def push(self, ts, bar) -> None:
        self.q.put((np.datetime64(ts), bar))

    def close(self) -> None:
        self.q.put(self._END)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is self._END:
                return
            yield item

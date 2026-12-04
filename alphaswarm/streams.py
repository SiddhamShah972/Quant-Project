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

import queue
import shutil
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from .data.panel import MarketPanel

__all__ = ["ReplayStream", "DirectoryStream", "QueueStream"]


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


class DirectoryStream:
    """One file per bar in ``inbox`` (``*.csv`` / ``*.parquet``), processed in name order.

    Columns: ``ticker`` plus fields (``close`` required); the timestamp comes from
    a ``timestamp``/``date`` column or, failing that, the file name stem. Processed
    files move to ``inbox/processed``. A file named ``STOP`` ends the stream.
    """

    def __init__(self, inbox: str | Path, poll_seconds: float = 0.2, idle_timeout: float | None = None):
        self.inbox = Path(inbox)
        self.inbox.mkdir(parents=True, exist_ok=True)
        (self.inbox / "processed").mkdir(exist_ok=True)
        self.poll, self.idle_timeout = poll_seconds, idle_timeout

    def _files(self):
        return sorted(p for p in self.inbox.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".parquet"))

    def __iter__(self):
        import pandas as pd

        idle_since = time.monotonic()
        while True:
            if (self.inbox / "STOP").exists():
                return
            files = self._files()
            if not files:
                if self.idle_timeout is not None and time.monotonic() - idle_since > self.idle_timeout:
                    return
                time.sleep(self.poll)
                continue
            for f in files:
                try:
                    df = pd.read_parquet(f) if f.suffix.lower() == ".parquet" else pd.read_csv(f)
                except Exception:  # partially written file: try again next poll
                    time.sleep(self.poll)
                    break
                df.columns = [str(c).strip().lower() for c in df.columns]
                ts_col = next((c for c in ("timestamp", "datetime", "date") if c in df.columns), None)
                ts = pd.to_datetime(df[ts_col].iloc[0]) if ts_col else pd.to_datetime(f.stem.replace("_", " "))
                shutil.move(str(f), self.inbox / "processed" / f.name)
                idle_since = time.monotonic()
                yield np.datetime64(ts.to_datetime64()), df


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

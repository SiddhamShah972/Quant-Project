"""Memoised expression evaluation.

Genetic search re-uses sub-expressions constantly (``ts_mean(close, 20)`` shows
up in hundreds of candidates), so every intermediate result is cached by its
canonical string under a byte budget (LRU). Cached arrays are marked read-only
so no consumer can corrupt them.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .nodes import Node
from .ops import OPS, EvalContext

__all__ = ["Evaluator"]


class Evaluator:
    def __init__(
        self,
        fields: dict[str, np.ndarray],
        ctx: EvalContext,
        cache_bytes: int = 768 * 2**20,
    ) -> None:
        self.fields = {}
        for k, v in fields.items():
            a = np.asarray(v, dtype=np.float64)
            a.flags.writeable = False
            self.fields[k] = a
        self.ctx = ctx
        self.cache_bytes = int(cache_bytes)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    @property
    def shape(self) -> tuple[int, int]:
        return next(iter(self.fields.values())).shape

    def evaluate(self, node: Node) -> np.ndarray:
        if node.is_leaf:
            try:
                return self.fields[node.op]
            except KeyError:
                raise KeyError(f"field {node.op!r} not in panel (have {sorted(self.fields)})") from None
        key = str(node)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.hits += 1
            return hit
        self.misses += 1
        spec = OPS[node.op]
        args = [self.evaluate(c) for c in node.children]
        if spec.has_window:
            out = spec.fn(self.ctx, *args, node.window)
        else:
            out = spec.fn(self.ctx, *args)
        out = np.asarray(out, dtype=np.float64)
        if out.shape != self.shape:
            raise RuntimeError(f"operator {node.op} returned shape {out.shape}, expected {self.shape}")
        out.flags.writeable = False
        self._store(key, out)
        return out

    def _store(self, key: str, arr: np.ndarray) -> None:
        nbytes = arr.nbytes
        if nbytes > self.cache_bytes:
            return
        self._cache[key] = arr
        self._bytes += nbytes
        while self._bytes > self.cache_bytes and self._cache:
            _, old = self._cache.popitem(last=False)
            self._bytes -= old.nbytes

    def cache_info(self) -> dict:
        total = self.hits + self.misses
        return {
            "entries": len(self._cache),
            "megabytes": round(self._bytes / 2**20, 1),
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }

    def clear(self) -> None:
        self._cache.clear()
        self._bytes = 0

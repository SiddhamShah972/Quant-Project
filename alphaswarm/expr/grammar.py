"""Stochastic grammar used by the research agent to propose new hypotheses.

The grammar carries *learnable priors* over operators, fields and windows. The
research agent updates those priors from evaluation results and critic
feedback, so what it proposes drifts toward structures that survive
out-of-sample testing (an estimation-of-distribution style of self-improvement).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .nodes import Node, canonical, is_cross_section_safe, is_degenerate
from .ops import OPS

__all__ = ["Grammar", "GrammarLimits", "MUTATION_OPERATORS", "is_market_field"]

PRIOR_MIN, PRIOR_MAX = 0.1, 8.0


def is_market_field(name: str) -> bool:
    """Market-wide context fields (``mkt_*``) are identical across stocks on a given day.

    Cross-sectional operators (``cs_rank``, ``cs_zscore``, ``cs_demean``) produce constants/NaN on
    them, additive terms cancel under demeaning, and positive multipliers cancel under daily weight
    normalisation. They are therefore excluded from cross-sectional factor search and kept in
    :class:`MarketPanel` as regime inputs for the later ML ranker.
    """
    return name.startswith("mkt_")

MUTATION_OPERATORS = (
    "random",
    "point",
    "subtree",
    "window",
    "crossover",
    "hoist",
    "wrap_smooth",
    "wrap_normalise",
    "combine",
)


@dataclass
class GrammarLimits:
    max_depth: int = 5
    max_size: int = 15
    windows: tuple[int, ...] = (3, 5, 10, 20, 40, 60)


@dataclass
class Grammar:
    field_units: dict[str, str]
    limits: GrammarLimits = field(default_factory=GrammarLimits)
    has_groups: bool = False
    op_weights: dict[str, float] = field(default_factory=dict)
    field_weights: dict[str, float] = field(default_factory=dict)
    window_weights: dict[int, float] = field(default_factory=dict)
    temperature: float = 1.0  # >1 flattens the learned priors (used for random immigrants)

    def __post_init__(self) -> None:
        for name in OPS:
            if name == "grp_demean" and not self.has_groups:
                continue
            self.op_weights.setdefault(name, 1.0)
        if not self.has_groups:
            self.op_weights.pop("grp_demean", None)
        # neg is redundant at search time (sign is learned) except inside arithmetic
        self.op_weights["neg"] = min(self.op_weights.get("neg", 0.2), 0.2)
        searchable = [f for f in self.field_units if not is_market_field(f)]
        for f in searchable:
            self.field_weights.setdefault(f, 1.0)
        for f in list(self.field_weights):
            if f not in self.field_units or is_market_field(f):
                del self.field_weights[f]
        for w in self.limits.windows:
            self.window_weights.setdefault(int(w), 1.0)
        self.window_weights = {int(k): v for k, v in self.window_weights.items() if int(k) in self.limits.windows}

    # ------------------------------------------------------------------
    # validity
    # ------------------------------------------------------------------
    def is_valid(self, node: Node) -> bool:
        if node.depth() > self.limits.max_depth or node.size() > self.limits.max_size:
            return False
        if not is_cross_section_safe(node, self.field_units):
            return False
        if is_degenerate(node):
            return False
        return True

    def finalize(self, node: Node | None) -> Node | None:
        if node is None:
            return None
        node = canonical(node)
        if node.is_leaf and node.op not in self.field_units:
            return None
        return node if self.is_valid(node) else None

    # ------------------------------------------------------------------
    # sampling primitives
    # ------------------------------------------------------------------
    def _choice(self, rng: np.random.Generator, weights: dict):
        keys = list(weights)
        p = np.array([max(weights[k], 1e-6) for k in keys], dtype=float) ** (1.0 / self.temperature)
        p /= p.sum()
        return keys[int(rng.choice(len(keys), p=p))]

    def sample_window(self, rng) -> int:
        return int(self._choice(rng, self.window_weights))

    def sample_field(self, rng) -> Node:
        return Node(self._choice(rng, self.field_weights))

    def sample_op(self, rng, arity: int | None = None, has_window: bool | None = None, kind: str | None = None) -> str:
        cand = {
            k: v
            for k, v in self.op_weights.items()
            if (arity is None or OPS[k].arity == arity)
            and (has_window is None or OPS[k].has_window == has_window)
            and (kind is None or OPS[k].kind == kind)
        }
        return self._choice(rng, cand)

    def _unit_weights(self, allowed: set[str] | frozenset[str] | None = None) -> dict[str, float]:
        totals: dict[str, float] = {}
        for f, w in self.field_weights.items():
            u = self.field_units[f]
            if allowed is None or u in allowed:
                totals[u] = totals.get(u, 0.0) + max(w, 1e-6)
        return totals

    def random_tree(self, rng, max_depth: int | None = None) -> Node:
        max_depth = max_depth or self.limits.max_depth
        unit_totals = self._unit_weights()
        cs_units = {"dimensionless": sum(w for u, w in unit_totals.items() if u != "value") or 1.0}
        if "value" in unit_totals:
            cs_units["value"] = unit_totals["value"]

        _SAME_OPS = {
            "add", "sub", "mul", "div", "neg", "abs",
            "ts_delay", "ts_delta", "ts_sum", "ts_mean", "ts_decay", "ts_std", "ts_min", "ts_max",
        }
        _VALUE_OPS = _SAME_OPS | {"cs_demean", "grp_demean"}

        def fields_for(unit: str) -> dict[str, float]:
            return {f: w for f, w in self.field_weights.items() if self.field_units[f] == unit}

        def sample_op_for(unit: str, depth: int) -> str:
            if unit == "dimensionless":
                if depth <= 2 and not fields_for("dimensionless"):
                    allowed = {"div", "ts_rank", "ts_zscore", "ts_corr"}
                    if "value" in unit_totals:
                        allowed |= {"cs_rank", "cs_zscore", "sign", "slog"}
                    cand = {k: v for k, v in self.op_weights.items() if k in allowed}
                else:
                    cand = self.op_weights
            elif unit == "value":
                cand = {k: v for k, v in self.op_weights.items() if k in _VALUE_OPS}
            else:
                cand = {k: v for k, v in self.op_weights.items() if k in _SAME_OPS}
            return self._choice(rng, cand or self.op_weights)

        def child_units(op: str, unit: str) -> tuple[str, ...]:
            if op in ("ts_rank", "ts_zscore"):
                return (self._choice(rng, unit_totals),)
            if op == "ts_corr":
                return (self._choice(rng, unit_totals), self._choice(rng, unit_totals))
            if op in ("cs_rank", "cs_zscore", "sign", "slog"):
                return (self._choice(rng, cs_units),)
            if op == "div":
                if unit == "dimensionless":
                    u = self._choice(rng, unit_totals)
                    return (u, u)
                return (unit, "dimensionless")
            if op == "mul":
                if unit == "dimensionless":
                    return ("dimensionless", "dimensionless")
                return (unit, "dimensionless") if rng.random() < 0.5 else ("dimensionless", unit)
            return (unit,) * OPS[op].arity

        def grow(depth: int, unit: str) -> Node:
            p_leaf = 0.0 if depth == max_depth else min(0.9, 0.35 + 0.12 * (max_depth - depth))
            f_cand = fields_for(unit)
            if f_cand and (depth <= 1 or (depth < max_depth and rng.random() < p_leaf)):
                return Node(self._choice(rng, f_cand))
            if depth <= 1:
                return self.sample_field(rng)
            op = sample_op_for(unit, depth)
            spec = OPS[op]
            kids = tuple(grow(depth - 1, cu) for cu in child_units(op, unit))
            return Node(op, kids, self.sample_window(rng) if spec.has_window else None)

        for _ in range(50):
            root_unit = self._choice(rng, cs_units)
            node = self.finalize(grow(max_depth, root_unit))
            if node is not None and not node.is_leaf:
                return node
        # always-valid, split-safe fallback (ts_rank is dimensionless on any field)
        win_choices = {w: v for w, v in self.window_weights.items() if w >= 3} or self.window_weights
        inner = Node("ts_rank", (self.sample_field(rng),), int(self._choice(rng, win_choices)))
        return Node("cs_rank", (inner,)) if max_depth >= 3 else inner

    # ------------------------------------------------------------------
    # variation operators (return None when they fail to produce a valid child)
    # ------------------------------------------------------------------
    def point(self, rng, node: Node) -> Node | None:
        paths = [p for p, _ in node.walk()]
        path = paths[int(rng.integers(len(paths)))]
        target = node.get(path)
        if target.is_leaf:
            new = self.sample_field(rng)
        else:
            spec = OPS[target.op]
            op = self.sample_op(rng, arity=spec.arity, has_window=spec.has_window)
            new = Node(op, target.children, target.window)
        return self.finalize(node.replace(path, new))

    def subtree(self, rng, node: Node) -> Node | None:
        paths = [p for p, _ in node.walk()]
        path = paths[int(rng.integers(len(paths)))]
        budget = max(2, self.limits.max_depth - len(path))
        return self.finalize(node.replace(path, self.random_tree(rng, max_depth=min(3, budget))))

    def window(self, rng, node: Node) -> Node | None:
        paths = [p for p, n in node.walk() if n.window is not None]
        if not paths:
            return None
        path = paths[int(rng.integers(len(paths)))]
        target = node.get(path)
        choices = [w for w in self.window_weights if w != target.window]
        if not choices:
            return None
        sub = {w: self.window_weights[w] for w in choices}
        new = Node(target.op, target.children, int(self._choice(rng, sub)))
        return self.finalize(node.replace(path, new))

    def crossover(self, rng, a: Node, b: Node) -> Node | None:
        pa = [p for p, _ in a.walk()]
        pb = [n for _, n in b.walk()]
        path = pa[int(rng.integers(len(pa)))]
        donor = pb[int(rng.integers(len(pb)))]
        return self.finalize(a.replace(path, donor))

    def hoist(self, rng, node: Node) -> Node | None:
        subs = [n for p, n in node.walk() if p and not n.is_leaf]
        if not subs:
            return None
        return self.finalize(subs[int(rng.integers(len(subs)))])

    def wrap_smooth(self, rng, node: Node) -> Node | None:
        op = self._choice(rng, {k: self.op_weights.get(k, 1.0) for k in ("ts_mean", "ts_decay")})
        win = self._choice(rng, {w: v for w, v in self.window_weights.items() if w >= 5} or self.window_weights)
        return self.finalize(Node(op, (node,), int(win)))

    def wrap_normalise(self, rng, node: Node) -> Node | None:
        opts = {k: self.op_weights.get(k, 1.0) for k in ("cs_rank", "ts_rank", "ts_zscore", "grp_demean") if k in self.op_weights}
        op = self._choice(rng, opts)
        win = self.sample_window(rng) if OPS[op].has_window else None
        return self.finalize(Node(op, (node,), win))

    def combine(self, rng, a: Node, b: Node) -> Node | None:
        op = "add" if rng.random() < 0.7 else "mul"
        return self.finalize(Node(op, (Node("cs_rank", (a,)), Node("cs_rank", (b,)))))

    # ------------------------------------------------------------------
    # learning
    # ------------------------------------------------------------------
    def reinforce(self, node: Node, amount: float) -> None:
        """Multiplicatively nudge priors of every primitive used by ``node``."""
        f = math.exp(float(np.clip(amount, -1.0, 1.0)) * 0.10)
        for op in node.ops_used():
            if op in self.op_weights:
                self.op_weights[op] = float(np.clip(self.op_weights[op] * f, PRIOR_MIN, PRIOR_MAX))
        for fl in node.fields_used():
            if fl in self.field_weights:
                self.field_weights[fl] = float(np.clip(self.field_weights[fl] * f, PRIOR_MIN, PRIOR_MAX))
        for w in node.windows_used():
            if w in self.window_weights:
                self.window_weights[w] = float(np.clip(self.window_weights[w] * f, PRIOR_MIN, PRIOR_MAX))

    def boost_family(self, family: str, factor: float) -> None:
        for name, spec in OPS.items():
            if spec.family == family and name in self.op_weights:
                self.op_weights[name] = float(np.clip(self.op_weights[name] * factor, PRIOR_MIN, PRIOR_MAX))

    def boost_long_windows(self, factor: float) -> None:
        med = float(np.median(list(self.window_weights)))
        for w in self.window_weights:
            if w > med:
                self.window_weights[w] = float(np.clip(self.window_weights[w] * factor, PRIOR_MIN, PRIOR_MAX))

    def decay_priors(self, rate: float = 0.03) -> None:
        """Pull priors gently back toward uniform so exploration never dies."""
        for d in (self.op_weights, self.field_weights, self.window_weights):
            for k, v in d.items():
                d[k] = v ** (1.0 - rate)

    def state(self) -> dict:
        return {
            "op_weights": dict(self.op_weights),
            "field_weights": dict(self.field_weights),
            "window_weights": {str(k): v for k, v in self.window_weights.items()},
        }

    def load_state(self, state: dict) -> None:
        for k, v in state.get("op_weights", {}).items():
            if k in self.op_weights:
                self.op_weights[k] = float(v)
        for k, v in state.get("field_weights", {}).items():
            if k in self.field_weights:
                self.field_weights[k] = float(v)
        for k, v in state.get("window_weights", {}).items():
            if int(k) in self.window_weights:
                self.window_weights[int(k)] = float(v)

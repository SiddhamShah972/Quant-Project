"""Factor expression trees: representation, parsing, units and canonical form.

Expressions look like ``cs_rank(div(close, ts_mean(close, 20)))``. Leaves are
data fields; ``window`` is an integer look-back for time-series operators.

Canonicalisation removes trivial variants so the swarm never pays twice for the
same hypothesis: double negations, idempotent ranks, monotone transforms inside
ranks, commutative argument order, and sign (a factor and its negation are the
same hypothesis because direction is learned on training data).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from .ops import CS_ALLOWED_UNITS, LEVEL_UNITS, MAX_WINDOW, OPS

__all__ = [
    "Node",
    "ParseError",
    "parse",
    "infer_unit",
    "validate_units",
    "is_cross_section_safe",
    "canonical",
    "strip_neg",
    "hypothesis_key",
    "is_degenerate",
    "leaf",
    "lookback",
    "rows_needed",
]


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    children: tuple["Node", ...] = ()
    window: int | None = None

    # ---- presentation -------------------------------------------------
    def __str__(self) -> str:
        if not self.children:
            return self.op
        args = [str(c) for c in self.children]
        if self.window is not None:
            args.append(str(self.window))
        return f"{self.op}({', '.join(args)})"

    __repr__ = __str__

    # ---- structure ------------------------------------------------------
    @property
    def is_leaf(self) -> bool:
        return not self.children

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def depth(self) -> int:
        return 1 + max((c.depth() for c in self.children), default=0)

    def walk(self, path: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], "Node"]]:
        yield path, self
        for i, c in enumerate(self.children):
            yield from c.walk(path + (i,))

    def get(self, path: tuple[int, ...]) -> "Node":
        node = self
        for i in path:
            node = node.children[i]
        return node

    def replace(self, path: tuple[int, ...], new: "Node") -> "Node":
        if not path:
            return new
        i, rest = path[0], path[1:]
        kids = list(self.children)
        kids[i] = kids[i].replace(rest, new)
        return Node(self.op, tuple(kids), self.window)

    def ops_used(self) -> list[str]:
        return [n.op for _, n in self.walk() if not n.is_leaf]

    def fields_used(self) -> list[str]:
        return [n.op for _, n in self.walk() if n.is_leaf]

    def windows_used(self) -> list[int]:
        return [n.window for _, n in self.walk() if n.window is not None]


def leaf(name: str) -> Node:
    return Node(name)


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------


class ParseError(ValueError):
    pass


# expressions also arrive from outside (LLM agent, CLI, state files): bound the work a single one can cause
MAX_EXPR_CHARS = 2000
MAX_NESTING = 24


_TOKEN = re.compile(r"\s*(?:(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<num>\d+)|(?P<sym>[(),]))")


def _tokenise(text: str) -> list[str]:
    pos, out = 0, []
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise ParseError(f"unexpected character {text[pos]!r} at position {pos}")
        out.append(m.group(m.lastgroup))
        pos = m.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return out


def parse(
    text: str,
    fields: set[str] | dict,
    field_units: dict[str, str] | None = None,
    *,
    require_cs_safe: bool = True,
) -> Node:
    """Parse an expression string. Raises :class:`ParseError` with a precise message.

    When ``field_units`` is provided, units are validated via :func:`validate_units`,
    rejecting unit mismatches and cross-sectional comparisons (or top-level factor
    outputs, when ``require_cs_safe`` is True) on back-adjusted ``price`` or
    ``volume`` levels.
    """
    if not isinstance(text, str) or not text.strip():
        raise ParseError("empty expression")
    if len(text) > MAX_EXPR_CHARS:
        raise ParseError(f"expression longer than {MAX_EXPR_CHARS} characters")
    toks = _tokenise(text)
    pos = 0
    depth = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take(expected=None):
        nonlocal pos
        if pos >= len(toks):
            raise ParseError("unexpected end of expression")
        t = toks[pos]
        if expected is not None and t != expected:
            raise ParseError(f"expected {expected!r} but found {t!r}")
        pos += 1
        return t

    def expr() -> Node:
        nonlocal depth
        depth += 1
        if depth > MAX_NESTING:
            raise ParseError(f"expression nested deeper than {MAX_NESTING} levels")
        try:
            return _expr()
        finally:
            depth -= 1

    def _expr() -> Node:
        name = take()
        if not re.match(r"[A-Za-z_]", name):
            raise ParseError(f"expected an operator or field, found {name!r}")
        if peek() != "(":
            if name in OPS:
                raise ParseError(f"operator {name!r} needs arguments")
            if name not in fields:
                raise ParseError(f"unknown field {name!r}; available: {sorted(fields)}")
            return Node(name)
        if name not in OPS:
            raise ParseError(f"unknown operator {name!r}")
        spec = OPS[name]
        take("(")
        kids: list[Node] = []
        window = None
        while True:
            t = peek()
            if t is None:
                raise ParseError("unterminated argument list")
            if t.isdigit():
                if window is not None:
                    raise ParseError(f"{name}: more than one window argument")
                window = int(take())
            else:
                if window is not None:
                    raise ParseError(f"{name}: the window must be the last argument")
                kids.append(expr())
            if peek() is None:
                raise ParseError(f"unterminated argument list for {name}")
            if peek() == ",":
                take(",")
                continue
            take(")")
            break
        if len(kids) != spec.arity:
            raise ParseError(f"{name} takes {spec.arity} expression argument(s), got {len(kids)}")
        if spec.has_window and window is None:
            raise ParseError(f"{name} needs an integer window as its last argument")
        if not spec.has_window and window is not None:
            raise ParseError(f"{name} does not take a window")
        if window is not None and not (1 <= window <= MAX_WINDOW):
            raise ParseError(f"{name}: window {window} outside [1, {MAX_WINDOW}]")
        return Node(name, tuple(kids), window)

    node = expr()
    if pos != len(toks):
        raise ParseError(f"unexpected trailing input starting at {toks[pos]!r}")
    if field_units is not None:
        validate_units(node, field_units, require_cs_safe=require_cs_safe)
    return node


# --------------------------------------------------------------------------
# units (dimensional sanity & split-safe cross-sectional comparisons)
# --------------------------------------------------------------------------


def infer_unit(node: Node, field_units: dict[str, str]) -> str | None:
    if node.is_leaf:
        return field_units.get(node.op)
    kid_units = [infer_unit(c, field_units) for c in node.children]
    if any(u is None for u in kid_units):
        return None
    return OPS[node.op].unit(*kid_units)


def is_cross_section_safe(node: Node, field_units: dict[str, str]) -> bool:
    """True iff every sub-expression has valid units and the root is dimensionless or value.

    Because backtesters and portfolios rank/z-score every factor cross-sectionally,
    the final factor unit must also avoid back-adjusted ``price`` and ``volume`` levels.
    """
    return infer_unit(node, field_units) in CS_ALLOWED_UNITS


def validate_units(
    node: Node,
    field_units: dict[str, str],
    *,
    require_cs_safe: bool = True,
) -> str:
    """Validate units bottom-up, raising :class:`ParseError` with an actionable reason."""

    def _check(n: Node) -> str:
        if n.is_leaf:
            u = field_units.get(n.op)
            if u is None:
                raise ParseError(f"unit mismatch: unknown unit for field {n.op!r}")
            return u
        kid_units = [_check(c) for c in n.children]
        spec = OPS[n.op]
        out = spec.unit(*kid_units)
        if out is None:
            if spec.kind == "cs" and any(u in LEVEL_UNITS for u in kid_units):
                raise ParseError(
                    f"unit mismatch: cross-sectional operator {n.op} cannot take {kid_units[0]!r} level input "
                    f"(normalise to a ratio, return, time-series rank/z-score, or rupee value first)"
                )
            raise ParseError(f"unit mismatch: {n.op} cannot take ({', '.join(kid_units)})")
        return out

    root_unit = _check(node)
    if require_cs_safe and root_unit not in CS_ALLOWED_UNITS:
        raise ParseError(
            f"unit mismatch: factor output has {root_unit!r} level unit "
            f"(must be dimensionless or value so cross-sectional ranking does not leak splits)"
        )
    return root_unit


# --------------------------------------------------------------------------
# canonical form
# --------------------------------------------------------------------------

# f(-x) == -f(x)
_ODD_UNARY = {
    "cs_rank", "cs_zscore", "cs_demean", "grp_demean", "ts_rank", "ts_zscore",
    "ts_mean", "ts_sum", "ts_delta", "ts_delay", "ts_decay", "sign", "slog",
}
# f(-x) == f(x)
_EVEN_UNARY = {"abs", "ts_std"}
# per-row monotone transforms that a following cross-sectional rank makes redundant
_RANK_INVARIANT = {"slog", "cs_zscore", "cs_demean", "cs_rank"}
_COMMUTATIVE = {"add", "mul", "ts_corr"}


def _neg(n: Node) -> Node:
    return n.children[0] if n.op == "neg" else Node("neg", (n,))


def _rewrite(n: Node) -> Node:
    op, kids, w = n.op, n.children, n.window
    if n.is_leaf:
        return n
    if op == "neg" and kids[0].op == "neg":
        return kids[0].children[0]
    if len(kids) == 1 and kids[0].op == "neg":
        inner = kids[0].children[0]
        if op in _ODD_UNARY:
            return _neg(Node(op, (inner,), w))
        if op in _EVEN_UNARY:
            return Node(op, (inner,), w)
        if op == "ts_min":
            return _neg(Node("ts_max", (inner,), w))
        if op == "ts_max":
            return _neg(Node("ts_min", (inner,), w))
    if op == "cs_rank" and kids[0].op in _RANK_INVARIANT:
        return Node(op, kids[0].children, w)
    if op == "ts_rank" and kids[0].op == "slog":
        return Node(op, kids[0].children, w)
    if op == "cs_zscore" and kids[0].op in ("cs_zscore", "cs_demean"):
        return Node(op, kids[0].children, w)
    if op in ("abs", "sign", "cs_demean", "grp_demean") and kids[0].op == op:
        return kids[0]
    if op == "ts_delay" and kids[0].op == "ts_delay" and w + kids[0].window <= MAX_WINDOW:
        return Node("ts_delay", kids[0].children, w + kids[0].window)
    if len(kids) == 2:
        a, b = kids
        an, bn = a.op == "neg", b.op == "neg"
        if op == "add":
            if an and bn:
                return _neg(Node("add", (a.children[0], b.children[0])))
            if bn:
                return Node("sub", (a, b.children[0]))
            if an:
                return Node("sub", (b, a.children[0]))
            if a == b:
                return a
        if op == "sub":
            if bn and not an:
                return Node("add", (a, b.children[0]))
            if an and not bn:
                return _neg(Node("add", (a.children[0], b)))
            if an and bn:
                return Node("sub", (b.children[0], a.children[0]))
        if op in ("mul", "div", "ts_corr") and (an or bn):
            core = Node(op, (a.children[0] if an else a, b.children[0] if bn else b), w)
            return core if (an and bn) else _neg(core)
        if op in _COMMUTATIVE and str(a) > str(b):
            return Node(op, (b, a), w)
    return n


def canonical(node: Node) -> Node:
    """Bottom-up rewrite to a fixed point."""
    if node.is_leaf:
        return node
    n = Node(node.op, tuple(canonical(c) for c in node.children), node.window)
    for _ in range(32):
        r = _rewrite(n)
        if r == n:
            return n
        if r.is_leaf:
            return r
        n = Node(r.op, tuple(canonical(c) for c in r.children), r.window)
    return n


def strip_neg(node: Node) -> Node:
    while node.op == "neg":
        node = node.children[0]
    return node


def hypothesis_key(node: Node) -> str:
    """Identity of a hypothesis: canonical form with the overall sign removed."""
    return str(strip_neg(canonical(node)))


def is_degenerate(node: Node) -> bool:
    """Expressions that are constant (or nearly so) regardless of the data."""
    for _, n in node.walk():
        if n.op in ("sub", "div", "ts_corr") and n.children[0] == n.children[1]:
            return True
        if n.op == "sign" and n.children[0].op == "abs":
            return True
        if n.op in ("ts_rank", "ts_zscore", "ts_std", "ts_corr") and n.window is not None and n.window < 3:
            return True
    return False


def lookback(node: Node) -> int:
    """Rows of history (before the current one) the expression's latest value depends on.

    ``ts_delay``/``ts_delta`` reach back ``d`` rows; other windowed operators
    ``d - 1``; element-wise and cross-sectional operators add nothing.
    """
    if node.is_leaf:
        return 1 if node.op == "returns" else 0  # returns use the previous close
    inner = max(lookback(c) for c in node.children)
    if node.op in ("ts_delay", "ts_delta"):
        return inner + node.window
    if node.window is not None:
        return inner + node.window - 1
    return inner


def rows_needed(node: Node, rows: int = 1, out: dict | None = None) -> dict:
    """Trailing rows each sub-expression must be computed on for the last ``rows`` of ``node``.

    Cross-sectional and element-wise operators need the same rows as their output;
    a windowed operator needs ``d - 1`` more (``d`` more for delay/delta). Keyed by
    the sub-expression's string; the maximum over all uses is kept.
    """
    out = {} if out is None else out
    key = str(node)
    if out.get(key, 0) >= rows:
        return out
    out[key] = rows
    if node.is_leaf:
        return out
    if node.op in ("ts_delay", "ts_delta"):
        child = rows + node.window
    elif node.window is not None:
        child = rows + node.window - 1
    else:
        child = rows
    for c in node.children:
        rows_needed(c, child, out)
    return out

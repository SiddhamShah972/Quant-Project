"""Research agent: evolves factor hypotheses with self-tuning search operators.

Self-improvement happens on three levels:

1. **Operator bandit** - Thompson sampling over variation operators (mutation,
   crossover, wrapping, ...). An operator is rewarded when its child beats its
   parent, and rewarded more when a descendant passes the critic.
2. **Grammar priors** - primitives (operators, fields, windows) that appear in
   strong factors are up-weighted; those in rejected factors are down-weighted.
3. **Critic feedback** - structured rejection reasons change behaviour, e.g.
   ``cost_drag`` boosts smoothing operators and long windows; ``redundant``
   steers away from what the library already holds.

It only ever sees training-period statistics.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..bus import Topics
from ..expr.grammar import MUTATION_OPERATORS, Grammar, GrammarLimits
from ..expr.nodes import canonical, hypothesis_key, parse
from .base import Agent

__all__ = ["ResearchAgent"]


class ResearchAgent(Agent):
    name = "researcher"

    def __init__(self, bus, ctx):
        super().__init__(bus, ctx)
        scfg = ctx.cfg.search
        self.grammar = Grammar(
            field_units=dict(ctx.panel.field_units),
            limits=GrammarLimits(max_depth=scfg.max_depth, max_size=scfg.max_size, windows=tuple(scfg.windows)),
            has_groups=ctx.panel.groups is not None,
        )
        self.population: dict[str, dict] = {}  # key -> individual
        self.bandit = {op: [1.0, 1.0] for op in MUTATION_OPERATORS}
        self.lineage: dict[str, str] = {}  # key -> operator that produced it
        self.submitted: set[str] = set()
        self.penalized: set[str] = set()  # live-retired factors already learned from
        self.seeds: list[str] = []  # best hypotheses of earlier runs, re-scored on today's data
        self.submitted_this_round = 0
        self.history: list[dict] = []
        self.subscribe(Topics.ROUND_START, self.on_round_start)
        self.subscribe(Topics.EVALUATION_COMPLETED, self.on_evaluated)
        self.subscribe(Topics.FACTOR_ACCEPTED, self.on_accepted)
        self.subscribe(Topics.FACTOR_REJECTED, self.on_rejected)
        self.subscribe(Topics.POLICY_UPDATE, self.on_policy)

    # ------------------------------------------------------------------
    # proposing
    # ------------------------------------------------------------------
    def _sample_operator(self) -> str:
        if len(self.population) < 8:
            return "random"
        draws = {op: self.rng.beta(a, b) for op, (a, b) in self.bandit.items()}
        if self.rng.random() < self.ctx.policy.immigrant_frac:
            return "random"
        return max(draws, key=draws.get)

    def _tournament(self, k: int = 3) -> dict:
        pool = list(self.population.values())
        picks = [pool[int(i)] for i in self.rng.integers(len(pool), size=min(k, len(pool)))]
        return max(picks, key=lambda d: d["fitness"])

    def _make_child(self, op: str):
        g, rng = self.grammar, self.rng
        if op == "random" or not self.population:
            g.temperature = 2.5  # immigrants explore beyond what the priors currently favour
            try:
                return g.random_tree(rng), None
            finally:
                g.temperature = 1.0
        p = self._tournament()
        pn = p["node"]
        if op == "point":
            return g.point(rng, pn), p
        if op == "subtree":
            return g.subtree(rng, pn), p
        if op == "window":
            return g.window(rng, pn), p
        if op == "hoist":
            return g.hoist(rng, pn), p
        if op == "wrap_smooth":
            return g.wrap_smooth(rng, pn), p
        if op == "wrap_normalise":
            return g.wrap_normalise(rng, pn), p
        q = self._tournament()
        if op == "crossover":
            return g.crossover(rng, pn, q["node"]), p
        if op == "combine":
            lib = self.ctx.kb.active_factors()
            if lib and rng.random() < 0.5:
                rec = lib[int(rng.integers(len(lib)))]
                try:
                    other = parse(rec.expr, self.ctx.panel.fields)
                except Exception:
                    other = q["node"]
            else:
                other = q["node"]
            return g.combine(rng, pn, other), p
        return g.random_tree(rng), None

    def propose(self, n: int) -> list[dict]:
        out, keys = [], set()
        attempts = 0
        while len(out) < n and attempts < 30 * n:
            attempts += 1
            op = self._sample_operator()
            child, parent = self._make_child(op)
            if child is None:
                self.bandit[op][1] += 0.1  # mild penalty for producing invalid children
                continue
            key = hypothesis_key(child)
            if key in keys or key in self.population or self.ctx.kb.seen(key):
                continue
            keys.add(key)
            self.lineage[key] = op
            out.append(
                {
                    "expr": str(child),
                    "origin": "gp",
                    "operator": op,
                    "parent_fitness": None if parent is None else parent["fitness"],
                }
            )
        return out

    def on_round_start(self, msg) -> None:
        self.submitted_this_round = 0
        pol = self.ctx.policy
        n = max(4, int(round(pol.batch_size * (1.0 - pol.llm_share))))
        cands = []
        if self.seeds:  # research is cumulative: resume from where the last run left off
            retired = {r.expr for r in self.ctx.kb.library.values() if r.status == "retired"}
            cands = [{"expr": e, "origin": "seed", "operator": "seed", "force": True}
                     for e in self.seeds if e not in retired]
            self.seeds = []
        cands += self.propose(n)
        if cands:
            self.publish(Topics.HYPOTHESIS_PROPOSED, {"candidates": cands})

    # ------------------------------------------------------------------
    # learning from evaluations
    # ------------------------------------------------------------------
    def on_evaluated(self, msg) -> None:
        results = msg.payload.get("results", [])
        ok = [r for r in results if r.get("status") == "ok"]
        median = float(np.median([d["fitness"] for d in self.population.values()])) if self.population else 0.0
        for r in results:
            op = r.get("operator")
            if r.get("origin") == "gp" and op in self.bandit:
                if r.get("status") != "ok":
                    self.bandit[op][1] += 0.5
                    continue
                ref = r["parent_fitness"] if r.get("parent_fitness") is not None else median
                if r["fitness"] > ref:
                    self.bandit[op][0] += 1.0
                else:
                    self.bandit[op][1] += 1.0
        for r in ok:
            try:
                node = canonical(parse(r["expr"], self.ctx.panel.fields))
            except Exception:
                continue
            self.population[r["key"]] = {
                "key": r["key"],
                "node": node,
                "expr": r["expr"],
                "fitness": float(r["fitness"]),
                "train_sharpe": r["train"]["sharpe"],
                "max_corr": r.get("max_corr_library", 0.0),
                "origin": r.get("origin", "gp"),
            }
        self._update_priors(ok)
        self._truncate()
        self._discount_bandit()
        self._submit()

    def _update_priors(self, ok: list[dict]) -> None:
        if len(ok) < 4:
            return
        fits = np.array([r["fitness"] for r in ok])
        hi, lo = np.quantile(fits, 0.8), np.quantile(fits, 0.2)
        for r in ok:
            node = self.population.get(r["key"], {}).get("node")
            if node is None:
                continue
            if r["fitness"] >= hi:
                self.grammar.reinforce(node, +0.5)
            elif r["fitness"] <= lo:
                self.grammar.reinforce(node, -0.2)
        self.grammar.decay_priors(0.03)

    def _discount_bandit(self, gamma: float = 0.98) -> None:
        # forget slowly so the bandit tracks what works *now*
        for op, (a, b) in self.bandit.items():
            self.bandit[op] = [1.0 + (a - 1.0) * gamma, 1.0 + (b - 1.0) * gamma]

    def _truncate(self) -> None:
        cap = self.ctx.cfg.search.population
        if len(self.population) <= cap:
            return
        ranked = sorted(self.population.values(), key=lambda d: d["fitness"], reverse=True)
        keep: list[dict] = []
        pnls: list[np.ndarray] = []
        for ind in ranked:
            if len(keep) >= cap:
                break
            if ind["key"] in self.ctx.store:
                p = self.ctx.store.train_pnl(ind["key"])
                if any(_abs_corr(p, q) > 0.97 for q in pnls[-60:]):
                    continue  # near-clone of a better individual: drop for diversity
                pnls.append(p)
            keep.append(ind)
        self.population = {d["key"]: d for d in keep}

    def _submit(self) -> None:
        pol = self.ctx.policy
        limit = min(pol.max_submissions, self.ctx.cfg.search.max_submissions_per_round)
        if self.submitted_this_round >= limit:
            return
        max_corr = self.ctx.cfg.critic.max_corr
        store = self.ctx.store
        lib = [store.train_pnl(r.key) for r in self.ctx.kb.active_factors() if r.key in store]
        chosen, pnls = [], []
        in_library = {r.key for r in self.ctx.kb.active_factors()}
        for ind in sorted(self.population.values(), key=lambda d: d["fitness"], reverse=True):
            if self.submitted_this_round + len(chosen) >= limit:
                break
            if ind["key"] in in_library:
                continue
            if ind["fitness"] < pol.submit_threshold:
                break
            if ind["key"] in self.submitted or ind["key"] not in store:
                continue
            p = store.train_pnl(ind["key"])
            # don't spend scarce validation trials on likely-redundant ideas
            if any(_abs_corr(p, q) > max_corr for q in lib) or any(_abs_corr(p, q) > 0.8 for q in pnls):
                continue
            pnls.append(p)
            chosen.append(ind)
        if not chosen:
            return
        for ind in chosen:
            self.submitted.add(ind["key"])
        self.submitted_this_round += len(chosen)
        self.publish(
            Topics.VALIDATION_REQUESTED,
            {"candidates": [{"key": d["key"], "expr": d["expr"], "origin": d["origin"],
                             "operator": self.lineage.get(d["key"], "external"),
                             "train_fitness": d["fitness"]} for d in chosen]},
        )

    # ------------------------------------------------------------------
    # learning from the critic
    # ------------------------------------------------------------------
    def on_accepted(self, msg) -> None:
        key = msg.payload.get("key")
        op = self.lineage.get(key)
        if op in self.bandit:
            self.bandit[op][0] += 3.0
        ind = self.population.get(key)
        if ind:
            self.grammar.reinforce(ind["node"], +1.0)

    def on_rejected(self, msg) -> None:
        key = msg.payload.get("key")
        reasons = msg.payload.get("reasons", [])
        ind = self.population.get(key)
        g = self.grammar
        if "cost_drag" in reasons:
            g.boost_family("smooth", 1.15)
            g.boost_long_windows(1.08)
        if "redundant" in reasons and ind:
            g.reinforce(ind["node"], -0.5)
        if any(r in reasons for r in ("weak_oos", "decay", "low_dsr", "sign_flip", "unstable")):
            if ind:
                g.reinforce(ind["node"], -0.3)
        if ind:
            ind["fitness"] *= 0.5  # do not let a rejected idea dominate breeding
        op = self.lineage.get(key)
        if op in self.bandit:
            self.bandit[op][1] += 1.0

    def on_policy(self, msg) -> None:
        changes = msg.payload.get("changes", {})
        if "max_depth" in changes:
            self.grammar.limits.max_depth = int(changes["max_depth"])

    def learn_from_retirements(self, kb) -> int:
        """Down-weight the primitives of factors that later failed in live monitoring.

        This closes the loop from production back to research: ideas that decay
        out of sample make similar ideas less likely to be proposed again.
        """
        n = 0
        for rec in kb.library.values():
            if rec.status != "retired" or rec.key in self.penalized or "live" not in rec.retired_reason:
                continue
            try:
                node = parse(rec.expr, self.ctx.panel.fields)
            except Exception:
                continue
            self.grammar.reinforce(node, -1.0)
            self.penalized.add(rec.key)
            n += 1
        return n

    # ------------------------------------------------------------------
    def state(self) -> dict:
        top = sorted(self.population.values(), key=lambda d: d["fitness"], reverse=True)[:40]
        return {"grammar": self.grammar.state(), "bandit": self.bandit, "penalized": sorted(self.penalized),
                "seeds": [d["expr"] for d in top] or self.seeds}

    def load_state(self, state: dict) -> None:
        if "grammar" in state:
            self.grammar.load_state(state["grammar"])
        for op, ab in state.get("bandit", {}).items():
            if op in self.bandit and len(ab) == 2:
                self.bandit[op] = [float(ab[0]), float(ab[1])]
        self.penalized = set(state.get("penalized", []))
        self.seeds = [e for e in state.get("seeds", []) if isinstance(e, str)]

    def operator_summary(self) -> dict:
        return {op: round(a / (a + b), 3) for op, (a, b) in self.bandit.items()}

    def top_primitives(self, n: int = 6) -> list[tuple[str, float]]:
        return Counter(self.grammar.op_weights).most_common(n)


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return 0.0
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return abs(float((x * y).sum() / d)) if d > 0 else 0.0

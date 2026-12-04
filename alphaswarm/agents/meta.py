"""Meta agent: watches all bus traffic and re-tunes the swarm between rounds.

The meta agent subscribes to every topic, keeps a running picture of how the
research process is going, and changes the shared :class:`Policy` with a
logged rationale. Rules are deliberately simple and transparent, so a
reviewer can see exactly why the system changed its own behaviour:

* stagnation -> more random immigrants (explore); progress -> exploit again
* critic says "overfit" (weak_oos / decay / low_dsr / sign_flip) -> stronger
  complexity penalty, shallower trees, higher bar to request validation
* critic says "redundant" -> stronger novelty pressure
* nothing good enough to submit for a while -> lower the submission bar,
  but never below the critic's own out-of-sample Sharpe requirement
* LLM researcher enabled -> its share of the proposal budget follows its
  measured hit rate relative to the genetic researcher
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..bus import Topics
from .base import Agent

__all__ = ["MetaAgent"]

# genuine out-of-sample failure (as opposed to "real but not significant enough")
_OVERFIT = {"weak_oos", "decay", "sign_flip", "unstable"}


class MetaAgent(Agent):
    name = "meta"

    def __init__(self, bus, ctx, patience: int = 3):
        super().__init__(bus, ctx)
        self.patience = patience
        self.base = ctx.policy.as_dict()
        self.best_fitness = -np.inf
        self.rounds_without_progress = 0
        self.window: list[dict] = []
        self.origin_stats = {"gp": [1.0, 2.0], "llm": [1.0, 2.0]}  # [hits, tries] (prior)
        self.changes_log: list[dict] = []
        self.cooldown = 0
        self._reset_round()
        self.subscribe("*", self.observe)
        self.subscribe(Topics.ROUND_COMPLETED, self.on_round_completed)

    def _reset_round(self) -> None:
        self.cur = {
            "evaluated": 0,
            "invalid": 0,
            "duplicates": 0,
            "fitness": [],
            "submitted": 0,
            "accepted": 0,
            "reasons": Counter(),
            "overfit": 0,  # rejections with at least one out-of-sample failure reason
            "insignificant": 0,  # rejections only for failing the deflated Sharpe test
            "redundant": 0,
            "errors": 0,
        }

    # ------------------------------------------------------------------
    def observe(self, msg) -> None:
        t, p = msg.topic, msg.payload
        if t == Topics.ROUND_START:
            self._reset_round()
        elif t == Topics.EVALUATION_COMPLETED:
            res = p.get("results", [])
            fits = [r["fitness"] for r in res if r.get("status") == "ok"]
            med = float(np.median(fits)) if fits else 0.0
            for r in res:
                st = r.get("status")
                if st == "ok":
                    self.cur["evaluated"] += 1
                    self.cur["fitness"].append(r["fitness"])
                elif st == "duplicate":
                    self.cur["duplicates"] += 1
                else:
                    self.cur["invalid"] += 1
                origin = "llm" if r.get("origin") == "llm" else "gp"
                hit = st == "ok" and r["fitness"] >= max(med, 0.0)
                self.origin_stats[origin][0] += float(hit)
                self.origin_stats[origin][1] += 1.0
        elif t == Topics.VALIDATION_REQUESTED:
            self.cur["submitted"] += len(p.get("candidates", []))
        elif t == Topics.FACTOR_ACCEPTED:
            self.cur["accepted"] += 1
            origin = "llm" if p.get("origin") == "llm" else "gp"
            self.origin_stats[origin][0] += 5.0
        elif t == Topics.FACTOR_REJECTED:
            reasons = set(p.get("reasons", []))
            self.cur["reasons"].update(reasons)
            if reasons & _OVERFIT:
                self.cur["overfit"] += 1
            elif "low_dsr" in reasons:
                self.cur["insignificant"] += 1
            if "redundant" in reasons:
                self.cur["redundant"] += 1
        elif t == Topics.AGENT_ERROR:
            self.cur["errors"] += 1

    # ------------------------------------------------------------------
    def on_round_completed(self, msg) -> None:
        pol = self.ctx.policy
        cur = self.cur
        self.window = (self.window + [cur])[-3:]
        changes: dict = {}
        why: list[str] = []

        best_now = max(cur["fitness"]) if cur["fitness"] else -np.inf
        if best_now > self.best_fitness + 0.02:
            self.best_fitness = best_now
            self.rounds_without_progress = 0
            if pol.immigrant_frac > self.base["immigrant_frac"]:
                changes["immigrant_frac"] = round(max(self.base["immigrant_frac"], pol.immigrant_frac * 0.8), 3)
                why.append("search is improving again: exploit more")
        else:
            self.rounds_without_progress += 1
            if self.rounds_without_progress >= self.patience and pol.immigrant_frac < 0.5:
                changes["immigrant_frac"] = round(min(0.5, pol.immigrant_frac + 0.1), 3)
                why.append(f"no progress for {self.rounds_without_progress} rounds: inject random immigrants")
                self.rounds_without_progress = 0

        subs = sum(w["submitted"] for w in self.window)
        overfit = sum(w["overfit"] for w in self.window)
        insignificant = sum(w["insignificant"] for w in self.window)
        redundant = sum(w["redundant"] for w in self.window)
        depth_floor = min(4, self.base["max_depth"])
        if self.cooldown > 0:
            self.cooldown -= 1
        elif subs >= 3 and overfit / subs >= 0.5:
            changes["complexity_penalty"] = round(min(0.2, pol.complexity_penalty * 1.3), 4)
            changes["submit_threshold"] = round(min(3.0, pol.submit_threshold + 0.2), 3)
            if pol.max_depth > depth_floor:
                changes["max_depth"] = pol.max_depth - 1
            why.append(f"{overfit}/{subs} recent submissions failed out-of-sample: simplify and raise the bar")
            self.window, self.cooldown = [], 2
        elif subs >= 3 and insignificant / subs >= 0.5:
            changes["submit_threshold"] = round(min(3.0, pol.submit_threshold + 0.15), 3)
            why.append(f"{insignificant}/{subs} recent submissions were real but not significant after "
                       "multiple-testing deflation: submit fewer, stronger candidates")
            self.window, self.cooldown = [], 2
        elif subs >= 3 and redundant / subs >= 0.4:
            changes["novelty_penalty"] = round(min(5.0, pol.novelty_penalty * 1.5), 3)
            why.append("library keeps receiving near-duplicates: push for novelty")
            self.window, self.cooldown = [], 2
        elif len(self.window) == 3 and subs == 0:
            floor = self.ctx.cfg.critic.min_val_sharpe
            new = max(floor, pol.submit_threshold * 0.85)
            if new < pol.submit_threshold - 1e-9:
                changes["submit_threshold"] = round(new, 3)
                why.append("nothing reached the submission bar for 3 rounds: lower it (floor = critic's OOS bar)")
            self.window = []
        elif cur["accepted"]:
            if pol.complexity_penalty > self.base["complexity_penalty"]:
                changes["complexity_penalty"] = round(
                    max(self.base["complexity_penalty"], pol.complexity_penalty * 0.95), 4)
                why.append("factors are being accepted: relax complexity penalty slightly")
            if pol.max_depth < self.base["max_depth"]:
                changes["max_depth"] = pol.max_depth + 1
                why.append("factors are being accepted: allow deeper expressions again")

        if self.ctx.cfg.llm.enabled:
            rate = {o: h / n for o, (h, n) in self.origin_stats.items()}
            share = float(np.clip(0.5 * rate["llm"] / (rate["llm"] + rate["gp"] + 1e-9), 0.05, 0.5))
            if abs(share - pol.llm_share) > 0.02:
                changes["llm_share"] = round(share, 3)
                why.append(f"budget follows hit rate (llm {rate['llm']:.2f} vs gp {rate['gp']:.2f})")

        if changes:
            before = {k: getattr(pol, k) for k in changes}
            pol.update(changes)
            entry = {"round": self.ctx.round, "changes": changes, "before": before, "rationale": why}
            self.changes_log.append(entry)
            self.publish(Topics.POLICY_UPDATE, entry)

    # ------------------------------------------------------------------
    def state(self) -> dict:
        return {"policy": self.ctx.policy.as_dict(), "origin_stats": self.origin_stats}

    def load_state(self, state: dict, memory: float = 0.5) -> None:
        """Restore the learned policy, blended ``memory`` : ``1 - memory`` with the configured defaults.

        Conditions change (new data, a different library), so past adjustments are
        trusted only partially; without this, tightening could only ever ratchet up.
        """
        if "policy" in state:
            learned = state["policy"]
            blended = {}
            for k in ("complexity_penalty", "novelty_penalty", "submit_threshold", "immigrant_frac", "llm_share"):
                if k in learned and learned[k] is not None:
                    blended[k] = memory * float(learned[k]) + (1 - memory) * float(self.base[k])
            if learned.get("max_depth") is not None:
                blended["max_depth"] = int(round(memory * learned["max_depth"] + (1 - memory) * self.base["max_depth"]))
            self.ctx.policy.update(blended)
        for k, v in state.get("origin_stats", {}).items():
            if k in self.origin_stats and len(v) == 2:
                self.origin_stats[k] = [float(v[0]), float(v[1])]

"""Optional LLM research agent (Claude) that proposes economically-motivated factors.

It reads the same bus traffic as everyone else (accepted factors, critic
rejections with reasons, its own parse errors) and proposes new expressions in
the factor language with a written rationale. Its proposals go through exactly
the same evaluation and critic gates as the genetic researcher's, and the meta
agent sizes its budget by its measured hit rate, so it has to earn its keep.

Requires ``pip install anthropic`` and credentials (``ANTHROPIC_API_KEY`` or an
``ant auth login`` profile). Any API failure is logged and the round continues
without it.
"""

from __future__ import annotations

import json
from collections import deque

from ..bus import Topics
from ..expr.grammar import is_market_field
from ..expr.ops import OPS
from .base import Agent

__all__ = ["LLMResearchAgent"]

_SCHEMA = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["expression", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["hypotheses"],
    "additionalProperties": False,
}

_OP_DOCS = {
    "add": "add(x, y)", "sub": "sub(x, y)", "mul": "mul(x, y)", "div": "div(x, y)",
    "neg": "neg(x)", "abs": "abs(x)", "sign": "sign(x)", "slog": "slog(x) = sign(x)*log(1+|x|)",
    "ts_delay": "ts_delay(x, d) value d days ago", "ts_delta": "ts_delta(x, d) = x - ts_delay(x, d)",
    "ts_sum": "ts_sum(x, d)", "ts_mean": "ts_mean(x, d)", "ts_decay": "ts_decay(x, d) linearly-weighted mean",
    "ts_std": "ts_std(x, d)", "ts_zscore": "ts_zscore(x, d)", "ts_rank": "ts_rank(x, d) in [-0.5, 0.5]",
    "ts_min": "ts_min(x, d)", "ts_max": "ts_max(x, d)", "ts_corr": "ts_corr(x, y, d)",
    "cs_rank": "cs_rank(x) cross-sectional rank (dimensionless or value input only)",
    "cs_zscore": "cs_zscore(x) (dimensionless or value input only)",
    "cs_demean": "cs_demean(x) (dimensionless or value input only)",
    "grp_demean": "grp_demean(x) subtract sector mean (dimensionless or value input only)",
}


class LLMResearchAgent(Agent):
    name = "llm_researcher"

    def __init__(self, bus, ctx, client=None):
        super().__init__(bus, ctx)
        self.cfg = ctx.cfg.llm
        self._client = client
        self.recent_rejections: deque = deque(maxlen=12)
        self.recent_errors: deque = deque(maxlen=8)
        self.top_train: dict[str, dict] = {}
        self.calls = 0
        self.failures = 0
        self.subscribe(Topics.ROUND_START, self.on_round_start)
        self.subscribe(Topics.EVALUATION_COMPLETED, self.on_evaluated)
        self.subscribe(Topics.FACTOR_REJECTED, self.on_rejected)

    @property
    def client(self):
        if self._client is None:
            import anthropic  # optional dependency

            self._client = anthropic.Anthropic()
        return self._client

    # ------------------------------------------------------------------
    def on_evaluated(self, msg) -> None:
        for r in msg.payload.get("results", []):
            if r.get("origin") == "llm" and r.get("status") == "invalid":
                self.recent_errors.append({"expression": r.get("expr"), "error": r.get("error")})
            if r.get("status") == "ok":
                self.top_train[r["key"]] = {"expr": r["expr"], "fitness": r["fitness"]}
        if len(self.top_train) > 200:
            keep = sorted(self.top_train.items(), key=lambda kv: kv[1]["fitness"], reverse=True)[:50]
            self.top_train = dict(keep)

    def on_rejected(self, msg) -> None:
        p = msg.payload
        self.recent_rejections.append({"expression": p.get("expr"), "reasons": p.get("reasons")})

    def on_round_start(self, msg) -> None:
        if not self.cfg.enabled or self.ctx.round % max(1, self.cfg.every_n_rounds):
            return
        pol = self.ctx.policy
        n = max(2, int(round(pol.batch_size * max(pol.llm_share, 0.1))))
        n = min(n, self.cfg.proposals_per_round * 2)
        try:
            hyps = self.ask(n)
        except Exception as exc:  # network, auth, rate limit, refusal: degrade gracefully
            self.failures += 1
            self.log.warning("LLM proposal failed: %s", exc)
            self.publish(Topics.AGENT_ERROR, {"handler": self.name, "error": f"{type(exc).__name__}: {exc}"})
            return
        if hyps:
            self.publish(
                Topics.HYPOTHESIS_PROPOSED,
                {"candidates": [{"expr": h["expression"], "origin": "llm", "operator": "llm",
                                 "rationale": h.get("rationale", "")[:500]} for h in hyps]},
            )

    # ------------------------------------------------------------------
    def build_prompt(self, n: int) -> tuple[str, str]:
        panel = self.ctx.panel
        ops = [v for k, v in _OP_DOCS.items() if k in OPS and (k != "grp_demean" or panel.groups is not None)]
        fields = ", ".join(f"{f} ({u})" for f, u in sorted(panel.field_units.items()) if not is_market_field(f))
        system = (
            "You are a quantitative equity researcher proposing daily cross-sectional alpha factors. "
            "Each factor is an expression in a small functional language; a higher value means buy, "
            "but direction is learned automatically, so focus on the idea. Factors are traded "
            "dollar-neutral with a one-day execution delay and transaction costs, so very fast, "
            "high-turnover signals are penalised. Proposals are tested out-of-sample with a "
            "multiple-testing correction: prefer few, distinct, economically-motivated ideas over "
            "many small variations."
        )
        lib = [r.expr for r in self.ctx.kb.active_factors()]
        best = sorted(self.top_train.values(), key=lambda d: d["fitness"], reverse=True)[:8]
        user = {
            "task": f"Propose {n} new factor expressions that are not variations of the library factors.",
            "grammar": {
                "fields": fields,
                "operators": ops,
                "windows": "integer look-back between 2 and 120 days, given as the last argument",
                "rules": [
                    "Only use the listed fields and operators.",
                    "Do not add prices to volumes (units must match for add/sub).",
                    (
                        "Cross-sectional operators (cs_rank, cs_zscore, cs_demean, grp_demean) and the final "
                        "factor output only accept 'dimensionless' or 'value' (rupees) inputs — never "
                        "back-adjusted 'price' or 'volume' levels (or slog/sign of one), because back-adjusted "
                        "price and volume levels leak future stock splits. Normalise price or volume first via "
                        "ratios (e.g. div(close, ts_mean(close, 20))), returns, ts_rank, ts_zscore, or ts_corr."
                    ),
                    "Example: cs_rank(div(close, ts_mean(close, 20)))",
                ],
            },
            "library_already_accepted": lib,
            "strong_on_training_data": [b["expr"] for b in best],
            "recently_rejected_by_critic": list(self.recent_rejections),
            "your_recent_syntax_errors": list(self.recent_errors),
        }
        return system, json.dumps(user, indent=1)

    def ask(self, n: int) -> list[dict]:
        system, user = self.build_prompt(n)
        params = dict(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.cfg.effort, "format": {"type": "json_schema", "schema": _SCHEMA}},
        )
        self.calls += 1
        if self.cfg.use_fallbacks:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
            )
        else:
            resp = self.client.messages.create(**params)
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined the request")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("response truncated (max_tokens)")
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
        if not text:
            raise RuntimeError("no text block in response")
        data = json.loads(text)
        out = []
        for h in data.get("hypotheses", [])[: n]:
            if isinstance(h, dict) and isinstance(h.get("expression"), str):
                out.append({"expression": h["expression"].strip(), "rationale": str(h.get("rationale", ""))})
        return out

    def state(self) -> dict:
        return {"calls": self.calls, "failures": self.failures}

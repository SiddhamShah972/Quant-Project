"""Property test: nothing computed for day t may depend on data after day t.

Random expressions from the grammar are evaluated on the original data and on
a copy whose future (rows > t0) has been replaced by garbage. Every value up
to t0 must be identical. Same for the universe and the backtest weights.
"""

import numpy as np
import pytest

from alphaswarm.analytics.backtest import BacktestConfig, Backtester
from alphaswarm.data.panel import UniverseConfig, build_universe
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.expr.evaluator import Evaluator
from alphaswarm.expr.grammar import Grammar, GrammarLimits
from alphaswarm.expr.nodes import parse
from alphaswarm.expr.ops import EvalContext


@pytest.fixture(scope="module")
def panels():
    p = generate_market(SyntheticConfig(n_assets=60, n_days=300, seed=5))
    t0 = 200
    rng = np.random.default_rng(0)
    q = p.slice(0, None)
    for k, v in q.fields.items():
        noise = rng.lognormal(0, 1, size=v[t0 + 1 :].shape)
        v[t0 + 1 :] = v[t0 + 1 :] * noise * 3 - 1
    return p, q, t0


def test_universe_is_point_in_time(panels):
    p, q, t0 = panels
    cfg = UniverseConfig(min_price=2, min_history=20, top_n=40)
    a, b = build_universe(p, cfg), build_universe(q, cfg)
    np.testing.assert_array_equal(a[: t0 + 1], b[: t0 + 1])


def test_random_expressions_have_no_lookahead(panels):
    p, q, t0 = panels
    uni = build_universe(p, UniverseConfig(min_history=20))
    ctx_p = EvalContext(universe=uni, groups=p.groups, min_assets=5)
    ctx_q = EvalContext(universe=uni, groups=q.groups, min_assets=5)
    ev_p, ev_q = Evaluator(p.fields, ctx_p), Evaluator(q.fields, ctx_q)
    g = Grammar(field_units=dict(p.field_units), limits=GrammarLimits(max_depth=5, max_size=15), has_groups=True)
    rng = np.random.default_rng(1)
    for _ in range(150):
        node = g.random_tree(rng)
        a = ev_p.evaluate(node)[: t0 + 1]
        b = ev_q.evaluate(node)[: t0 + 1]
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        diff = np.nanmax(np.abs(a - b)) if np.isfinite(a).any() else 0.0
        scale = max(1.0, np.nanmax(np.abs(a)) if np.isfinite(a).any() else 1.0)
        assert same_nan and diff <= 1e-9 * scale, f"look-ahead in {node}: max diff {diff}"


def test_backtest_weights_have_no_lookahead(panels):
    p, q, t0 = panels
    uni = build_universe(p, UniverseConfig(min_history=20))
    ctx = EvalContext(universe=uni, groups=p.groups, min_assets=5)
    cfg = BacktestConfig(min_assets=5)
    node = parse("ts_delta(close, 5)", p.fields)
    sig_p = Evaluator(p.fields, ctx).evaluate(node)
    sig_q = Evaluator(q.fields, ctx).evaluate(node)
    w_p, _ = Backtester(p.forward_returns(1), uni, ctx, cfg).weights(sig_p)
    w_q, _ = Backtester(q.forward_returns(1), uni, ctx, cfg).weights(sig_q)
    np.testing.assert_allclose(w_p[: t0 + 1], w_q[: t0 + 1], atol=1e-12)


def test_forward_returns_alignment():
    p = generate_market(SyntheticConfig(n_assets=10, n_days=120, seed=2))
    r = p.returns()
    fwd = p.forward_returns(delay=1)
    # position decided at close t, executed at close t+1, earns return of t+2
    np.testing.assert_array_equal(fwd[:-2], r[2:])
    assert np.isnan(fwd[-2:]).all()


def test_weekly_rebalance_and_drifted_weights_have_no_lookahead(panels):
    from alphaswarm.analytics.portfolio import PortfolioSpec, book_weights

    p, q, t0 = panels
    uni = build_universe(p, UniverseConfig(min_history=20))
    ctx_p = EvalContext(universe=uni, groups=p.groups, min_assets=5)
    ctx_q = EvalContext(universe=uni, groups=q.groups, min_assets=5)
    cfg = BacktestConfig(delay=1, min_assets=5, rebalance="weekly")
    spec = PortfolioSpec(["ts_delta(close, 5)"], [1.0], "equal", 2.0, long_only=True, top_fraction=0.3)
    ev_p, ev_q = Evaluator(p.fields, ctx_p), Evaluator(q.fields, ctx_q)
    bt_p = Backtester(p.forward_returns(1), uni, ctx_p, cfg, dates=p.dates)
    bt_q = Backtester(q.forward_returns(1), uni, ctx_q, cfg, dates=q.dates)
    # Target decisions up to t0 depend only on data up to t0
    _, tgt_p = book_weights(ev_p, bt_p, spec, drift=False)
    _, tgt_q = book_weights(ev_q, bt_q, spec, drift=False)
    np.testing.assert_allclose(tgt_p[: t0 + 1], tgt_q[: t0 + 1], atol=1e-12)
    # Drifted weights entering execution bar t + delay depend only on returns up to t + delay
    _, held_p = book_weights(ev_p, bt_p, spec, drift=True)
    _, held_q = book_weights(ev_q, bt_q, spec, drift=True)
    np.testing.assert_allclose(held_p[: t0], held_q[: t0], atol=1e-12)


def test_future_split_rejected_on_levels_and_invariant_for_allowed_factors(tmp_path):
    """A 1:10 stock split near the end must not leak into pre-split factor values.

    Back-adjustment scales pre-split prices down by 10x and share volumes up by 10x,
    while returns and rupee ``delivery_value`` stay unchanged. Cross-sectional ops on
    price/volume levels leak the future split and must be rejected; normalised ratios,
    rupee values and every tree produced by Grammar must be accepted and split-invariant.
    """
    from types import SimpleNamespace

    from alphaswarm.config import RunConfig
    from alphaswarm.expr.nodes import ParseError
    from alphaswarm.orchestrator import Swarm

    base = generate_market(SyntheticConfig(n_assets=40, n_days=380, seed=17))
    rng = np.random.default_rng(17)
    deliv_pct = rng.uniform(25.0, 75.0, size=base.close.shape)
    deliv_val = base.close * base.fields["volume"] * deliv_pct / 100.0
    base.fields["delivery_value"] = deliv_val.copy()
    base.field_units["delivery_value"] = "value"

    t_split = 340
    # Choose a stock near the middle of both price and volume distributions so a 1:10 split
    # moves both its price rank (down) and its volume rank (up) noticeably.
    uni = build_universe(base, UniverseConfig(min_price=0.0, min_history=20))
    always_in = uni[30:t_split].all(axis=0)
    med_c = np.nanmedian(base.close[30:t_split], axis=0)
    med_v = np.nanmedian(base.fields["volume"][30:t_split], axis=0)
    cand_idx = np.where(always_in)[0]
    c_rank = np.argsort(np.argsort(med_c[cand_idx])) / max(1, len(cand_idx) - 1)
    v_rank = np.argsort(np.argsort(med_v[cand_idx])) / max(1, len(cand_idx) - 1)
    split_stock = int(cand_idx[int(np.argmin(np.abs(c_rank - 0.5) + np.abs(v_rank - 0.5)))])

    split_panel = base.slice(0, None)
    # Stock splits 1:10 on day t_split -> back-adjusted pre-split prices / 10, volume * 10.
    for col in ("open", "high", "low", "close", "vwap"):
        if col in split_panel.fields:
            split_panel.fields[col][:t_split, split_stock] /= 10.0
    split_panel.fields["volume"][:t_split, split_stock] *= 10.0
    # Rupee delivery_value = (price / 10) * (volume * 10) * pct / 100 is unchanged; returns unchanged.

    ctx_base = EvalContext(universe=uni, groups=base.groups, min_assets=5)
    ctx_split = EvalContext(universe=uni, groups=split_panel.groups, min_assets=5)
    ev_base = Evaluator(base.fields, ctx_base)
    ev_split = Evaluator(split_panel.fields, ctx_split)

    # Prove the leak is real for raw price/volume cross-sectional ranks before checking rejection.
    for leaky in ("cs_rank(close)", "cs_rank(ts_mean(volume, 20))"):
        n_raw = parse(leaky, base.fields)
        a = ev_base.evaluate(n_raw)[30:t_split, split_stock]
        b = ev_split.evaluate(n_raw)[30:t_split, split_stock]
        assert np.nanmax(np.abs(a - b)) > 0.1, f"expected {leaky} to leak the 1:10 split"

    g = Grammar(
        field_units=dict(split_panel.field_units),
        limits=GrammarLimits(max_depth=5, max_size=15),
        has_groups=True,
    )

    # Rejected by Grammar, parse(..., field_units=...), and EvaluatorAgent (including LLM proposals).
    cfg = RunConfig()
    cfg.state_dir = str(tmp_path / "split_llm")
    cfg.universe.min_price = 0.0
    cfg.universe.min_history = 20
    cfg.backtest.min_assets = 5
    cfg.search.rounds = 1
    cfg.search.batch_size = 8
    cfg.llm.enabled, cfg.llm.every_n_rounds = True, 1

    class _FakeLLM:
        def __init__(self, exprs):
            self._exprs = exprs
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

        def _create(self, **_):
            import json

            text = json.dumps({"hypotheses": [{"expression": e, "rationale": "test"} for e in self._exprs]})
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])

    rejected_exprs = [
        "cs_rank(close)",
        "cs_rank(ts_mean(volume, 20))",
        "cs_zscore(close)",
        "cs_demean(close)",
        "grp_demean(volume)",
        "cs_rank(slog(close))",
    ]
    accepted_exprs = [
        "cs_rank(div(close, ts_mean(close, 20)))",
        "cs_rank(delivery_value)",
        "cs_rank(div(volume, ts_mean(volume, 20)))",
        "cs_rank(ts_rank(close, 20))",
    ]
    for expr in rejected_exprs:
        assert not g.is_valid(parse(expr, split_panel.fields))
        with pytest.raises(ParseError, match="unit mismatch"):
            parse(expr, split_panel.fields, field_units=split_panel.field_units)

    bt_cfg = BacktestConfig(min_assets=5)
    bt_base = Backtester(base.forward_returns(1), uni, ctx_base, bt_cfg)
    bt_split = Backtester(split_panel.forward_returns(1), uni, ctx_split, bt_cfg)

    for expr in accepted_exprs:
        node = parse(expr, split_panel.fields, field_units=split_panel.field_units)
        assert g.is_valid(node)
        sa = ev_base.evaluate(node)
        sb = ev_split.evaluate(node)
        a, b = sa[:t_split], sb[:t_split]
        assert np.array_equal(np.isnan(a), np.isnan(b))
        diff = np.nanmax(np.abs(a - b)) if np.isfinite(a).any() else 0.0
        assert diff <= 1e-10, f"split leaked into {expr}: max diff {diff}"
        wa, _ = bt_base.weights(sa)
        wb, _ = bt_split.weights(sb)
        np.testing.assert_allclose(wa[:t_split], wb[:t_split], atol=1e-10)

    # End-to-end check through EvaluatorAgent / LLMResearchAgent.
    sw = Swarm(cfg, panel=split_panel, llm_client=_FakeLLM(rejected_exprs[:2] + accepted_exprs[:2]))
    try:
        for expr in rejected_exprs[:2]:
            res = sw.evaluator.evaluate({"expr": expr, "origin": "llm"})
            assert res["status"] == "invalid" and "unit mismatch" in res["error"], res
        for expr in accepted_exprs[:2]:
            res = sw.evaluator.evaluate({"expr": expr, "origin": "llm"})
            assert res["status"] == "ok", res
        sw.run(rounds=1)
        err_exprs = {e["expression"] for e in sw.llm.recent_errors}
        assert "cs_rank(close)" in err_exprs
        assert "cs_rank(ts_mean(volume, 20))" in err_exprs
    finally:
        sw.bus.close()

    # Property check: 100 random grammar trees must be strictly invariant to the future 1:10 split.
    rng_g = np.random.default_rng(7)
    for _ in range(100):
        node = g.random_tree(rng_g)
        a = ev_base.evaluate(node)[:t_split]
        b = ev_split.evaluate(node)[:t_split]
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch in {node}"
        diff = np.nanmax(np.abs(a - b)) if np.isfinite(a).any() else 0.0
        scale = max(1.0, np.nanmax(np.abs(a)) if np.isfinite(a).any() else 1.0)
        assert diff <= 1e-9 * scale, f"future split leaked into {node}: max diff {diff}"

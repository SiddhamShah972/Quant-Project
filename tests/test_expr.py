import numpy as np
import pytest

from alphaswarm.expr.grammar import Grammar, GrammarLimits
from alphaswarm.expr.nodes import ParseError, canonical, hypothesis_key, infer_unit, is_degenerate, parse

FIELDS = {"open": "price", "high": "price", "low": "price", "close": "price", "volume": "volume",
          "returns": "dimensionless", "vwap": "price"}


def test_parse_print_roundtrip():
    for e in ["close", "cs_rank(neg(ts_delta(close, 5)))", "ts_corr(close, volume, 20)",
              "div(ts_mean(volume, 5), ts_mean(volume, 60))"]:
        assert str(parse(e, FIELDS)) == e
        assert parse(str(parse(e, FIELDS)), FIELDS) == parse(e, FIELDS)


@pytest.mark.parametrize("bad,msg", [
    ("", "empty"),
    ("foo", "unknown field"),
    ("ts_mean(close)", "window"),
    ("cs_rank(close, 5)", "does not take a window"),
    ("add(close)", "takes 2"),
    ("ts_mean(close, 5", "unterminated"),
    ("ts_mean(close, 999)", "outside"),
    ("bogus(close)", "unknown operator"),
    ("close)", "trailing"),
    ("ts_mean(close, 5) + 1", "unexpected character"),
])
def test_parse_errors_are_specific(bad, msg):
    with pytest.raises(ParseError, match=msg):
        parse(bad, FIELDS)


def test_canonical_rules():
    c = lambda e: str(canonical(parse(e, FIELDS)))  # noqa: E731
    assert c("neg(neg(close))") == "close"
    assert c("cs_rank(neg(ts_delta(close, 5)))") == "neg(cs_rank(ts_delta(close, 5)))"
    assert c("cs_rank(cs_rank(close))") == "cs_rank(close)"
    assert c("cs_rank(slog(volume))") == "cs_rank(volume)"
    assert c("cs_rank(cs_zscore(close))") == "cs_rank(close)"
    assert c("ts_rank(cs_zscore(close), 5)") == "ts_rank(cs_zscore(close), 5)"  # NOT rank-invariant over time
    assert c("add(volume, close)") == c("add(close, volume)")
    assert c("add(close, neg(open))") == "sub(close, open)"
    assert c("ts_min(neg(close), 5)") == "neg(ts_max(close, 5))"
    assert c("ts_delay(ts_delay(close, 2), 3)") == "ts_delay(close, 5)"
    assert c("abs(neg(returns))") == "abs(returns)"


def test_hypothesis_key_ignores_sign():
    a = parse("cs_rank(ts_delta(close, 5))", FIELDS)
    b = parse("neg(cs_rank(ts_delta(close, 5)))", FIELDS)
    d = parse("cs_rank(neg(ts_delta(close, 5)))", FIELDS)
    assert hypothesis_key(a) == hypothesis_key(b) == hypothesis_key(d)


def test_units():
    u = lambda e: infer_unit(parse(e, FIELDS), FIELDS)  # noqa: E731
    assert u("add(close, open)") == "price"
    assert u("add(close, volume)") is None
    assert u("mul(close, volume)") is None
    assert u("div(close, open)") == "dimensionless"
    assert u("mul(returns, volume)") == "volume"
    assert u("ts_corr(close, volume, 10)") == "dimensionless"


def test_degenerate():
    assert is_degenerate(parse("sub(close, close)", FIELDS))
    assert is_degenerate(parse("ts_corr(close, close, 10)", FIELDS))
    assert is_degenerate(parse("sign(abs(returns))", FIELDS))
    assert not is_degenerate(parse("sub(close, open)", FIELDS))


def test_grammar_generates_valid_canonical_trees():
    g = Grammar(field_units=FIELDS, limits=GrammarLimits(max_depth=5, max_size=15), has_groups=False)
    rng = np.random.default_rng(0)
    trees = [g.random_tree(rng) for _ in range(300)]
    for t in trees:
        assert g.is_valid(t)
        assert canonical(t) == t
        assert "grp_demean" not in str(t)
    assert len({str(t) for t in trees}) > 200  # diverse
    parent = trees[0]
    for op in (g.point, g.subtree, g.window, g.hoist, g.wrap_smooth, g.wrap_normalise):
        for _ in range(20):
            child = op(rng, parent)
            assert child is None or g.is_valid(child)
    assert g.crossover(rng, trees[1], trees[2]) is None or g.is_valid(g.crossover(rng, trees[1], trees[2]))


def test_grammar_learning_and_state_roundtrip():
    g = Grammar(field_units=FIELDS)
    node = parse("ts_mean(returns, 20)", FIELDS)
    before = g.op_weights["ts_mean"]
    g.reinforce(node, 1.0)
    assert g.op_weights["ts_mean"] > before
    g2 = Grammar(field_units=FIELDS)
    g2.load_state(g.state())
    assert g2.op_weights == g.op_weights and g2.window_weights == g.window_weights


def test_value_units_and_mkt_fields_excluded_from_grammar_and_llm():
    from types import SimpleNamespace

    from alphaswarm.agents.llm_researcher import LLMResearchAgent
    from alphaswarm.bus import MessageBus
    from alphaswarm.config import LLMConfig

    fields = {**FIELDS, "delivery_value": "value", "fo_oi": "value", "fo_oi_chg": "value",
              "mkt_fii_idx_fut_net": "dimensionless"}
    u = lambda e: infer_unit(parse(e, fields), fields)  # noqa: E731
    assert u("div(fo_oi_chg, fo_oi)") == "dimensionless"
    assert u("div(delivery_value, fo_oi)") == "dimensionless"
    assert u("add(delivery_value, fo_oi)") == "value"
    assert u("add(delivery_value, close)") is None
    assert u("add(fo_oi, volume)") is None
    assert u("add(fo_oi, returns)") is None

    # mkt_ fields stay parseable (for explicit evaluation / Upgrade 4 ML) but are never sampled by Grammar.
    assert parse("ts_corr(returns, mkt_fii_idx_fut_net, 20)", fields) is not None
    g = Grammar(field_units=fields, limits=GrammarLimits(max_depth=4, max_size=12))
    assert "mkt_fii_idx_fut_net" not in g.field_weights
    rng = np.random.default_rng(42)
    for _ in range(200):
        t = g.random_tree(rng)
        assert not any(f.startswith("mkt_") for f in t.fields_used())

    # LLM researcher prompt must not list mkt_ fields as usable expression fields.
    ctx = SimpleNamespace(
        cfg=SimpleNamespace(llm=LLMConfig(enabled=True)),
        panel=SimpleNamespace(field_units=fields, groups=None),
        kb=SimpleNamespace(active_factors=lambda: []),
        rng=np.random.default_rng(0),
    )
    agent = LLMResearchAgent(MessageBus(), ctx)
    _, user_prompt = agent.build_prompt(3)
    assert "fo_oi (value)" in user_prompt
    assert "mkt_fii_idx_fut_net" not in user_prompt


def test_cross_sectional_level_taint_in_units_grammar_parse_and_llm():
    import json
    from types import SimpleNamespace

    from alphaswarm.agents.llm_researcher import LLMResearchAgent
    from alphaswarm.bus import MessageBus
    from alphaswarm.config import LLMConfig
    from alphaswarm.expr.nodes import is_cross_section_safe

    fields = {**FIELDS, "delivery_value": "value", "fo_oi": "value", "fo_oi_chg": "value"}
    g = Grammar(field_units=fields, limits=GrammarLimits(max_depth=5, max_size=15), has_groups=True)

    # Nonlinear functions of a single price or volume level must keep the level taint
    # and must not be laundered back into dimensionless via division or ts_zscore/ts_corr.
    assert infer_unit(parse("slog(close)", fields), fields) == "price_level"
    assert infer_unit(parse("sign(close)", fields), fields) == "price_level"
    assert infer_unit(parse("slog(volume)", fields), fields) == "volume_level"
    assert infer_unit(parse("sign(volume)", fields), fields) == "volume_level"
    assert infer_unit(parse("slog(ts_mean(close, 20))", fields), fields) == "price_level"
    assert infer_unit(parse("sign(ts_delta(close, 5))", fields), fields) == "price_level"
    assert infer_unit(parse("div(slog(close), close)", fields), fields) is None
    assert infer_unit(parse("div(sign(close), close)", fields), fields) is None
    assert infer_unit(parse("div(slog(close), slog(open))", fields), fields) is None
    assert infer_unit(parse("ts_zscore(slog(close), 20)", fields), fields) is None
    assert infer_unit(parse("ts_corr(slog(close), volume, 20)", fields), fields) is None

    # Nonlinear ops on split-invariant units stay safe.
    assert infer_unit(parse("sign(returns)", fields), fields) == "dimensionless"
    assert infer_unit(parse("slog(returns)", fields), fields) == "dimensionless"
    assert infer_unit(parse("slog(delivery_value)", fields), fields) == "dimensionless"
    assert infer_unit(parse("sign(fo_oi_chg)", fields), fields) == "dimensionless"

    rejected = [
        "cs_rank(close)",
        "cs_rank(ts_mean(volume, 20))",
        "cs_zscore(high)",
        "cs_demean(close)",
        "grp_demean(volume)",
        "cs_rank(ts_delta(close, 5))",
        "cs_rank(slog(close))",
        "cs_rank(slog(volume))",
        "cs_rank(sign(close))",
        "cs_rank(div(sign(close), close))",
        "cs_rank(div(slog(close), close))",
        "ts_mean(close, 20)",
        "ts_mean(volume, 20)",
        "slog(close)",
    ]
    for expr in rejected:
        node = parse(expr, fields)
        assert not g.is_valid(node), f"Grammar should reject {expr}"
        assert not is_cross_section_safe(node, fields), f"should not be cs-safe: {expr}"
        with pytest.raises(ParseError, match="unit mismatch"):
            parse(expr, fields, field_units=fields)

    accepted = [
        "cs_rank(div(close, ts_mean(close, 20)))",
        "cs_rank(div(volume, ts_mean(volume, 20)))",
        "cs_rank(delivery_value)",
        "cs_zscore(fo_oi)",
        "cs_demean(returns)",
        "grp_demean(ts_rank(close, 20))",
        "cs_rank(ts_zscore(volume, 20))",
        "cs_rank(ts_corr(close, volume, 20))",
        "cs_rank(slog(delivery_value))",
        "cs_rank(div(fo_oi_chg, fo_oi))",
        "ts_mean(mul(sign(returns), ts_zscore(volume, 20)), 5)",
    ]
    for expr in accepted:
        node = parse(expr, fields, field_units=fields)
        assert g.is_valid(node), f"Grammar should accept {expr}"
        assert is_cross_section_safe(node, fields), f"should be cs-safe: {expr}"

    # LLM prompt states the rule and gives a valid example.
    ctx = SimpleNamespace(
        cfg=SimpleNamespace(llm=LLMConfig(enabled=True)),
        panel=SimpleNamespace(field_units=fields, groups=None),
        kb=SimpleNamespace(active_factors=lambda: []),
        rng=np.random.default_rng(0),
    )
    agent = LLMResearchAgent(MessageBus(), ctx)
    _, user_prompt = agent.build_prompt(3)
    payload = json.loads(user_prompt)
    rules_text = " ".join(payload["grammar"]["rules"])
    assert "dimensionless" in rules_text and "value" in rules_text and "splits" in rules_text
    ex_rule = [r for r in payload["grammar"]["rules"] if r.startswith("Example:")]
    assert ex_rule
    ex_expr = ex_rule[0].split("Example:", 1)[1].strip()
    assert g.is_valid(parse(ex_expr, fields, field_units=fields))

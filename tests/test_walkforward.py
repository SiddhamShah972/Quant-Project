"""Sequential walk-forward evaluation: strict causal isolation, no-signal market fallback, and reporting."""

from __future__ import annotations

import json

import numpy as np
import pytest

from alphaswarm.cli import main
from alphaswarm.config import RunConfig, WalkForwardConfig
from alphaswarm.data.synthetic import SyntheticConfig, generate_market
from alphaswarm.walkforward import _evaluate_fold, make_folds, run_walkforward


def wf_cfg(state_dir, alpha=1.0, seed=19, rounds=3, long_only=True, rebalance="weekly") -> RunConfig:
    cfg = RunConfig()
    cfg.state_dir = str(state_dir)
    s = cfg.data.synthetic
    s.n_assets, s.n_days, s.seed, s.alpha_scale = 80, 900, seed, alpha
    cfg.universe.min_history = 20
    cfg.backtest.min_assets = 10
    cfg.backtest.rebalance = rebalance
    cfg.split.embargo = 10
    cfg.search.rounds, cfg.search.batch_size, cfg.search.population = rounds, 24, 60
    cfg.portfolio.long_only = long_only
    cfg.portfolio.top_fraction = 0.25
    cfg.walkforward.min_train_days = 450
    cfg.walkforward.window_days = 150
    cfg.walkforward.min_window_days = 60
    return cfg


def test_make_folds_sequential_with_embargo():
    wf = WalkForwardConfig(window_days=200, min_train_days=500, step_days=0, lookback_days=0, min_window_days=60)
    folds = make_folds(1000, wf, embargo=10)
    assert len(folds) == 3
    # Fold 0: train [0, 500), embargo [500, 510), test [510, 710)
    assert (folds[0].train_start, folds[0].train_end, folds[0].test_start, folds[0].test_end) == (0, 500, 510, 710)
    assert (folds[1].train_start, folds[1].train_end, folds[1].test_start, folds[1].test_end) == (0, 700, 710, 910)
    assert (folds[2].train_start, folds[2].train_end, folds[2].test_start, folds[2].test_end) == (0, 900, 910, 1000)
    for f in folds:
        assert f.test_start - f.train_end == 10

    # Rolling lookback caps train_start
    wf_roll = WalkForwardConfig(window_days=200, min_train_days=500, lookback_days=400, min_window_days=60)
    folds_r = make_folds(1000, wf_roll, embargo=10)
    assert folds_r[0].train_start == 100 and folds_r[0].train_end == 500
    assert folds_r[1].train_start == 300 and folds_r[1].train_end == 700

    with pytest.raises(ValueError, match="walk-forward"):
        make_folds(520, wf, embargo=10)


def test_walkforward_fold_research_uses_no_test_window_data(tmp_path):
    """Truncation test: replacing rows >= train_end (embargo + test window) with garbage cannot alter fold research."""
    panel = generate_market(
        SyntheticConfig(n_assets=120, n_days=1000, seed=11, alpha_scale=1.5, ic_momentum=0.045, ic_low_volatility=0.04)
    )
    cfg = wf_cfg(tmp_path / "orig", alpha=1.5, seed=11, rounds=4, long_only=True, rebalance="weekly")
    cfg.walkforward.min_train_days = 650
    cfg.walkforward.window_days = 150
    folds = make_folds(panel.T, cfg.walkforward, embargo=cfg.split.embargo)
    fold = folds[0]

    # Corrupt everything from fold.train_end onward (embargo + test window + later folds)
    corrupted = panel.slice(0, None)
    rng = np.random.default_rng(999)
    for k, arr in corrupted.fields.items():
        corrupted.fields[k][fold.train_end :] = arr[fold.train_end :] * rng.lognormal(0, 1, arr[fold.train_end :].shape) + 5.0

    info_a, _ = _evaluate_fold(cfg, panel, fold, tmp_path / "run_a")
    info_b, _ = _evaluate_fold(cfg, corrupted, fold, tmp_path / "run_b")

    assert info_a["factors"] == info_b["factors"]
    assert info_a["spec"] == info_b["spec"]
    assert info_a["trials"] == info_b["trials"]
    assert info_a["validation_trials"] == info_b["validation_trials"]
    assert info_a["n_factors"] >= 1, "planted slow alpha should produce at least one factor to verify frozen spec"
    assert info_a["status"] == "active"
    assert info_a["portfolio"]["n_days"] == fold.test_end - fold.test_start


def test_walkforward_no_signal_fold_holds_market_and_counts_no_edge(tmp_path):
    """On pure noise (0 surviving factors), long-only walk-forward holds equal-weight market (active = 0, no edge)."""
    panel = generate_market(SyntheticConfig(n_assets=80, n_days=800, seed=31, alpha_scale=0.0))
    cfg = wf_cfg(tmp_path / "noise", alpha=0.0, seed=31, rounds=2, long_only=True, rebalance="weekly")
    res = run_walkforward(cfg, panel=panel)

    assert res["counts"]["total"] == 2
    assert res["counts"]["no_edge"] == 2
    assert res["counts"]["positive_active"] == 0
    assert res["counts"]["active_folds"] == 0
    for w in res["windows"]:
        assert w["status"] == "no_signal"
        assert w["label"] == "no signal → market"
        assert w["outcome"] == "no edge"
        assert w["active"]["total_return"] == 0.0
        assert w["portfolio"]["total_return"] == pytest.approx(w["benchmark"]["total_return"], abs=1e-12)
        assert w["portfolio"]["sharpe"] == pytest.approx(w["benchmark"]["sharpe"], abs=1e-12)

    report = (tmp_path / "noise" / "walkforward_report.md").read_text(encoding="utf-8")
    assert "no signal → market" in report
    assert "no edge" in report
    assert (tmp_path / "noise" / "walkforward.json").exists()
    assert (tmp_path / "noise" / "walkforward_returns.csv").exists()


def test_walkforward_cli_end_to_end(tmp_path, capsys):
    cfg = wf_cfg(tmp_path / "wf_cli", alpha=1.0, seed=23, rounds=2, long_only=True, rebalance="weekly")
    cfg_path = tmp_path / "cfg.json"
    cfg.save(cfg_path)
    rc = main(["walkforward", "--config", str(cfg_path), "--quiet"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "walk-forward:" in out
    data = json.loads((tmp_path / "wf_cli" / "walkforward.json").read_text(encoding="utf-8"))
    assert data["counts"]["total"] >= 2
    assert data["stitched"] is not None
    assert (tmp_path / "wf_cli" / "walkforward_report.md").exists()

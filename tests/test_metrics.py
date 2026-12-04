import math

import numpy as np

from alphaswarm.analytics import metrics as M


def test_sharpe_and_drawdown():
    x = np.array([0.01, -0.005] * 50)
    expected = x.mean() / x.std(ddof=1) * math.sqrt(252)
    assert math.isclose(M.sharpe(x), expected)
    assert math.isnan(M.sharpe(np.zeros(100)))
    assert math.isnan(M.sharpe(np.ones(5)))
    assert math.isclose(M.max_drawdown(np.array([0.1, -0.5, 0.2])), -0.5)


def test_psr_and_dsr_behave():
    rng = np.random.default_rng(0)
    good = rng.normal(0.002, 0.01, 750)
    psr = M.probabilistic_sharpe(good)
    assert 0.9 < psr <= 1.0
    dsrs = [M.deflated_sharpe(good, n) for n in (1, 10, 100, 1000)]
    assert all(a >= b for a, b in zip(dsrs, dsrs[1:])), "more trials must deflate more"
    assert dsrs[0] == psr


def test_dsr_rejects_best_of_many_noise_strategies():
    rng = np.random.default_rng(1)
    trials = rng.normal(0, 0.01, size=(200, 500))
    best = trials[np.argmax(trials.mean(axis=1) / trials.std(axis=1))]
    assert M.probabilistic_sharpe(best) > 0.95  # naive test is fooled
    assert M.deflated_sharpe(best, n_trials=200) < 0.9  # deflated test is not


def test_effective_trials():
    assert M.effective_trials(10, 0.0) == 10
    assert M.effective_trials(10, 1.0) == 1
    assert 1 < M.effective_trials(10, 0.5) < 10


def test_rowwise_corr_matches_numpy():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(30, 50))
    b = a * 0.5 + rng.normal(size=(30, 50))
    a[0, :5] = np.nan
    got = M.rowwise_corr(a, b)
    for i in range(30):
        m = np.isfinite(a[i]) & np.isfinite(b[i])
        assert math.isclose(got[i], np.corrcoef(a[i, m], b[i, m])[0, 1], rel_tol=1e-9)

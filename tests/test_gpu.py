"""GPU kernels checked against the CPU reference in numba's CUDA simulator (no GPU needed)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("numba")

SCRIPT = textwrap.dedent(
    r'''
    import numpy as np
    from alphaswarm.analytics.backtest import BacktestConfig, Backtester
    from alphaswarm.expr import ops
    from alphaswarm.expr.gpu import GpuBacktester, GpuEvaluator, agreement, apply_op, _Dev
    from alphaswarm.expr.ops import EvalContext
    from alphaswarm.expr.nodes import parse

    ops.set_backend("numpy")
    rng = np.random.default_rng(1)
    T, N = 36, 11
    x = rng.normal(size=(T, N)).cumsum(0) + 30
    y = rng.lognormal(3, 0.3, size=(T, N))
    x[rng.random(x.shape) < 0.05] = np.nan
    x[:, :2] = np.round(x[:, :2])  # ties
    uni = rng.random((T, N)) > 0.15
    groups = rng.integers(-1, 3, size=N)
    ctx = EvalContext(universe=uni, groups=groups, min_assets=4)
    dv = _Dev(ctx, (T, N), np.float64)
    from numba import cuda
    dx, dy = cuda.to_device(x), cuda.to_device(y)

    def same(name, a, b, tol=1e-9):
        na, nb = np.isnan(a), np.isnan(b)
        assert np.array_equal(na, nb), f"{name}: NaN pattern differs in {(na != nb).sum()} cells"
        if (~na).any():
            err = np.nanmax(np.abs(a - b)) / max(1.0, np.nanmax(np.abs(a)))
            assert err <= tol, f"{name}: rel err {err}"

    for name, spec in ops.OPS.items():
        for d in ((3, 7) if spec.has_window else (None,)):
            args = [x, y][: spec.arity]
            ref = spec.fn(ctx, *args, d) if spec.has_window else spec.fn(ctx, *args)
            got = apply_op(dv, name, [dx, dy][: spec.arity], d).copy_to_host()
            same(f"{name}({d})", ref, got)

    # full pipeline: expression evaluation + fused backtest, float64 and float32
    fields = {"close": x, "volume": y}
    fwd = rng.normal(0, 0.01, size=(T, N))
    cfg = BacktestConfig(min_assets=4)
    node = parse("ts_rank(cs_zscore(ts_delta(close, 2)), 5)", {"close": 1, "volume": 1})
    from alphaswarm.expr.evaluator import Evaluator
    ref_run = Backtester(fwd, uni, ctx, cfg).run(Evaluator(fields, ctx).evaluate(node))
    for dtype in (np.float64, np.float32):
        ge = GpuEvaluator(fields, ctx, dtype=dtype)
        run = GpuBacktester(fwd, uni, ctx, cfg, dtype=dtype).run(ge.evaluate(node))
        if dtype == np.float64:
            for f in ("pnl_gross", "turnover", "ic", "coverage"):
                same(f, getattr(ref_run, f)[:, None], getattr(run, f)[:, None], 1e-9)
        assert agreement([ref_run.pnl_gross], [run.pnl_gross]) or np.isnan(ref_run.pnl_gross).all()
    print("GPU-OK")
    '''
)


def test_gpu_kernels_match_cpu_in_cuda_simulator(tmp_path):
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    proc = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=900)
    assert "GPU-OK" in proc.stdout, proc.stdout[-3000:] + proc.stderr[-3000:]


def test_agreement_metric():
    import numpy as np

    from alphaswarm.expr.gpu import agreement

    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.01, 500)
    assert agreement([a], [a + rng.normal(0, 1e-6, 500)])
    assert not agreement([a], [rng.normal(0, 0.01, 500)])
    b = a.copy()
    b[:100] = np.nan
    assert not agreement([a], [b])  # missing days are a disagreement


SWARM_SCRIPT = textwrap.dedent(
    r"""
    import tempfile
    from alphaswarm.config import RunConfig
    from alphaswarm.orchestrator import Swarm
    cfg = RunConfig()
    cfg.state_dir = tempfile.mkdtemp()
    cfg.data.synthetic.n_assets, cfg.data.synthetic.n_days = 24, 380
    cfg.backtest.min_assets = 8
    cfg.search.batch_size = 2
    cfg.compute.gpu = "on"
    cfg.compute.gpu_calibration_hypotheses = 2
    sw = Swarm(cfg)
    assert type(sw.ctx.screen_evaluator).__name__ == "GpuEvaluator", sw.compute
    h = sw.run(rounds=1)
    assert h[0]["errors"] == 0 and h[0]["evaluated"] + h[0]["invalid"] + h[0]["duplicates"] > 0
    assert "gpu_calibration" in sw.kb.meta
    print("SWARM-GPU-OK", sw.compute["gpu_reason"])
    """
)


def test_research_round_runs_on_simulated_gpu():
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    proc = subprocess.run([sys.executable, "-c", SWARM_SCRIPT], env=env, capture_output=True, text=True, timeout=1200)
    assert "SWARM-GPU-OK" in proc.stdout, proc.stdout[-3000:] + proc.stderr[-3000:]

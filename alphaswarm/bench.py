"""Measure speed on *this* machine and recommend a compute backend.

``alphaswarm bench`` times hypothesis evaluation (expression + backtest) for
every available backend on a synthetic panel of the requested size, checks the
backends agree, and times the real-time decision path. A backend is only
recommended if it is both correct and measurably faster.
"""

from __future__ import annotations

import time

import numpy as np

from .analytics.backtest import BacktestConfig, Backtester
from .data.panel import UniverseConfig, build_universe
from .data.synthetic import SyntheticConfig, generate_market
from .expr import kernels, ops
from .expr.evaluator import Evaluator
from .expr.grammar import Grammar, GrammarLimits
from .expr.ops import EvalContext

__all__ = ["run_bench"]


def _time_backend(name, panel, uni, nodes):
    ops.set_backend(name)
    ctx = EvalContext(universe=uni, groups=panel.groups, min_assets=20)
    ev = Evaluator(panel.fields, ctx, cache_bytes=512 * 2**20)
    bt = Backtester(panel.forward_returns(1), uni, ctx, BacktestConfig())
    ev.evaluate(nodes[0])
    bt.run(ev.evaluate(nodes[0]))  # warm-up (JIT / device upload)
    ev.clear()
    pnls, t0 = [], time.perf_counter()
    for n in nodes:
        pnls.append(bt.run(ev.evaluate(n)).pnl_gross)
    return (time.perf_counter() - t0) / len(nodes), pnls


def run_bench(n_assets: int = 300, n_days: int = 2000, n_hypotheses: int = 30, backends=None, log=print) -> dict:
    kernels.warmup()
    panel = generate_market(SyntheticConfig(n_assets=n_assets, n_days=n_days, seed=1))
    uni = build_universe(panel, UniverseConfig(min_history=60))
    g = Grammar(field_units=dict(panel.field_units), limits=GrammarLimits(), has_groups=True)
    rng = np.random.default_rng(0)
    nodes = [g.random_tree(rng) for _ in range(n_hypotheses)]
    available = ["numpy"] + (["numba"] if kernels.HAVE_NUMBA else [])
    backends = [b for b in (backends or available) if b in available]
    prev = ops.get_backend()
    results, ref = {}, None
    try:
        for b in backends:
            sec, pnls = _time_backend(b, panel, uni, nodes)
            if ref is None:
                ref, agree = pnls, True
            else:
                # ranking strategies are discontinuous: two near-equal values may swap order on rounding
                # noise, so compare P&L relative to its own scale rather than bit for bit
                agree = all(np.array_equal(np.isnan(a), np.isnan(c)) and
                            np.nanmax(np.abs(a - c), initial=0.0) <= 1e-3 * max(np.nanstd(a), 1e-12)
                            for a, c in zip(ref, pnls))
            results[b] = {"ms_per_hypothesis": 1000 * sec, "hypotheses_per_s": 1 / sec, "agrees": agree}
            log(f"  {b:6s}: {1000 * sec:8.1f} ms/hypothesis  ({1 / sec:6.1f}/s)  {'ok' if agree else 'MISMATCH'}")
    finally:
        ops.set_backend(prev)
    from .expr import gpu

    if gpu.cuda_available():
        ops.set_backend("numba" if kernels.HAVE_NUMBA else "numpy")
        ctx = EvalContext(universe=uni, groups=panel.groups, min_assets=20)
        cpu_ev = Evaluator(panel.fields, ctx, cache_bytes=512 * 2**20)
        cpu_bt = Backtester(panel.forward_returns(1), uni, ctx, BacktestConfig())
        for dtype in (np.float32, np.float64):
            g_ev = gpu.GpuEvaluator(panel.fields, ctx, dtype=dtype)
            g_bt = gpu.GpuBacktester(panel.forward_returns(1), uni, ctx, BacktestConfig(), dtype=dtype)
            res = gpu.calibrate(cpu_ev, cpu_bt, g_ev, g_bt, nodes, log=None)
            name = f"cuda-{np.dtype(dtype).name}"
            if "gpu_ms" in res:
                results[name] = {"ms_per_hypothesis": res["gpu_ms"], "hypotheses_per_s": 1000 / res["gpu_ms"],
                                 "agrees": res["agrees"]}
                log(f"  {name}: {res['gpu_ms']:8.1f} ms/hypothesis  ({1000 / res['gpu_ms']:6.1f}/s)  "
                    f"{'ok' if res['agrees'] else 'MISMATCH'}")
            else:
                log(f"  {name}: {res['reason']}")
        ops.set_backend(prev)
    else:
        log("  cuda  : no CUDA GPU detected (install the NVIDIA driver + CUDA toolkit to enable)")
    ok = {b: r for b, r in results.items() if r["agrees"]}
    best = min(ok, key=lambda b: ok[b]["ms_per_hypothesis"])
    base = results["numpy"]["ms_per_hypothesis"]
    log(f"  recommended backend: {best} ({base / ok[best]['ms_per_hypothesis']:.1f}x vs numpy)")

    # real-time decision path: score a 3-factor portfolio on the latest bar
    from .realtime import GrowingPanel, StreamingScorer

    spec = {"factors": ["neg(ts_sum(returns, 5))", "neg(ts_std(returns, 20))", "ts_mean(ts_min(returns, 10), 20)"],
            "weights": [0.4, 0.3, 0.3], "method": "equal", "halflife": 0.0, "universe": {}, "backtest": {}}
    hist = GrowingPanel(panel.slice(0, n_days - 50))
    scorer = StreamingScorer(spec, hist)
    fields = [k for k in panel.fields if k != "returns"]
    lat = []
    for t in range(n_days - 50, n_days):
        hist.append(panel.dates[t], {k: panel.fields[k][t] for k in fields})
        t0 = time.perf_counter()
        scorer.score(hist)
        lat.append(1000 * (time.perf_counter() - t0))
    lat = np.array(lat[5:])
    log(f"  live scoring per bar ({n_assets} assets, 3 factors): p50 {np.percentile(lat, 50):.2f} ms, "
        f"p99 {np.percentile(lat, 99):.2f} ms")
    return {"backends": results, "recommended": best,
            "live_ms": {"p50": float(np.percentile(lat, 50)), "p99": float(np.percentile(lat, 99))}}

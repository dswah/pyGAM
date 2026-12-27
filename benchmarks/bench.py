"""Benchmark harness for pyGAM performance work (M3-00, #99, #471).

Measures wall time (best of N repeats) and peak allocated memory
(tracemalloc, single pass) for representative fit / gridsearch /
confidence_intervals workloads. Every M3 optimization task verifies
against the numbers recorded in docs/benchmarks-baseline.md.

Run:  uv run --no-sync python benchmarks/bench.py [--json out.json]
      [--scenario linear_8x20_n1e5 ...] [--repeats 1]
"""

import argparse
import json
import time
import tracemalloc

import numpy as np

from origam import LinearGAM, LogisticGAM, PoissonGAM, s

N_SPLINES = 20
N_FEATURES = 8
QUICK_N = 600
LAM_GRID = np.logspace(-3, 3, 7)
LAM_GRID_QUICK = np.logspace(-1, 1, 2)

SCENARIOS = {
    "linear_8x20_n1e4": {"n": 10_000},
    "linear_8x20_n1e5": {"n": 100_000},
    "poisson_8x20_n1e5": {"n": 100_000, "model": PoissonGAM},
    "logistic_8x20_n1e5": {"n": 100_000, "model": LogisticGAM},
}
OPS = ("fit", "gridsearch", "predict", "confidence_intervals")


def make_data(n, seed=0, model=LinearGAM):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, N_FEATURES))
    eta = np.sin(2 * np.pi * X).sum(axis=1)
    if model is PoissonGAM:
        return X, rng.poisson(np.exp(eta / 4))
    if model is LogisticGAM:
        return X, (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
    return X, eta + rng.normal(0, 0.1, n)


def make_model(model=LinearGAM):
    terms = s(0, n_splines=N_SPLINES)
    for i in range(1, N_FEATURES):
        terms = terms + s(i, n_splines=N_SPLINES)
    return model(terms)


def _measure(op, repeats, model=LinearGAM, **kwargs):
    """Best-of-repeats wall time, plus peak allocated memory on one pass."""

    def once():
        if op == "fit":
            make_model(model).fit(kwargs["X"], kwargs["y"])
        elif op == "gridsearch":
            make_model(model).gridsearch(
                kwargs["X"], kwargs["y"], lam=kwargs["lam"], progress=False
            )
        elif op == "predict":
            kwargs["gam"].predict(kwargs["X"])
        elif op == "confidence_intervals":
            kwargs["gam"].confidence_intervals(kwargs["X"], width=0.95)

    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        once()
        best = min(best, time.perf_counter() - start)

    tracemalloc.start()
    once()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"time_s": best, "peak_mem_mb": peak / 1e6}


def run(quick=False, repeats=None, only=None):
    if quick:
        scenarios = {name: {**cfg, "n": QUICK_N} for name, cfg in SCENARIOS.items()}
        repeats = 1
        lam_grid = LAM_GRID_QUICK
    else:
        scenarios = {name: SCENARIOS[name] for name in only or SCENARIOS}
        repeats = repeats or 3
        lam_grid = LAM_GRID

    results = {}
    for name, cfg in scenarios.items():
        model = cfg.get("model", LinearGAM)
        X, y = make_data(cfg["n"], model=model)
        fitted = make_model(model).fit(X, y)
        work = {
            "fit": {"X": X, "y": y},
            "gridsearch": {"X": X, "y": y, "lam": lam_grid},
            "predict": {"X": X, "gam": fitted},
            "confidence_intervals": {"X": X, "gam": fitted},
        }
        results[name] = {op: _measure(op, repeats, model, **work[op]) for op in OPS}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=str, default=None, help="write results as json")
    parser.add_argument("--scenario", nargs="+", choices=SCENARIOS, help="only these")
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args()

    results = run(repeats=args.repeats, only=args.scenario)
    header = f"{'scenario':<22}{'operation':<26}{'time_s':>10}{'peak_mem_mb':>14}"
    print(header)
    print("-" * len(header))
    for scenario, ops in results.items():
        for op, measurement in ops.items():
            print(
                f"{scenario:<22}{op:<26}{measurement['time_s']:>10.3f}"
                f"{measurement['peak_mem_mb']:>14.1f}"
            )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()

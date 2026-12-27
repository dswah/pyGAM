"""The pyGAM 0.12 mirror of bench.py: the same scenarios, the same
methodology constants (grids, repeats, tracemalloc pass), the pygam
library instead of origam - the pyGAM column of the benchmark tracking
(docs/benchmarks.csv, written per merge by benchmarks.yml).

The scenario table is derived from bench's, with each model class
mapped to a kind string, so the two harnesses cannot drift apart; pygam
is imported lazily (inside the factories) so the test suite pins the
parity without it.
"""

import time
import tracemalloc

import bench
import numpy as np

OPS = bench.OPS
N_SPLINES = bench.N_SPLINES
N_FEATURES = bench.N_FEATURES


def _kind_of(model):
    if model is bench.PoissonGAM:
        return "poisson"
    if model is bench.LogisticGAM:
        return "logistic"
    return "linear"


def scenario_kinds():
    """{name: kind} read off bench.SCENARIOS' model classes."""
    return {name: _kind_of(cfg.get("model")) for name, cfg in bench.SCENARIOS.items()}


SCENARIOS = {
    name: {"n": bench.SCENARIOS[name]["n"], "kind": kind}
    for name, kind in scenario_kinds().items()
}


def make_data(n, seed=0, kind="linear"):
    """The same data bench.make_data builds - identical formulas and
    draws, only the kind tag differs from a model class.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, N_FEATURES))
    eta = np.sin(2 * np.pi * X).sum(axis=1)
    if kind == "poisson":
        return X, rng.poisson(np.exp(eta / 4))
    if kind == "logistic":
        return X, (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
    return X, eta + rng.normal(0, 0.1, n)


def make_model(kind="linear"):
    import pygam

    gam_cls = {
        "linear": pygam.LinearGAM,
        "poisson": pygam.PoissonGAM,
        "logistic": pygam.LogisticGAM,
    }[kind]
    terms = pygam.s(0, n_splines=N_SPLINES)
    for i in range(1, N_FEATURES):
        terms = terms + pygam.s(i, n_splines=N_SPLINES)
    return gam_cls(terms)


def _measure(op, repeats, kind, **kwargs):
    """bench._measure verbatim, with the pygam model factory."""

    def once():
        if op == "fit":
            make_model(kind).fit(kwargs["X"], kwargs["y"])
        elif op == "gridsearch":
            make_model(kind).gridsearch(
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


def run(quick=False, repeats=None):
    """bench.run, minus the only filter, over the pygam models."""
    if quick:
        scenarios = {
            name: {**cfg, "n": bench.QUICK_N} for name, cfg in SCENARIOS.items()
        }
        repeats = 1
        lam_grid = bench.LAM_GRID_QUICK
    else:
        scenarios = dict(SCENARIOS)
        repeats = repeats or 3
        lam_grid = bench.LAM_GRID

    results = {}
    for name, cfg in scenarios.items():
        kind = cfg["kind"]
        X, y = make_data(cfg["n"], kind=kind)
        fitted = make_model(kind).fit(X, y)
        work = {
            "fit": {"X": X, "y": y},
            "gridsearch": {"X": X, "y": y, "lam": lam_grid},
            "predict": {"X": X, "gam": fitted},
            "confidence_intervals": {"X": X, "gam": fitted},
        }
        results[name] = {op: _measure(op, repeats, kind, **work[op]) for op in OPS}
    return results

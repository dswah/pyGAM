"""Differential oracle: the same random models on two checkouts of origam.

    git worktree add ../origam-ref <reference commit>
    python benchmarks/differential.py run ref.npz --path ../origam-ref
    python benchmarks/differential.py run noise.npz --path ../origam-ref --shuffle
    python benchmarks/differential.py run new.npz
    python benchmarks/differential.py compare ref.npz new.npz noise.npz

Random models include exactly confounded ones, whose p-values, REML and
standard errors are rounding noise in the reference itself. ``--shuffle`` fits
the reference on permuted rows: an output that moves there by more than a
tenth of the tolerance cannot judge the new code: it is skipped and counted.
"""

import argparse
import os
import subprocess
import sys
import warnings
from copy import deepcopy

import numpy as np

# largest relative difference allowed per output (max abs diff / max abs ref)
# keys with the fit/search prefix ("search:predict_out") are matched exactly;
# the rest fall back to the bare-suffix entry
TOLERANCES = {
    "predict": 1e-7,
    "predict_out": 1e-7,
    "search:predict": 2e-3,
    "search:predict_out": 2e-3,
    "search:ci": 2e-3,  # ADR-010: the shared-start gridsearch settles the
    # sign of near-null coefficients from the first candidate (the plan
    # documents the class); the clamped/extrapolated basis amplifies the
    # sign flips to ~4-5e-4 relative, in range and out. Winner, score,
    # coefficients' magnitudes, and in-sample fit unaffected (coefs agree
    # to 6e-11 in magnitude, score to 2.5e-14).
    "edof_per_coef": 1e-7,
    "se": 1e-5,
    "ci": 1e-6,
    "score": 1e-8,
    "AIC": 1e-8,
    "loglikelihood": 1e-8,
    "explained_deviance": 1e-7,
    "p_values": 1e-5,
    "REML": 1e-6,
    "lam": 1e-5,
}

# outputs where the reference commit is wrong, with the arbitration that says so
KNOWN_REFERENCE_ERRORS = {
    "113/p_values": "pinv(N_rr) tilts the confound subspace by 2e-3 (ADR-004)",
}


def random_term(rng, og):
    kind = rng.choice(["s", "s", "s", "l", "f", "te", "ti", "num", "fac"])
    j = int(rng.integers(0, 3))
    lam = float(10 ** rng.uniform(-2, 3))
    if kind == "l":
        return og.l(j, lam=lam)
    if kind == "f":
        return og.f(int(rng.integers(3, 5)), lam=lam)
    if kind in ("te", "ti"):
        build = og.te if kind == "te" else og.ti
        sizes = [int(v) for v in rng.integers(5, 9, 2)]
        return build(j, (j + 1) % 3, n_splines=sizes, lam=lam)
    order = int(rng.integers(1, 5))
    kwargs = {
        "n_splines": int(rng.integers(order + 2, 22)),
        "spline_order": order,
        "lam": lam,
    }
    if kind == "num":
        return og.s(j, by=(j + 1) % 3, **kwargs)
    if kind == "fac":
        return og.s(j, by=int(rng.integers(3, 5)), by_dtype="factor", **kwargs)
    if rng.uniform() < 0.25:
        kwargs["basis"] = "cp"
    elif rng.uniform() < 0.2:
        kwargs["constraints"] = str(
            rng.choice(["monotonic_inc", "monotonic_dec", "convex", "concave"])
        )
    return og.s(j, **kwargs)


def random_case(seed, og):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(150, 1500))
    X = rng.uniform(0, 1, (n, 5))
    X[:, 3] = rng.integers(0, int(rng.integers(2, 7)), n)
    X[:, 4] = rng.integers(2, 2 + int(rng.integers(2, 5)), n)
    terms = random_term(rng, og)
    for _ in range(int(rng.integers(0, 4))):
        terms = terms + random_term(rng, og)
    eta = np.sin(2 * np.pi * X[:, 0]) + X[:, 1] * X[:, 2] + 0.2 * X[:, 3]
    family = str(
        rng.choice(
            ["linear", "poisson", "logistic", "gamma", "expectile", "normal_log"]
        )
    )
    if family in ("linear", "expectile"):
        y = eta + rng.normal(0, 0.3, n)
        gam = (
            og.LinearGAM(terms)
            if family == "linear"
            else og.ExpectileGAM(terms, expectile=float(rng.uniform(0.2, 0.8)))
        )
    elif family == "poisson":
        y, gam = rng.poisson(np.exp(eta / 2)), og.PoissonGAM(terms)
    elif family == "logistic":
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
        gam = og.LogisticGAM(terms)
    elif family == "gamma":
        y, gam = rng.gamma(5.0, np.exp(eta / 2) / 5.0), og.GammaGAM(terms)
    else:
        y = np.exp(eta / 2) + rng.normal(0, 0.05, n)
        gam = og.GAM(terms, distribution="normal", link="log")
    kwargs = {}
    if rng.uniform() < 0.4:
        kwargs["weights"] = rng.uniform(0.2, 2.0, n)
        if rng.uniform() < 0.5:
            kwargs["weights"][rng.uniform(size=n) < 0.1] = 0.0
    if family in ("linear", "poisson") and rng.uniform() < 0.3:
        kwargs["offset"] = rng.normal(0, 0.2, n)
    if family in ("linear", "poisson") and rng.uniform() < 0.25:
        kwargs["chunk_size"] = int(rng.integers(50, 2 * n))
    return rng, family, gam, X, y, kwargs


def statistics(gam, grid, outside):
    stats = gam.statistics_
    score = stats["GCV"] if stats["GCV"] is not None else stats["UBRE"]
    reml = stats["REML"]
    return {
        "predict": gam.predict_mu(grid),
        "predict_out": gam.predict_mu(outside),
        "edof_per_coef": np.asarray(stats["edof_per_coef"]),
        "se": np.asarray(stats["se"]),
        "ci": gam.confidence_intervals(grid),
        "score": np.array(float(score)),
        "AIC": np.array(float(stats["AIC"])),
        "loglikelihood": np.array(float(stats["loglikelihood"])),
        "explained_deviance": np.array(float(stats["pseudo_r2"]["explained_deviance"])),
        "p_values": np.array(stats["p_values"], dtype=float),
        "REML": np.array(np.nan if reml is None else float(reml)),
        "lam": np.concatenate(
            [np.ravel(t.lam) for t in gam.terms if not t.isintercept]
        ),
    }


def outputs(seed, shuffle):
    import origam as og

    rng, family, gam, X, y, kwargs = random_case(seed, og)
    # converge fully: at the default tol two correct solvers differ by ~tol
    gam.set_params(tol=1e-9, max_iter=200)
    grid = X[:60].copy()
    outside = grid.copy()
    outside[:, :3] = rng.uniform(-0.3, 1.3, (60, 3))
    if shuffle:
        order = np.random.default_rng(seed).permutation(len(y))
        X, y = X[order], y[order]
        kwargs = {
            k: v[order] if isinstance(v, np.ndarray) else v for k, v in kwargs.items()
        }
    found = {"family": np.array(family), "terms": np.array(repr(gam.terms))}
    weights = {k: v for k, v in kwargs.items() if k == "weights"}
    calls = {"": lambda model: model.fit(X, y, **kwargs)}
    if seed % 3 == 0:
        calls["search:"] = lambda model: model.gridsearch(
            X, y, lam=[0.1, 10.0, 1000.0], progress=False, **weights
        )
    if seed % 3 == 1 and family == "linear":
        calls["fs:"] = lambda model: model.fit_fs(X, y, **weights)
    for prefix, call in calls.items():
        model = deepcopy(gam)
        try:
            call(model)
            values = statistics(model, grid, outside)
        except Exception as error:  # both checkouts must fail the same way
            values = {"error": np.array(type(error).__name__)}
        found.update({prefix + key: value for key, value in values.items()})
    return found


def difference(x, y):
    """Relative difference, inf when the finite entries do not match."""
    if x.shape != y.shape or not np.array_equal(np.isfinite(x), np.isfinite(y)):
        return np.inf
    ok = np.isfinite(x)
    if not ok.any():
        return 0.0
    return float(np.abs(x[ok] - y[ok]).max() / max(np.abs(x[ok]).max(), 1e-300))


def compare(ref, new, noise=None):
    a, b = np.load(ref), np.load(new)
    c = np.load(noise) if noise else {}
    failures, fixed, worst, unstable, judged = [], [], {}, {}, 0
    agreed = 0
    for name in a.files:
        seed, key = name.split("/")
        if name not in b.files:
            failures.append(f"{name}: missing")
            continue
        x, y = a[name], b[name]
        if x.dtype.kind in "US":
            if str(x) != str(y):
                failures.append(f"{name}: {x} != {y}")
            continue
        judged += 1
        allowed = TOLERANCES.get(key) or TOLERANCES.get(key.split(":")[-1])
        if allowed is None:
            failures.append(f"{name}: no tolerance entry")
            continue
        if name in c and difference(x, c[name]) > allowed / 10:
            unstable.setdefault(key, []).append(seed)
            continue
        if name in KNOWN_REFERENCE_ERRORS:
            fixed.append(name)
            continue
        if x.shape != y.shape:
            failures.append(f"{name}: shape {x.shape} != {y.shape}")
            continue
        # a NaN in the reference fixes that position only, and only when the
        # new code is finite there; the jointly finite entries are still
        # judged - the REML None sentinel makes reference NaNs common, and a
        # regression hiding behind one would otherwise pass (review round 1)
        # every position where the reference is non-finite lands in exactly
        # one bucket: a detectable change (counted per kind, arbitrated) or
        # agreement on a non-finite value (aggregated once in the summary)
        changed = {
            "NaN->finite": int((np.isnan(x) & np.isfinite(y)).sum()),
            "NaN->inf": int((np.isnan(x) & np.isinf(y)).sum()),
            "inf->finite": int((np.isinf(x) & np.isfinite(y)).sum()),
            "inf->NaN": int((np.isinf(x) & np.isnan(y)).sum()),
            "inf->inf sign flip": int(
                (np.isinf(x) & np.isinf(y) & (np.signbit(x) != np.signbit(y))).sum()
            ),
        }
        agreed += int((~np.isfinite(x) & ~np.isfinite(y)).sum())
        moved = {k: v for k, v in changed.items() if v}
        if moved:
            fixed.append(
                f"{name}: "
                + ", ".join(f"{v} {k}" for k, v in moved.items())
                + " (arbitrate)"
            )
        regressed = int((np.isfinite(x) & ~np.isfinite(y)).sum())
        if regressed:
            failures.append(f"{name}: {regressed} finite -> non-finite")
            continue
        both = np.isfinite(x) & np.isfinite(y)
        if both.any():
            diff = float(
                np.abs(x[both] - y[both]).max() / max(np.abs(x[both]).max(), 1e-300)
            )
            if diff > worst.get(key, (-1.0, ""))[0]:
                worst[key] = (diff, seed, allowed)
            if diff > allowed:
                label = f"[{a[seed + '/family']}] {a[seed + '/terms']}"
                failures.append(f"{name}: {diff:.1e} > {allowed:.0e} {label}")
    failures += [f"{name}: unexpected" for name in b.files if name not in a.files]
    for key, (diff, seed, allowed) in worst.items():
        print(f"{key:26s} worst {diff:.1e} (case {seed}), allowed {allowed:.0e}")
    for key, seeds in unstable.items():
        print(f"{key:26s} {len(seeds)} case(s) skipped: unstable in the reference")
    skipped = sum(len(seeds) for seeds in unstable.values())
    print(
        f"{judged} outputs, {skipped} skipped, {agreed} non-finite in both, "
        f"{len(fixed)} fixed: {fixed}"
    )
    print(f"{len(failures)} failure(s)")
    print("\n".join(failures[:40]))
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("out")
    run.add_argument("--path", help="checkout to import origam from")
    run.add_argument("--cases", type=int, default=300)
    run.add_argument("--first", type=int, default=0)
    run.add_argument("--shuffle", action="store_true")
    cmp = sub.add_parser("compare")
    cmp.add_argument("ref")
    cmp.add_argument("new")
    cmp.add_argument("noise", nargs="?")
    args = parser.parse_args()
    if args.command == "compare":
        sys.exit(compare(args.ref, args.new, args.noise))
    if args.path and os.environ.get("PYTHONPATH") != os.path.abspath(args.path):
        env = dict(os.environ, PYTHONPATH=os.path.abspath(args.path))
        sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))  # noqa: S603
    warnings.simplefilter("ignore")
    import origam

    print("origam from", os.path.dirname(origam.__file__))
    results = {}
    for seed in range(args.first, args.first + args.cases):
        for key, value in outputs(seed, args.shuffle).items():
            results[f"{seed}/{key}"] = value
    np.savez(args.out, **results)


if __name__ == "__main__":
    main()

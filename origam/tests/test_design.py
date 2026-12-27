"""The structured design X = B T against the sparse model matrix it replaces."""

import tracemalloc

import numpy as np
import pytest
import scipy as sp

from origam import LinearGAM, _design, f, l, s, te, ti
from origam._design import Design, sum_to_zero

MODELS = {
    "splines": s(0) + s(1, n_splines=7),
    "orders": s(0, spline_order=0, n_splines=6)
    + s(1, spline_order=1)
    + s(2, spline_order=4),
    "periodic": s(0, basis="cp") + s(1, basis="cp", n_splines=5),
    "linear and factor": l(0) + f(3) + s(1),
    "by numeric": s(0, by=1) + s(2),
    "by factor": s(0, by=3, by_dtype="factor") + l(1),
    "tensor": te(0, 1, n_splines=6) + s(2),
    "tensor of three": te(0, 1, 2, n_splines=[5, 4, 6]),
    "tensor periodic": te(s(0, basis="cp", n_splines=6), l(1)),
    "tensor by": te(0, 1, by=2, n_splines=5),
    "interaction": s(0) + s(1) + ti(0, 1, n_splines=6),
    "constraints": s(0, constraints="monotonic_inc") + s(1, constraints="convex"),
}
models = pytest.mark.parametrize("terms", MODELS.values(), ids=MODELS)


def data(n=900):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 4))
    X[:, 3] = rng.integers(0, 5, n)
    return rng, X, np.sin(6 * X[:, 0]) + X[:, 1] + rng.normal(0, 0.1, n)


@models
@pytest.mark.parametrize("store", [True, False])
def test_design_matches_the_model_matrix(terms, store):
    rng, X, y = data()
    gam = LinearGAM(terms).fit(X, y)
    X[:, :3] = rng.uniform(-0.2, 1.3, (len(X), 3))  # extrapolation included
    mm = gam._modelmat(X).toarray()
    design = Design(gam.terms, X, store=store, rows=200)
    n, m = mm.shape
    w, z, beta = rng.uniform(0, 2, n), rng.normal(size=n), rng.normal(size=m)
    assert design.shape == mm.shape
    np.testing.assert_allclose(design.dot(beta), mm @ beta, atol=1e-10)
    np.testing.assert_allclose(design.rmatvec(z), mm.T @ z, atol=1e-10)
    N, r = design.gram(w, w * z)
    np.testing.assert_allclose(N, mm.T @ (w[:, None] * mm), atol=1e-9)
    np.testing.assert_allclose(r, mm.T @ (w * z), atol=1e-9)
    cov = np.eye(m) + 0.1
    expected = np.sum(mm @ cov * mm, axis=1)
    np.testing.assert_allclose(design.quadform(cov), expected, rtol=1e-10)
    blocks = np.concatenate(list(design.dense_blocks(w)))
    np.testing.assert_allclose(blocks, w[:, None] * mm, atol=1e-12)


@models
def test_one_term_at_a_time(terms):
    """Partial dependence: one term, even a single level of a factor."""
    _, X, y = data()
    gam = LinearGAM(terms).fit(X, y)
    for i, term in enumerate(gam.terms):
        if not term.isintercept:
            own = gam.coef_[gam.terms.get_coef_indices(i)]
            np.testing.assert_allclose(
                gam.partial_dependence(i, X=X),
                gam._modelmat(X, term=i) @ own,
                atol=1e-10,
            )


def test_factor_codes_may_start_anywhere():
    """Codes are contiguous, not small: the days of a month are 20240101, ..."""
    _, X, y = data()
    terms = s(0, by=3, by_dtype="factor", n_splines=6) + l(1)
    low = LinearGAM(terms).fit(X, y).predict(X)
    X[:, 3] += 20240101
    gam = LinearGAM(terms).fit(X, y)
    tracemalloc.start()
    high = gam.predict(X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_allclose(high, low, rtol=1e-9)
    assert peak < 5e6  # a table indexed by the code itself takes 160 MB


def test_intervals_do_not_build_a_dense_design():
    """The dense n x m product took 8 n m bytes (300 MB for 1e5 x 153)."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (50_000, 4))
    gam = LinearGAM(s(0) + s(1) + s(2) + s(3)).fit(X[:2000], X[:2000, 0])
    tracemalloc.start()
    gam.confidence_intervals(X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 8 * len(X) * len(gam.coef_) / 2


def test_rows_outside_of_the_basis_never_reach_the_kernels(monkeypatch):
    """The C kernels do not check columns: a faulty term must raise here."""
    _, X, y = data()
    gam = LinearGAM(l(0) + s(1)).fit(X, y)
    beyond = np.full(len(X), 1000, dtype=np.int32)
    monkeypatch.setattr(
        type(gam.terms[0]), "_runs", lambda self, X: ([beyond], [X[:, :1]])
    )
    with pytest.raises(IndexError):
        gam.predict(X)


def test_negative_starts_are_rejected(monkeypatch):
    """The start.min() < 0 branch of the guard, pinned end to end."""
    _, X, y = data()
    gam = LinearGAM(l(0) + s(1)).fit(X, y)
    below = np.full(len(X), -5, dtype=np.int32)
    monkeypatch.setattr(
        type(gam.terms[0]), "_runs", lambda self, X: ([below], [X[:, :1]])
    )
    with pytest.raises(IndexError):
        gam.predict(X)


def test_wrapped_int32_starts_never_reach_the_kernels(monkeypatch):
    """start + len wraps int32 for starts near 2**31: the guard must
    reject in int64 before any kernel indexes (CWE-190, review round 1).
    The patched term is the spline (run length 4) so the sum overflows;
    with run length 1 it would land exactly on INT32_MAX and the guard
    would catch it without wrapping."""
    _, X, y = data()
    gam = LinearGAM(l(0) + s(1)).fit(X, y)
    huge = np.full(len(X), 2**31 - 2, dtype=np.int32)
    monkeypatch.setattr(
        type(gam.terms[1]), "_runs", lambda self, X: ([huge], [X[:, :1]])
    )
    with pytest.raises(IndexError):
        gam.predict(X)


def test_non_positive_rows_are_rejected():
    """Direct Design construction with rows <= 0 must fail loudly, not
    yield uninitialized buffers (review round 1)."""
    _, X, y = data()
    gam = LinearGAM(l(0) + s(1)).fit(X, y)
    with pytest.raises(ValueError, match="rows"):
        Design(gam.terms, X, rows=-5)


def test_factor_by_terms_reject_direct_runs():
    """SplineTerm._runs multiplies by the raw by column: only valid when
    by_level is None; factor-by terms are evaluated via _group_runs."""
    _, X, y = data()
    gam = LinearGAM(s(0, by=3, by_dtype="factor")).fit(X, y)
    term = gam.terms[0]
    with pytest.raises(NotImplementedError, match="_group_runs"):
        term._runs(X)


def test_high_orders_use_the_numpy_kernels():
    """Spline orders beyond the C kernels must still work."""
    X = np.random.default_rng(0).uniform(0, 1, (300, 1))
    gam = LinearGAM(s(0, spline_order=17, n_splines=25)).fit(X, X[:, 0] ** 2)
    np.testing.assert_allclose(gam.predict(X), X[:, 0] ** 2, atol=0.05)


def test_sum_to_zero_is_compact():
    """int32 indices (int64 would spread to the model matrix) and no
    explicit zeros (they make Z'PZ dense)."""
    c = np.array([1.0, 0.0, 3.0, 0.0, 2.0])
    Z = sum_to_zero(c)
    assert Z.indices.dtype == np.int32
    assert Z.indptr.dtype == np.int32
    assert Z.nnz == 4 + 2
    np.testing.assert_allclose(c @ Z.toarray(), 0.0, atol=1e-15)


def test_sum_to_zero_pivot_ignores_rounding():
    """Symmetric data tie several columns: the choice of the pivot, hence the
    meaning of every coefficient, must not hang on the last bit."""
    c = np.array([1.0, 2.0, 2.0, 1.0])
    noisy = c * (1 + np.array([0, 0, 4, 0]) * np.finfo(float).eps)
    assert np.array_equal(
        sum_to_zero(c).toarray() != 0, sum_to_zero(noisy).toarray() != 0
    )


def test_results_do_not_depend_on_the_number_of_threads(monkeypatch):
    rng = np.random.default_rng(0)
    n = 45_000  # 4 groups of rows
    X = rng.uniform(0, 1, (n, 2))
    gam = LinearGAM(s(0) + te(0, 1, n_splines=5))
    gam._validate_data_dep_params(X)
    w = rng.uniform(0, 2, n)
    found = []
    for threads in ("1", "2", "4"):
        monkeypatch.setenv("ORIGAM_NUM_THREADS", threads)
        design = gam._design(X)
        N, r = design.gram(w, w)
        found.append((N, r, design.rmatvec(w), design.dot(r), design.quadform(N)))
    for other in found[1:]:
        for one, many in zip(found[0], other):
            assert np.array_equal(one, many)


def test_thread_count_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("ORIGAM_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert _design.n_threads() == 1
    monkeypatch.setenv("OMP_NUM_THREADS", "3")  # joblib workers set this one
    assert _design.n_threads() == 3
    monkeypatch.setenv("ORIGAM_NUM_THREADS", "2")
    assert _design.n_threads() == 2


def test_accumulators_stay_small_on_wide_designs(monkeypatch):
    """One M x M accumulator per group: 8 of them would need 8 x 200 MB for
    a tensor with M = 5000."""
    monkeypatch.setattr(_design, "GROUP_ROWS", 10)
    monkeypatch.setattr(_design, "ACCUMULATORS", 8 * 40**2 * 2)
    _, X, _ = data()
    gam = LinearGAM(s(0) + s(1))  # M = 41: at most one accumulator
    gam._validate_data_dep_params(X)
    design, groups = gam._design(X), []
    original = design._map
    monkeypatch.setattr(
        design, "_map", lambda fn, n=8: groups.append(len(r := original(fn, n))) or r
    )
    design.gram(np.ones(len(X)))
    design.rmatvec(np.ones(len(X)))
    assert groups == [1, 8]


def test_null_columns_are_exactly_null():
    """With few distinct x, some basis functions see no data and others see
    the same single value as the pivot: the constraint cancels them, up to
    2e-14 on the diagonal, which would be scaled up to a real column."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 8, (500, 1)) / 7
        gam = LinearGAM(s(0, n_splines=25))
        gam._validate_data_dep_params(X)
        N, _ = gam._design(X).gram(rng.uniform(0.1, 1, len(X)))
        null = np.abs(gam.terms.build_columns(X).toarray()).max(axis=0) < 1e-12
        assert null.any()
        assert not N[null].any(), f"seed {seed}"
        assert not N[:, null].any(), f"seed {seed}"


@pytest.mark.parametrize("gap", [1.0, 1e-3, 1e-5, 1e-7, 0.0])
def test_r_factor_is_as_accurate_as_a_qr(gap):
    """From independent to exactly confounded terms, without the fallback."""
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.uniform(0, 1, n)
    X = np.c_[x, x + gap * rng.uniform(0, 1, n)]
    X[:, 1] = (X[:, 1] - X[:, 1].min()) / np.ptp(X[:, 1])
    gam = LinearGAM(s(0, n_splines=8) + s(1, n_splines=8))
    gam._validate_data_dep_params(X)
    design = gam._design(X)
    w2 = rng.uniform(0.01, 1, n)
    R = design.r_factor(w2, design.gram(w2)[0])
    Q = np.sqrt(w2)[:, None] * gam.terms.build_columns(X).toarray()
    expected = np.linalg.qr(Q, mode="r")
    assert R is not None  # the caller would fall back to this very QR
    got, want = (sp.linalg.svdvals(M) for M in (R, expected))
    np.testing.assert_allclose(got, want, atol=1e-13 * want[0])


@pytest.mark.parametrize("store", [True, False])
def test_row_vectors_must_match_n(store):
    """An over-length row vector must raise on every evaluation path: the
    re-evaluated path slices w[lo:hi], which would silently read the
    first n entries of a longer vector (security review, ADR-008)."""
    _, X, y = data()
    gam = LinearGAM(l(0) + s(1)).fit(X, y)
    design = Design(gam.terms, X, store=store)
    with pytest.raises(ValueError, match="w2"):
        design.gram(np.ones(design.n + 1))
    with pytest.raises(ValueError, match="sw"):
        list(design.dense_blocks(np.ones(design.n + 1)))
    with pytest.raises(ValueError, match="x"):
        design.rmatvec(np.ones(design.n + 1))


def test_n_threads_ignores_unparseable_values(monkeypatch):
    """isdigit() accepts unicode digits int() rejects (superscripts): an
    env value like "2³" must fall back to 1, not crash the fit."""
    monkeypatch.delenv("ORIGAM_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    for value, expected in [
        ("2³", 1),
        ("²", 1),
        (" 4", 1),
        ("-5", 1),
        ("0", 1),
        ("٣", 1),
        ("3", 3),
    ]:
        monkeypatch.setenv("ORIGAM_NUM_THREADS", value)
        assert _design.n_threads() == expected, value


def test_thread_spawn_is_capped(monkeypatch):
    """A hostile thread count must not multiply the pool beyond 64:
    gram's group count grows as M shrinks (ACCUMULATORS // 8M²)."""
    seen = []
    real = _design.ThreadPoolExecutor
    monkeypatch.setattr(
        _design, "ThreadPoolExecutor", lambda w: seen.append(w) or real(w)
    )
    monkeypatch.setattr(_design, "n_threads", lambda: 10**9)
    monkeypatch.setattr(_design, "GROUP_ROWS", 10)
    _, X, _ = data(700)
    gam = LinearGAM(s(0) + s(1))
    gam._validate_data_dep_params(X)
    design = gam._design(X)
    design.gram(np.ones(len(X)))
    assert seen and max(seen) <= 64

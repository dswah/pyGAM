"""ti() tests: the pure tensor-product interaction (#307).

Contract: ti's column space is the tensor of the marginal penalty
RANGE spaces - main-effect directions (constant, linear, and every
function whose other-factor component is constant or linear) are
excluded, so the interaction cannot compete with explicit main-effect
terms; the penalty is the te penalty conjugated into that subspace
(positive definite there, no identifiability constraint); n_coefs is
the rank product; the term survives the save/load archive round-trip
under its own registry name.
"""

import zlib

import numpy as np
import pytest

from origam import LinearGAM, s, te, ti


def _fixture(n=1200, seed=7):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    f1 = np.sin(2 * np.pi * x1)
    f2 = 0.3 + 1.2 * x2  # linear: in s(1)'s null space, outside the ti span
    g = 8.0 * (x1 - 0.5) * (x2 - 0.5)
    y = f1 + f2 + g + rng.normal(0, 0.1, n)
    return np.column_stack([x1, x2]), y, f1, f2, g


def test_ti_excludes_main_effect_directions():
    """Structural gates: a zero-mean pure main effect is representable
    in the te span and excluded from the ti span; n_coefs pins the
    removed null directions."""
    X, _, _, _, _ = _fixture(200)
    t_te = te(0, 1)
    t_te.compile(X)
    t_ti = ti(0, 1)
    t_ti.compile(X)

    k = 10  # the default marginal n_splines
    assert (
        t_te.n_coefs == k * k - 1
    )  # the te span keeps the constant; its sum-to-zero removes one
    assert t_ti.n_coefs == (k - 2) * (
        k - 2
    )  # the null directions (constant+linear per marginal) removed

    B_te = t_te.build_columns(X).toarray()
    B_ti = t_ti.build_columns(X).toarray()
    # a pure main effect is representable in the te span (the additive
    # structure te retains modulo its tensor sum-to-zero) and excluded
    # from the ti span (the range projection annihilates every
    # function whose "other-factor" component is constant or linear)
    psi = np.sin(2 * np.pi * X[:, 0])
    res_te = np.linalg.lstsq(B_te, psi, rcond=None)[1][-1] / np.linalg.norm(psi)
    res_ti = np.linalg.lstsq(B_ti, psi, rcond=None)[1][-1] / np.linalg.norm(psi)
    assert res_te < 0.005, res_te
    assert res_ti > 0.05, res_ti


def test_ti_separation_recovery():
    """With explicit main effects, the ti model recovers f1, f2 and
    the pure interaction separately (the component recovery the te
    construction cannot guarantee)."""
    X, y, f1, f2, g = _fixture()
    gam = LinearGAM(s(0) + s(1) + ti(0, 1)).gridsearch(X, y, progress=False)

    grid1 = np.linspace(0, 1, 200)
    # evaluate the main effects at the interaction's zero-slice
    # (x_other = 0.5, where g = 8*(x1-0.5)*(x2-0.5) vanishes)
    X0 = np.column_stack([grid1, np.full(200, 0.5)])
    X1s = np.column_stack([np.full(200, 0.5), grid1])
    pd0 = gam.partial_dependence(0, X=X0).ravel()
    pd1 = gam.partial_dependence(1, X=X1s).ravel()
    corr0 = np.corrcoef(pd0, np.sin(2 * np.pi * grid1))[0, 1]
    corr1 = np.corrcoef(pd1, 0.3 + 1.2 * grid1)[0, 1]
    # measured under the selected smoothing: 0.997 / 0.975 - the
    # penalized component split bounds the exact recovery (the space
    # exclusion itself is pinned exactly by the structural test)
    assert corr0 > 0.95, corr0
    assert corr1 > 0.95, corr1

    mg = gam.generate_X_grid(2, meshgrid=True)
    pd_int = gam.partial_dependence(2, X=mg, meshgrid=True)
    g_true = 8.0 * (mg[0] - 0.5) * (mg[1] - 0.5)
    corr_int = np.corrcoef(np.ravel(pd_int), np.ravel(g_true))[0, 1]
    # 0.975 measured: the smoothing bias on the saddle bounds the
    # recovery under the selected smoothing parameters
    assert corr_int > 0.95, corr_int


def test_ti_save_load_roundtrip(tmp_path):
    """A fitted ti model survives the archive round-trip: the term
    dispatches back to TiTerm (its own registry name), the projectors
    are recomputed lazily, and the predictions match."""
    X, y, *_ = _fixture(400)
    gam = LinearGAM(s(0) + s(1) + ti(0, 1)).gridsearch(X, y, progress=False)
    path = tmp_path / "model.gam"
    gam.save(path)

    loaded = LinearGAM.load(path)
    ti_terms = [t for t in loaded.terms if type(t).__name__ == "TiTerm"]
    assert len(ti_terms) == 1
    assert loaded.terms.n_coefs == gam.terms.n_coefs
    assert np.allclose(loaded.predict(X), gam.predict(X))


def test_ti_rejects_constraints():
    """Sign constraints act on the raw kron coefficients, which the
    range projection does not preserve - rejected, not silently
    wrong."""
    X, y, *_ = _fixture(200)
    with pytest.raises(NotImplementedError):
        LinearGAM(s(0) + s(1) + ti(0, 1, constraints="monotonic_inc")).fit(X, y)


def test_range_q_does_not_depend_on_which_lambda_ran_first():
    """ADR-010: the gridsearch compiles once and _range_Q_ stays cached
    from whichever candidate ran first, while a plain refit recomputes
    it at every fit's lam. "lam does not change the projection" is only
    mathematical: within a degenerate eigenvalue cluster the basis is
    arbitrary, and LAPACK returns a different one for lam*S than for S -
    on this penalty, lam 3.6838600274321243 vs 1000 flipped the basis by
    1.37 (the scenario-96 default of the differential oracle). lam is
    therefore left out of the matrix given to eigh, and the cached Q
    must be identical across lam."""
    X, _, _, _, _ = _fixture(400)
    t = ti(0, 1, n_splines=[5, 8])
    t.compile(X)
    for m in t._terms:
        m.lam = [1000.0]
    t._range_Q_ = None
    t._compute_range_q()
    Q_last = [Q.toarray() for Q in t._range_Q_]
    for lam in (3.6838600274321243, 0.1, 10.0):
        for m in t._terms:
            m.lam = [lam]
        t._range_Q_ = None
        t._compute_range_q()
        for Q_first, Q_ref in zip(t._range_Q_, Q_last):
            Q_first = Q_first.toarray()
            assert Q_first.shape == Q_ref.shape
            assert np.abs(Q_first - Q_ref).max() < 1e-10, lam


@pytest.fixture
def lapack(monkeypatch):
    """A LAPACK that uses the freedom it has.

    An eigenvector is defined up to its sign. macOS Accelerate changes signs
    when the matrix changes by one rounding (lam * S for another lam), and
    another library makes other choices: that is `lapack["host"]`. The same
    matrix on the same host always gives the same signs.
    """
    eigh, state = np.linalg.eigh, {"host": 0}

    def signed(a, *args, **kwargs):
        w, V = eigh(a, *args, **kwargs)
        rng = np.random.default_rng(
            [zlib.crc32(np.asarray(a).tobytes()), state["host"]]
        )
        return w, V * rng.choice([-1.0, 1.0], size=V.shape[1])

    monkeypatch.setattr(np.linalg, "eigh", signed)
    return state


def _searched():
    X, y, *_ = _fixture(400)
    gam = LinearGAM(s(0) + s(1) + ti(0, 1))
    return gam.gridsearch(X, y, lam=[0.01, 1.0, 100.0], progress=False), X, y


def test_gridsearch_predicts_with_the_basis_it_fitted(lapack):
    """Every candidate was fitted on the design of a probe, compiled at another
    lam, then predicted with its own basis: as soon as the signs differed, the
    predictions had nothing to do with the fit."""
    gam, X, y = _searched()
    fitted = gam.statistics_["loglikelihood"]
    assert gam.loglikelihood(X, y) == pytest.approx(fitted, rel=1e-6)


def test_the_basis_is_the_same_for_every_lam(lapack):
    """Bit for bit: scaling lam away is not enough, lam * S / max(lam * S)
    still moves by one rounding. sample() reads refits that chose another lam
    through the basis of the original model."""
    X, *_ = _fixture(200)
    bases = []
    for lam in np.geomspace(0.01, 1000.0, 20):
        t = ti(0, 1, lam=lam)
        t.compile(X)
        bases.append(np.stack([Q.toarray() for Q in t._range_Q_]))
    assert all(np.array_equal(Q, bases[0]) for Q in bases)


def test_a_saved_model_predicts_the_same_on_another_host(lapack, tmp_path):
    gam, X, y = _searched()
    path = tmp_path / "model.gam"
    gam.save(path)
    expected = gam.predict(X)
    assert np.array_equal(LinearGAM.load(path).predict(X), expected)
    lapack["host"] = 1
    assert np.array_equal(LinearGAM.load(path).predict(X), expected)

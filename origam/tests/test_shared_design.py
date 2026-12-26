"""Several fits on one X share the design, its products and the statistics."""

import pickle

import numpy as np
import pytest

from origam import LinearGAM, LogisticGAM, PoissonGAM, s
from origam._design import Design
from origam.origam import GAM, _fit_gridsearch_candidate

LAM = [0.1, 1.0, 10.0, 100.0]


def data(n=500):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 0]) + X[:, 1]


@pytest.fixture
def count(monkeypatch):
    """Number of calls of the expensive steps."""
    calls = {}

    def spy(owner, name):
        original = getattr(owner, name)
        calls[name] = 0

        def wrapper(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    spy(GAM, "_design")
    spy(GAM, "_estimate_p_values")
    spy(Design, "gram")
    spy(Design, "r_factor")
    return calls


def same_model(one, other):
    assert set(one.statistics_) == set(other.statistics_)
    np.testing.assert_allclose(one.coef_, other.coef_, rtol=1e-7)
    for key in ("edof", "GCV", "UBRE", "AIC", "AICc", "loglikelihood", "scale"):
        if one.statistics_[key] is not None:
            assert one.statistics_[key] == pytest.approx(other.statistics_[key]), key
    for key in ("cov", "se", "edof_per_coef"):
        np.testing.assert_allclose(
            one.statistics_[key], other.statistics_[key], rtol=1e-6, atol=1e-12
        )


def test_gaussian_gridsearch_needs_one_product(count):
    """Constant working weights: X'WX and its factor do not depend on lam."""
    rng, X, y = data()
    best = LinearGAM(s(0) + s(1)).gridsearch(
        X, y + rng.normal(0, 0.1, len(y)), lam=LAM, progress=False
    )
    assert count["_design"] == 1
    assert count["gram"] == 1
    assert count["r_factor"] == 1
    assert count["_estimate_p_values"] == 1  # the winner only
    assert "p_values" in best.statistics_


@pytest.mark.parametrize("objective", ["auto", "AIC"])
@pytest.mark.parametrize("model", [LinearGAM, PoissonGAM, LogisticGAM])
def test_gridsearch_winner_is_a_complete_model(model, objective):
    rng, X, eta = data()
    y = {
        LinearGAM: eta + rng.normal(0, 0.1, len(eta)),
        PoissonGAM: rng.poisson(np.exp(eta)),
        LogisticGAM: (eta + rng.normal(0, 1, len(eta)) > 0.5).astype(int),
    }[model]
    settings = {"tol": 1e-10, "max_iter": 200}
    best = model(s(0) + s(1), **settings).gridsearch(
        X, y, lam=LAM, objective=objective, progress=False
    )
    lam = float(np.ravel(best.lam)[0])
    same_model(best, model(s(0) + s(1), lam=lam, **settings).fit(X, y))
    assert best._score_only is None
    assert not hasattr(best, "_final_state")


def test_gridsearch_scores_are_complete_models():
    """return_scores=True hands every candidate to the caller."""
    rng, X, eta = data()
    scores = LinearGAM(s(0)).gridsearch(
        X, eta, lam=LAM, progress=False, return_scores=True
    )
    assert all("p_values" in gam.statistics_ for gam in scores)


def test_workers_do_not_send_the_design_back():
    rng, X, y = data(20_000)
    probe = LinearGAM(s(0) + s(1))
    probe._validate_data_dep_params(X)
    design = probe._design(X)
    probe._score_only = "GCV"
    result = _fit_gridsearch_candidate(
        probe, X, y, None, {"lam": 1.0}, design, None, "GCV"
    )
    assert len(pickle.dumps(result)) < 0.5 * len(pickle.dumps(design))

"""pyGAM Model Clases"""

import html
import importlib.metadata
import json
import numbers
import warnings
import zipfile
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import scipy as sp
from progressbar import ProgressBar
from scipy import (
    optimize,
    stats,  # noqa: F401
)

from origam._design import Design
from origam.callbacks import (
    CALLBACKS,  # noqa: F401
    Accuracy,  # noqa: F401
    CallBack,  # noqa: F401
    Coef,  # noqa: F401
    Deviance,  # noqa: F401
    Diffs,  # noqa: F401
    validate_callback,  # noqa: F401
)
from origam.core import Core
from origam.distributions import (
    DISTRIBUTIONS,  # noqa: F401
    AsymmetricLaplaceDist,  # noqa: F401
    BinomialDist,  # noqa: F401
    Distribution,  # noqa: F401
    GammaDist,  # noqa: F401
    InvGaussDist,  # noqa: F401
    NegativeBinomialDist,  # noqa: F401
    NormalDist,  # noqa: F401
    PoissonDist,  # noqa: F401
    TDist,  # noqa: F401
    TweedieDist,  # noqa: F401
)
from origam.links import (
    LINKS,  # noqa: F401
    IdentityLink,  # noqa: F401
    InverseLink,  # noqa: F401
    InvSquaredLink,  # noqa: F401
    Link,  # noqa: F401
    LogitLink,  # noqa: F401
    LogLink,  # noqa: F401
)
from origam.penalties import (  # noqa: F401
    CONSTRAINTS,
    PENALTIES,
    concave,  # noqa: F401
    convex,  # noqa: F401
    derivative,  # noqa: F401
    l2,  # noqa: F401
    monotonic_dec,  # noqa: F401
    monotonic_inc,  # noqa: F401
    none,  # noqa: F401
    wrap_penalty,  # noqa: F401
)
from origam.sparse_core import solve_normal_equations
from origam.terms import (  # noqa: F401  # noqa: F401  # noqa: F401  # noqa: F401  # noqa: F401
    FactorTerm,
    Intercept,
    LinearTerm,
    MetaTermMixin,  # noqa: F401
    SplineTerm,
    TensorTerm,
    Term,  # noqa: F401
    TermList,  # noqa: F401
    f,
    intercept,
    l,
    s,
    te,
)
from origam.utils import (
    NotPositiveDefiniteError,
    OptimizationError,
    TablePrinter,
    b_spline_basis,  # noqa: F401
    check_array,
    check_lengths,
    check_param,
    check_X,
    check_X_y,
    check_y,
    cholesky,
    combine,
    flatten,
    isiterable,
    load_diagonal,
    sig_code,
    space_row,
)

EPS = np.finfo(np.float64).eps  # machine epsilon

_P_VALUE_CAVEAT = (
    "WARNING: p-values calculated in this manner behave correctly for un-penalized models or models with\n"  # noqa: E501
    "         known smoothing parameters, but when smoothing parameters have been estimated, the p-values\n"  # noqa: E501
    "         are typically lower than they should be, meaning that the tests reject the null too readily."
)


def _jsonable(value):
    """Convert numpy containers/scalars into json-serializable python types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _collect_knots(terms):
    """Collect per-term compiled edge knots and data-derived n_splines,
    recursively.

    n_splines is data-derived for factor terms (the level count) and
    must be restored for the coefficient layout to match the saved
    coefficients.
    """
    state = []
    for term in terms:
        if hasattr(term, "_terms"):
            state.append(_collect_knots(term._terms))
        else:
            knots = getattr(term, "edge_knots_", None)
            n_splines = getattr(term, "n_splines", None)
            state.append(
                {
                    "edge_knots": (
                        None if knots is None else np.asarray(knots).tolist()
                    ),
                    "n_splines": None if n_splines is None else int(n_splines),
                }
            )
    return state


def _collect_sum_to_zero(terms):
    """Collect per-term compiled sum-to-zero transforms as sparse
    triplets (None where absent), recursively (#530).

    The transform has exactly two nonzeros per column, but a
    high-cardinality factor's m can be huge and data-controlled:
    persisting the dense m x (m-1) matrix would materialize O(m^2)
    memory in save()/load() (measured-class: 50k levels -> ~20 GB);
    the triplets are O(nnz) = O(m). Tensor terms persist their OWN
    transform alongside their marginals'.
    """
    state = []
    for term in terms:
        if hasattr(term, "_terms"):
            own = getattr(term, "_sum_to_zero_Z_", None)
            if own is None:
                own_state = None
            else:
                own_c = own.tocsc()
                own_state = {
                    "shape": [int(own_c.shape[0]), int(own_c.shape[1])],
                    "data": own_c.data.tolist(),
                    "indices": own_c.indices.tolist(),
                    "indptr": own_c.indptr.tolist(),
                }
            # ONE element per term: the tensor's own transform plus its
            # marginals' states
            state.append(
                {"own": own_state, "marginals": _collect_sum_to_zero(term._terms)}
            )
        else:
            Z = getattr(term, "_sum_to_zero_Z_", None)
            if Z is None:
                state.append(None)
                continue
            Zc = Z.tocsc()
            state.append(
                {
                    "shape": [int(Zc.shape[0]), int(Zc.shape[1])],
                    "data": Zc.data.tolist(),
                    "indices": Zc.indices.tolist(),
                    "indptr": Zc.indptr.tolist(),
                }
            )
    return state


def _collect_range_q(terms):
    """Collect the range bases of the ti terms (None for the other terms).

    They are eigenvectors: another LAPACK may give them other signs, and the
    saved coefficients would then be read with the wrong basis.
    """
    state = []
    for term in terms:
        bases = getattr(term, "_range_Q_", None)
        state.append(None if bases is None else [Q.toarray().tolist() for Q in bases])
    return state


def _restore_range_q(terms, state):
    """Assign saved range bases back onto (reconstructed) ti terms."""
    for term, bases in zip(terms, state, strict=True):
        if bases is None:
            continue
        bases = [sp.sparse.csc_array(np.asarray(Q, dtype=float)) for Q in bases]
        if [Q.shape[0] for Q in bases] != [t.n_coefs for t in term._terms]:
            raise ValueError("archive is inconsistent: range bases of a ti term")
        term._range_Q_ = bases


def _restore_sum_to_zero(terms, state):
    """Assign saved sum-to-zero transforms back onto (reconstructed)
    terms (#530), validating the shape against the term's raw size.
    Tensor transforms re-suppress their marginals (compile-time flag);
    marginal transforms under a tensor transform are rejected - fit-time
    compile guarantees that state unreachable, and honoring it would
    misalign the coefficient layout.
    """
    for term, Z in zip(terms, state, strict=True):
        if hasattr(term, "_terms"):
            if Z is None:
                continue
            own_state = Z["own"]
            if own_state is not None:
                term._sum_to_zero_Z_ = _triplets_to_csc(
                    own_state, (term._raw_coef_size(), term._raw_coef_size() - 1)
                )
            for t in term._terms:
                t._suppress_sum_to_zero = True
            _restore_marginal_sum_to_zero(term, Z["marginals"])
        elif Z is not None:
            term._sum_to_zero_Z_ = _triplets_to_csc(
                Z, (term._raw_coef_size(), term._raw_coef_size() - 1)
            )


def _restore_marginal_sum_to_zero(tensor_term, marginal_states):
    """Restore the marginals' own transforms of a tensor, rejecting any
    marginal transform (fit-time compile guarantees marginals of a
    transformed tensor are suppressed and Z-free).
    """
    for t, ms in zip(tensor_term._terms, marginal_states, strict=True):
        if ms is not None:
            raise ValueError(
                "archive is inconsistent: a marginal sum-to-zero "
                "transform under a tensor-level transform"
            )


def _triplets_to_csc(state, expected_shape):
    arr = sp.sparse.csc_array(
        (
            np.asarray(state["data"]),
            np.asarray(state["indices"]),
            np.asarray(state["indptr"]),
        ),
        shape=tuple(state["shape"]),
    )
    if arr.shape != tuple(expected_shape):
        raise ValueError(
            f"archive is inconsistent: sum-to-zero transform shape "
            f"{arr.shape} for expected {tuple(expected_shape)}"
        )
    return arr


def _restore_knots(terms, state):
    """Assign saved compiled edge knots and data-derived n_splines back
    onto (reconstructed) terms. Legacy archives carrying bare knot
    lists are handled for backwards compatibility.
    """
    for term, knots in zip(terms, state, strict=True):
        if hasattr(term, "_terms"):
            _restore_knots(term._terms, knots)
            continue
        if isinstance(knots, dict):
            if knots.get("edge_knots") is not None:
                term.edge_knots_ = np.asarray(knots["edge_knots"])
            if knots.get("n_splines") is not None:
                term.n_splines = int(knots["n_splines"])
        elif knots is not None:
            term.edge_knots_ = np.asarray(knots)


def _edof_per_coef_from_svd(U1_full, V):
    """diag(V (U1'U1) V') without materializing any m x m product (#575).

    With M = U1_full @ V.T the diagonal of M'M is the squared column
    norm of M, so the diagonal is extracted in O(k x m) memory instead
    of chaining three m x m products.
    """
    M = U1_full.dot(V.T)
    return (M * M).sum(axis=0)


def _mask_small_singular_values(d, factor=np.sqrt(EPS)):
    """Invert a singular-value spectrum, zeroing near-singular entries (#25).

    Entries at or below ``d.max() * factor`` are treated as numerically
    zero: their inverse is set to exactly 0, capping the amplification
    of the pseudoinverse at 1/factor. Well-separated spectra pass
    through unchanged. mgcv applies the same cutoff (Wood, 2006).
    """
    cutoff = d.max() * factor
    return np.divide(1.0, d, out=np.zeros_like(d), where=d > cutoff)


# parameters whose value changes the model matrix (basis structure);
# gridsearch may reuse a single model matrix only when none of these
# are searched (#90, #107)
_MODEL_MAT_PARAMS = frozenset(
    {
        "terms",
        "fit_intercept",
        "feature",
        "dtype",
        "fit_linear",
        "fit_splines",
        "n_splines",
        "spline_order",
        "basis",
        "edge_knots_",
        "constraints",
    }
)


def _grid_touches_model_matrix(param_grids):
    """Whether any searched parameter changes the model matrix (#90, #107)."""
    for key in param_grids:
        if key in _MODEL_MAT_PARAMS:
            return True
    return False


def _fit_gridsearch_candidate(
    base, X, y, weights, param_grid, modelmat, warm_coef, objective
):
    """Fit one gridsearch candidate; run in a worker process for
    ``n_jobs > 1`` (#406, #124).

    Returns ``(gam, score)``, or ``None`` when the candidate fails with
    the same skip-on-(TypeError, ValueError) policy as the sequential
    path.
    """
    try:
        gam = deepcopy(base)
        gam.set_params(**param_grid)
        if warm_coef is not None:
            gam.set_params(coef_=warm_coef, force=True, verbose=False)
        gam.fit(X, y, weights=weights, _modelmat=modelmat)
    except (TypeError, ValueError) as error:
        msg = str(error) + "\non model with params:\n" + str(param_grid)
        msg += "\nskipping...\n"
        if base.verbose:
            warnings.warn(msg)
        return None
    if gam._score_only:  # 40 MB per candidate: the parent has its own
        del gam._final_state["design"]
    return gam, gam.statistics_[objective]


class GAM(Core, MetaTermMixin):
    """Generalized Additive Model.

    Parameters
    ----------
    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.

        For example:

        >>> GAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.

    callbacks : list of str or list of CallBack objects, optional
        Names of callback objects to call during the optimization loop.

    distribution : str or Distribution object, optional
        Distribution to use in the model.

    link : str or Link object, optional
        Link function to use in the model.

    fit_intercept : bool, optional
        Specifies if a constant (a.k.a. bias or intercept) should be
        added to the decision function.
        Note: the intercept receives no smoothing penalty.

    max_iter : int, optional
        Maximum number of iterations allowed for the solver to converge.

    tol : float, optional
        Tolerance for stopping criteria.

    verbose : bool, optional
        whether to show pyGAM warnings.

    Attributes
    ----------
    coef_ : array, shape (n_classes, m_features)
        Coefficient of the features in the decision function.
        If fit_intercept is True, then self.coef_[-1] will contain the bias.

    statistics_ : dict
        Dictionary containing model statistics like GCV/UBRE scores, AIC/c,
        parameter covariances, estimated degrees of freedom, etc.

    logs_ : dict
        Dictionary containing the outputs of any callbacks at each
        optimization loop.

        The logs are structured as ``{callback: [...]}``

    References
    ----------
    | Simon N. Wood, 2006
    | Generalized Additive Models: an introduction with R
    |
    | Hastie, Tibshirani, Friedman
    | The Elements of Statistical Learning
    | http://www.stat.ucla.edu/~ywu/research/documents/BOOKS/ElementsLearningII.pdf

    | Paul Eilers, Brian Marx, and Maria Durbán, 2015
    | Twenty years of P-splines
    | https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content
    """

    def __init__(
        self,
        terms="auto",
        max_iter=100,
        tol=1e-4,
        distribution="normal",
        link="identity",
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        gamma=1.4,
        **kwargs,
    ):
        self.max_iter = max_iter
        self.tol = tol
        self.distribution = distribution
        self.link = link
        self.callbacks = callbacks
        self.verbose = verbose
        # variance-inflation factor exaggerating EDoF in GCV/UBRE (#76)
        self.gamma = gamma
        self.terms = TermList(terms) if isinstance(terms, Term) else terms
        self.fit_intercept = fit_intercept

        # collect plural kwargs: they are distributed after the internal
        # settings below, once _term_location is available (#230)
        plural_kwargs = {}
        for k, v in kwargs.items():
            if k not in self._plural:
                raise TypeError(f"__init__() got an unexpected keyword argument {k}")
            plural_kwargs[k] = v

        # internal settings
        self._constraint_lam = 1e9  # regularization intensity for constraints
        self._constraint_l2 = 1e-3  # diagonal loading to improve conditioning
        self._constraint_l2_max = 1e-1  # maximum loading
        # self._opt = 0 # use 0 for numerically stable optimizer, 1 for naive
        self._term_location = "terms"  # for locating sub terms
        # self._include = ['lam']

        # batch plural kwargs: distribute all of them, then validate each
        # term once against the final state (#230). Runs after
        # _term_location is set so _has_terms() can find the sub-terms;
        # with terms='auto' the plurals are stored on the model and moved
        # onto the terms in _validate_data_dep_params, as before
        if plural_kwargs:
            # recorded on both paths: with explicit terms the plurals ride
            # inside _terms_init, with auto/None terms they are restored by
            # get_params() after fit moves them onto the terms (#478)
            self._plurals_init = dict(plural_kwargs)
            if self._has_terms():
                self._set_plurals(plural_kwargs)
            else:
                for k, v in plural_kwargs.items():
                    setattr(self, k, v)

        # sklearn estimators must not mutate constructor params: get_params()
        # reports the fully-resolved constructor spec (plurals included) via
        # _terms_init, and fit-time resolution (compile) works on a copy
        # (#478). Keeping _terms_init as the received object also satisfies
        # sklearn's clone() identity round-trip.
        self._terms_init = self.terms
        self.terms = deepcopy(self.terms)

        # call super and exclude any variables
        super(GAM, self).__init__()

    # @property
    # def lam(self):
    #     if self._has_terms():
    #         return self.terms.lam
    #     else:
    #         return self._lam
    #
    # @lam.setter
    # def lam(self, value):
    #     if self._has_terms():
    #         self.terms.lam = value
    #     else:
    #         self._lam = value

    @property
    def _is_fitted(self):
        """Simple way to check if the GAM has been fitted.

        Parameters
        ----------
        None

        Returns
        -------
        bool : whether or not the model is fitted
        """
        return hasattr(self, "coef_")

    def __sklearn_tags__(self):
        """sklearn >= 1.6 estimator tags protocol (#481, #422).

        scikit-learn is imported lazily: it stays an optional dependency,
        and this method is only invoked by sklearn itself.
        """
        from sklearn.utils import RegressorTags, Tags, TargetTags

        return Tags(
            estimator_type="regressor",
            target_tags=TargetTags(required=True),
            regressor_tags=RegressorTags(),
        )

    def get_params(self, deep=False):
        """
        Returns the model's user-facing parameters.

        ``terms`` is reported as the constructor specification (kept pristine
        in ``_terms_init``) rather than the data-resolved state, and plural
        parameters survive fit's move onto the terms via ``_plurals_init``,
        so sklearn's clone() rebuilds the configured, un-fitted model (#478).
        """
        params = super(GAM, self).get_params(deep=deep)
        if "terms" in params and hasattr(self, "_terms_init"):
            params["terms"] = self._terms_init
        for k, v in getattr(self, "_plurals_init", {}).items():
            params.setdefault(k, v)
        return params

    def set_params(self, deep=False, force=False, **parameters):
        """
        Sets the model's parameters.

        ``terms`` accepts a Term, a TermList or ``'auto'``; both the
        constructor specification and the working terms are updated, so the
        change is visible to get_params()/clone() (#478).
        """
        if "terms" in parameters:
            terms = parameters["terms"]
            if isinstance(terms, Term):
                parameters["terms"] = TermList(terms)
            self._terms_init = deepcopy(parameters["terms"])
            self.terms = deepcopy(parameters["terms"])
            parameters = {k: v for k, v in parameters.items() if k != "terms"}
            if not parameters:
                return self
        plural_updates = {k: v for k, v in parameters.items() if k in self._plural}
        if plural_updates:
            # keep the constructor-spec snapshot in sync so get_params()
            # reports the effective configuration after fit (#478)
            self._plurals_init = {
                **getattr(self, "_plurals_init", {}),
                **plural_updates,
            }
        return super(GAM, self).set_params(deep=deep, force=force, **parameters)

    def _validate_params(self):
        """Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # fit_intercept
        if not isinstance(self.fit_intercept, bool):
            raise ValueError(
                f"fit_intercept must be type bool, but found {self.fit_intercept.__class__}"
            )

        # gamma: fail before fitting rather than mid-statistics (#76)
        if not isinstance(self.gamma, numbers.Real) or isinstance(self.gamma, bool):
            raise ValueError(
                f"gamma must be a real number >= 1, but found {self.gamma!r}"
            )
        if self.gamma < 1:
            raise ValueError(
                f"gamma scaling should be greater than 1, but found gamma = {self.gamma}"
            )

        # terms
        if (self.terms != "auto") and not (
            isinstance(self.terms, (TermList, Term, type(None)))
        ):
            raise ValueError(
                f"terms must be a TermList, but found terms = {self.terms}"
            )

        # max_iter
        self.max_iter = check_param(
            self.max_iter,
            param_name="max_iter",
            dtype="int",
            constraint=">=1",
            iterable=False,
        )

        # distribution
        if not (
            (self.distribution in DISTRIBUTIONS)
            or isinstance(self.distribution, Distribution)
        ):
            raise ValueError(f"unsupported distribution {self.distribution}")
        if self.distribution in DISTRIBUTIONS:
            self.distribution = DISTRIBUTIONS[self.distribution]()

        # link
        if not ((self.link in LINKS) or isinstance(self.link, Link)):
            raise ValueError(f"unsupported link {self.link}")
        if self.link in LINKS:
            self.link = LINKS[self.link]()

        # callbacks
        if not isiterable(self.callbacks):
            raise ValueError(f"Callbacks must be iterable, but found {self.callbacks}")

        if not all([c in CALLBACKS or isinstance(c, CallBack) for c in self.callbacks]):
            raise ValueError(f"unsupported callback(s) {self.callbacks}")
        callbacks = list(self.callbacks)
        for i, c in enumerate(self.callbacks):
            if c in CALLBACKS:
                callbacks[i] = CALLBACKS[c]()
        self.callbacks = [validate_callback(c) for c in callbacks]

    def _validate_data_dep_params(self, X, compile=True):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            containing the input dataset
        compile : bool
            False when the terms were already compiled on this X

        Returns
        -------
        None
        """
        n_samples, m_features = X.shape

        # terms
        if self.terms == "auto":
            # one numerical spline per feature
            self.terms = TermList(
                *[SplineTerm(feat, verbose=self.verbose) for feat in range(m_features)]
            )

        elif self.terms is None:
            # no terms
            self.terms = TermList()

        else:
            # user-specified
            self.terms = TermList(self.terms, verbose=self.verbose)

        # add intercept
        if self.fit_intercept:
            self.terms = self.terms + Intercept()

        if len(self.terms) == 0:
            raise ValueError("At least 1 term must be specified")

        # copy over things from plural
        remove = []
        for k, v in self.__dict__.items():
            if k in self._plural:
                setattr(self.terms, k, v)
                remove.append(k)
        for k in remove:
            delattr(self, k)

        if compile:
            self.terms.compile(X)

    def loglikelihood(self, X, y, weights=None):
        """
        Compute the log-likelihood of the dataset using the current model.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        y : array-like of shape (n, )
            containing target values
        weights : array-like of shape (n, ), optional
            containing sample weights

        Returns
        -------
        log-likelihood : np.array of shape (n, )
            containing log-likelihood scores
        """
        y = check_y(y, self.link, self.distribution, verbose=self.verbose)
        mu = self.predict_mu(X)

        if weights is not None:
            weights = np.array(weights).astype("f").ravel()
            weights = check_array(
                weights, name="sample weights", ndim=1, verbose=self.verbose
            )
            check_lengths(y, weights)
        else:
            weights = np.ones_like(y).astype("float64")

        return self._loglikelihood(y, mu, weights=weights)

    def _loglikelihood(self, y, mu, weights=None):
        """
        Compute the log-likelihood of the dataset using the current model.

        Parameters
        ----------
        y : array-like of shape (n,)
            containing target values
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs
        weights : array-like of shape (n, ), optional
            containing sample weights

        Returns
        -------
        log-likelihood : np.array of shape (n, )
            containing log-likelihood scores
        """
        return self.distribution.log_pdf(y=y, mu=mu, weights=weights).sum()

    def _linear_predictor(self, X=None, modelmat=None, b=None, term=-1):
        """Linear predictor
        compute the linear predictor portion of the model
        ie multiply the model matrix by the spline basis coefficients.

        Parameters
        ----------
        at least 1 of (X, modelmat)
            and
        at least 1 of (b, term)

        X : array-like of shape (n_samples, m_features) or None, optional
            containing the input dataset
            if None, will attempt to use modelmat

        modelmat : array-like or None, optional
            contains the spline basis for each feature evaluated at the input
            values for each feature, ie model matrix
            if None, will attempt to construct the model matrix from X

        b : array-like or None, optional
            contains the spline coefficients
            if None, will use current model coefficients

        term : int, optional
                  feature for which to compute the linear prediction
                  if -1, will compute for all features

        Returns
        -------
        lp : np.array of shape (n_samples, )
        """
        if modelmat is None:
            modelmat = self._modelmat(X, term=term)
        if b is None:
            b = self.coef_[self.terms.get_coef_indices(term)]
        return modelmat.dot(b).flatten()

    def predict_mu(self, X, offset=None):
        """
        Predict expected value of target given model and input X

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features),
            containing the input dataset
        offset : array-like of shape (n_samples, ) or None, optional
            an offset added to the linear predictor before the
            inverse link (the fitted offset is not stored; pass it at
            prediction time)

        Returns
        -------
        y : np.array of shape (n_samples, )
            containing expected values under the model
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )

        lp = self._term_design(X).dot(self.coef_)
        if offset is not None:
            lp = lp + np.asarray(offset, dtype=float).ravel()
        return self.link.mu(lp, self.distribution)

    def predict(self, X, offset=None):
        """
        Predict expected value of target given model and input X
        often this is done via expected value of GAM given input X.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        offset : array-like of shape (n_samples, ) or None, optional
            an offset added to the linear predictor before the
            inverse link

        Returns
        -------
        y : np.array of shape (n_samples, )
            containing predicted values under the model
        """
        return self.predict_mu(X, offset=offset)

    def lpmatrix(self, X):
        """The linear-prediction matrix (#313).

        The model matrix built from the compiled fitted state - the
        same matrix PIRLS consumed - such that the linear predictor is

            lpmatrix(X) @ coef_

        and predict_mu(X) applies the link to that product. This
        mirrors mgcv's predict(type="lpmatrix") and enables
        out-of-model computation on the coefficient scale, e.g.
        derivatives via finite-difference rows of the matrix.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
          containing the input dataset

        Returns
        -------
        sparse CSC array of shape (n_samples, n_coefs)
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")
        return self._modelmat(X)

    def _modelmat(self, X, term=-1):
        """
        Builds a model matrix, B, out of the spline basis for each feature.

        B = [B_0, B_1, ..., B_p]

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        term : int, optional
            term index for which to compute the model matrix
            if -1, will create the model matrix for all features

        Returns
        -------
        modelmat : sparse matrix of len n_samples
            containing model matrix of the spline basis for selected features
        """
        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )

        return self.terms.build_columns(X, term=term)

    def _term_design(self, X, term=-1):
        """The design of the model, or of one term, evaluated on the fly."""
        terms = self.terms if term == -1 else [self.terms[term]]
        return Design(terms, X, store=False)

    def _design(self, X, chunk_size=None):
        """The structured model matrix of X (origam/_design.py).

        With ``chunk_size`` the basis is re-evaluated chunk by chunk at every
        pass instead of being stored.
        """
        if chunk_size is None:
            return Design(self.terms, X)
        return Design(self.terms, X, store=False, rows=chunk_size)

    def _cholesky(self, A, **kwargs):
        """
        Method to handle potential problems with the cholesky decomposition.

        will try to increase L2 regularization of the penalty matrix to
        do away with non-positive-definite errors

        Parameters
        ----------
        A : np.array

        Returns
        -------
        np.array
        """
        # create appropriate-size diagonal matrix
        if sp.sparse.issparse(A):
            diag = sp.sparse.eye(A.shape[0])
        else:
            diag = np.eye(A.shape[0])

        constraint_l2 = self._constraint_l2
        while constraint_l2 <= self._constraint_l2_max:
            try:
                L = cholesky(A, **kwargs)
                self._constraint_l2 = constraint_l2
                return L
            except NotPositiveDefiniteError:
                if self.verbose:
                    warnings.warn(
                        "Matrix is not positive definite. \n"
                        "Increasing l2 reg by factor of 10.",
                        stacklevel=2,
                    )
                A -= constraint_l2 * diag
                constraint_l2 *= 10
                A += constraint_l2 * diag

        raise NotPositiveDefiniteError("Matrix is not positive \ndefinite.")

    def _P(self):
        """
        Builds the GAM block-diagonal penalty matrix in quadratic form
        out of penalty matrices specified for each feature.

        each feature penalty matrix is multiplied by a lambda for that feature.
        the last feature is the intercept, if applicable.

        so for m features:
        P = block_diag[lam0 * P0, lam1 * P1, lam2 * P2, ... , lamm * Pm]

        Parameters
        ----------
        None

        Returns
        -------
        P : sparse CSC matrix containing the model penalties in quadratic form

        """
        return self.terms.build_penalties()

    def fit_fs(
        self, X, y, weights=None, max_iter=30, rtol=1e-2, max_lam=1e7, min_lam=1e-8
    ):
        """
        Fit with automatic per-term smoothing selection via the
        generalized Fellner-Schall update (Wood & Fasiolo 2017,
        update (3), with the scale re-estimated each fit).

        Each PIRLS fit at the current lambdas is followed by a
        closed-form update per penalized term:

            lam_j <- phi_hat * (rank_j - lam_j * tr(A^-1 S_j))
                     / (beta' S_j beta)

        with A = N + S_lambda the penalized information at the fit, S_j
        the term's conjugated penalty at unit lambda, rank_j its number
        of positive eigenvalues (tr(S_lambda^- S_j) = rank_j / lam_j,
        Wood & Fasiolo 2017, Theorem 2 proof), phi_hat the squared
        scale re-estimated by each PIRLS fit, and beta' S_j beta the
        term's wiggliness. The bracket is non-negative (Wood & Fasiolo
        2017, Theorem 1). The update is clipped to [min_lam, max_lam]
        and iterated with PIRLS refits until the largest relative
        lambda change drops below rtol or max_iter is reached (a
        warning is issued on exhaustion). No step length control is
        applied (the paper's plain iteration).

        Re-estimating the scale each fit makes the loop optimize the
        profiled restricted likelihood - the same criterion as mgcv's
        method="REML". The phi = 1 statistics_["REML"] ranks lambdas
        slightly differently; the two conventions agree on the fixtures
        tested but not in general.

        Scope: single-penalty terms on Gaussian models with identity
        link. Multi-penalty terms (e.g. tensor products), terms with
        lam_bounds, and non-Gaussian or non-identity-link families
        raise NotImplementedError - use gridsearch there. Explicit
        term constraints are not included in the update's information
        matrix (same scope as the REML statistic). A singular
        penalized information matrix or a degenerate scale estimate
        stops the loop with a warning at the last consistent state.

        The number of outer iterations performed is stored in
        fs_n_iter_.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
          containing the input features
        y : array-like of shape (n_samples,)
          containing the target values
        weights : array-like of shape (n_samples,), optional
          containing sample weights
        max_iter : int
          maximum number of outer FS iterations
        rtol : float
          relative lambda change below which the loop declares
          convergence
        max_lam : float
          upper limit applied to the update (Wood & Fasiolo 2017:
          a pre-defined upper limit when the wiggliness is ~ 0)
        min_lam : float
          lower limit keeping lambda positive

        Returns
        -------
        self : the fitted GAM, with per-term lambdas optimized
        """
        if not (0 < min_lam <= max_lam) or not (rtol >= 0) or max_iter < 1:
            raise ValueError("require 0 < min_lam <= max_lam, rtol >= 0, max_iter >= 1")
        if not isinstance(self.distribution, NormalDist):
            raise NotImplementedError(
                "fit_fs implements the Gaussian update (Wood & Fasiolo "
                "2017, update (3)); use gridsearch for other families"
            )
        link_name = (
            self.link if isinstance(self.link, str) else type(self.link).__name__
        )
        if "identity" not in str(link_name).lower():
            raise NotImplementedError(
                "fit_fs requires the identity link; use gridsearch otherwise"
            )
        for term in self.terms:
            if term.isintercept:
                continue
            if len(term.lam) != 1:
                raise NotImplementedError(
                    "fit_fs optimizes one lambda per single-penalty term; "
                    "use gridsearch for multi-penalty terms"
                )
            if getattr(term, "lam_bounds", None) is not None:
                raise NotImplementedError(
                    "fit_fs does not support terms with lam_bounds"
                )

        with self._refits(X) as design:
            self._fellner_schall(
                X, y, weights, design, max_iter, rtol, max_lam, min_lam
            )
        return self

    def _fellner_schall(self, X, y, weights, design, max_iter, rtol, max_lam, min_lam):
        """The outer loop of fit_fs(); the design is shared by every refit."""
        self.fit(X, y, weights=weights, _modelmat=design)
        # the information X'WX does not depend on lambda: form it once
        if weights is None:
            w = np.ones(design.n)
        else:
            w = np.asarray(weights, dtype=float).ravel()
        N = design.gram(w)[0]
        self.fs_n_iter_ = 0
        for _ in range(max_iter):
            self.fs_n_iter_ += 1
            A = N + self._P().toarray()
            phi = self.statistics_["scale"] ** 2
            if not np.isfinite(phi) or phi <= 0:
                warnings.warn("fit_fs: degenerate scale estimate; stopping")
                break
            try:
                Ainv = np.linalg.solve(A, np.eye(A.shape[0]))
            except np.linalg.LinAlgError:
                warnings.warn("fit_fs: singular penalized information; stopping")
                break
            coef = np.asarray(self.coef_).ravel()

            offsets = np.cumsum([0] + [t.n_coefs for t in self.terms])
            updates = []
            for j, term in enumerate(self.terms):
                if term.isintercept:
                    continue
                saved = list(term.lam)
                term.lam = [1.0] * len(saved)
                try:
                    P_j = term.build_penalties()
                finally:
                    term.lam = saved
                S_j = P_j.toarray() if sp.sparse.issparse(P_j) else np.asarray(P_j)
                eigvals = np.linalg.eigvalsh(S_j)
                pmax = eigvals.max()
                rank_j = int((eigvals > 1e-10 * max(pmax, 1e-30)).sum())
                if rank_j == 0:
                    continue
                block = slice(offsets[j], offsets[j + 1])
                betaSb = float(coef[block] @ (S_j @ coef[block]))
                if betaSb <= 1e-12 * max(1.0, phi * rank_j):
                    updates.append((j, [max_lam]))
                    continue
                tr_AinvS = float(np.sum(Ainv[block, block] * S_j))
                # update (3), the profiled-sigma^2 form matching mgcv's
                # method="REML"; tr(S_lam^- S_j) = rank_j / lam_j
                # (Theorem 2 proof)
                ratio = phi * (rank_j - saved[0] * tr_AinvS) / betaSb
                if not np.isfinite(ratio):
                    continue
                updates.append((j, [float(np.clip(ratio, min_lam, max_lam))]))

            delta = 0.0
            for j, new in updates:
                old = self.terms[j].lam[0]
                delta = max(delta, abs(new[0] - old) / max(abs(old), min_lam))
            if not updates:
                warnings.warn("fit_fs: no admissible updates; stopping")
                break
            if delta < rtol:
                break
            old_lams = [(j, list(self.terms[j].lam)) for j, _ in updates]
            for j, new in updates:
                self.terms[j].lam = new
            try:
                self.fit(X, y, weights=weights, _modelmat=design)
            except (np.linalg.LinAlgError, NotPositiveDefiniteError):
                for j, old in old_lams:
                    self.terms[j].lam = old
                self.fit(X, y, weights=weights, _modelmat=design)
                warnings.warn("fit_fs: refit failed; restored previous lambdas")
                break
        else:
            warnings.warn("fit_fs did not converge in max_iter iterations")

    def _C(self):
        """
        Builds the GAM block-diagonal constraint matrix in quadratic form
        out of constraint matrices specified for each feature.

        behaves like a penalty, but with a very large lambda value, ie 1e6.

        Parameters
        ----------
        None

        Returns
        -------
        C : sparse CSC matrix containing the model constraints in quadratic form
        """
        return self.terms.build_constraints(
            self.coef_, self._constraint_lam, self._constraint_l2
        )

    def _pseudo_data(self, y, lp, mu):
        """
        Compute the pseudo data for a PIRLS iterations.

        Parameters
        ----------
        y : array-like of shape (n, )
            containing target data
        lp : array-like of shape (n, )
            containing linear predictions by the model
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs

        Returns
        -------
        pseudo_data : np.array of shape (n, )
        """
        return lp + (y - mu) * self.link.gradient(mu, self.distribution)

    def _W(self, mu, weights, y=None):
        """
        Compute the PIRLS weights for model predictions.

        TODO lets verify the formula for this.
        if we use the square root of the mu with the stable opt,
        we get the same results as when we use non-sqrt mu with naive opt.

        this makes me think that they are equivalent.

        also, using non-sqrt mu with stable opt gives very small edofs for even
        lam=0.001 and the parameter variance is huge. this seems strange to me.

        computed [V * d(link)/d(mu)] ^(-1/2) by hand and the math checks out as hoped.

        ive since moved the square to the naive pirls method to make the code modular.

        Parameters
        ----------
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs
        weights : array-like of shape (n_samples, )
            containing sample weights
        y = array-like of shape (n_samples, ) or None, optional
            the target values. required by distributions whose PIRLS
            weights depend on the residuals (the optional
            `irls_weights` hook, e.g. the t distribution); ignored by
            the exponential-family form otherwise

        Returns
        -------
        weights : sp..sparse array of shape (n_samples, n_samples)
        """
        if y is not None:
            robust = self.distribution.irls_weights(y, mu, weights)
            if robust is not None:
                return sp.sparse.diags(np.asarray(robust, dtype=float))
        return sp.sparse.diags(
            (
                self.link.gradient(mu, self.distribution) ** 2
                * self.distribution.V(mu=mu)
                * weights**-1
            )
            ** -0.5
        )

    def _mask(self, weights):
        """
        Identifies the mask at which the weights are
            greater than sqrt(machine epsilon)
        and
            not NaN
        and
            not Inf.


        Parameters
        ----------
        weights : array-like of shape (n, )
            containing weights in [0,1]

        Returns
        -------
        mask : boolean np.array of shape (n, ) of good weight values
        """
        mask = (np.abs(weights) >= np.sqrt(EPS)) * np.isfinite(weights)
        if mask.sum() == 0:
            raise OptimizationError(
                "PIRLS optimization has diverged.\n"
                + "Try increasing regularization, or specifying an initial value for self.coef_"  # noqa: E501
            )
        return mask

    def _initial_estimate(self, y, modelmat):
        """
        Makes an initial estimate for the model coefficients.

        For a LinearGAM we simply initialize to small coefficients.

        For other GAMs we transform the problem to the linear space
        and solve an unpenalized version.

        Parameters
        ----------
        y : array-like of shape (n, )
            containing target data
        modelmat : Design of shape (n, m)
            the structured model matrix

        Returns
        -------
        coef : array of shape (m, ) containing the initial estimate for the model
            coefficients

        Notes
        -----
            This method implements the suggestions in
            Wood, section 2.2.2 Geometry and IRLS convergence, pg 80
        """
        # do a simple initialization for LinearGAMs
        if isinstance(self, LinearGAM):
            n, m = modelmat.shape
            return np.ones(m) * np.sqrt(EPS)

        # transform the problem to the linear scale
        y = deepcopy(y).astype("float64")
        y[y == 0] += 0.01  # edge case for log link, inverse link, and logit link
        y[y == 1] -= 0.01  # edge case for logit link

        y_ = self.link.link(y, self.distribution)
        assert np.isfinite(y_).all(), (
            "transformed response values should be well-behaved."
        )

        # solve the linear problem
        N, rhs = modelmat.gram(np.ones(len(y)), y_)
        return np.linalg.solve(load_diagonal(N), rhs)

    def _legacy_coef(self, E, W, mm, z, mask, m, n):
        """Legacy dense QR+SVD coefficient draw - the fallback rung's
        solve, verbatim pre-M5 computation.
        """
        WB = W.dot(mm)  # common matrix product
        Q, R = np.linalg.qr(WB.toarray())

        if not np.isfinite(Q).all() or not np.isfinite(R).all():
            raise ValueError("QR decomposition produced NaN or Inf. Check X data.")

        # need to recompute the number of singular values
        min_n_m = np.min([m, n, mask.sum()])

        # SVD
        U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
        # invert, zeroing near-singular values (mgcv-style cutoff, #25)
        d_inv = _mask_small_singular_values(d)

        U1 = U[:min_n_m, :min_n_m]  # keep only top corner of U
        Vt_c = Vt[:min_n_m]
        d_inv_c = d_inv[:min_n_m]

        # update coefficients: coef = (V d^-1) U1' (Q' z), applied
        # on the fly (#575)
        A1 = Vt_c.T * d_inv_c
        pseudo_data = W.dot(z)  # the legacy path consumes W z
        return A1.dot(U1.T.dot(Q.T.dot(pseudo_data))).flatten()

    def _legacy_stats(self, E, W, mm, mask, m, n):
        """Legacy QR+SVD statistics (edof_per_coef, cov_base) - the
        square-root route that retains the covariance where the
        explicit normal matrix loses it (F1); the block-accumulated QR
        mechanics live in `_stats_from_blocks`.

        Parameters
        ----------
        E : np.array of shape (m, m)
            the penalty-side cholesky factor
        W : sparse matrix of shape (n, n)
            the pirls (square-root) weight matrix
        mm : sparse matrix of shape (n, m)
            the masked model matrix
        mask : boolean np.array of shape (n, )
            the row mask
        m : int
            number of coefficients
        n : int
            number of rows

        Returns
        -------
        edof_per_coef, cov_base, confound_bases
        """
        WB = W.dot(mm)  # sparse nxm
        # One QR on the full weighted design, densified once. The
        # block-accumulated QR (one np.linalg.qr per row block) corrupts
        # the heap under macOS Accelerate when fits repeat (gridsearch):
        # ~10 QR calls/fit across many candidates trip a layout-sensitive
        # segfault inside the Accelerate LAPACK QR, whereas a single
        # QR/fit stays under the threshold (verified by A/B against
        # test_gridsearch_memory: blocked 3/3 crash, one-shot 0/4). The
        # nxm dense transient is the documented F1 memory trade-off
        # (docs/benchmarks-baseline.md) - stability over the chunked-QR
        # memory win. A fit with chunk_size still streams blocks by
        # necessity and keeps the accumulation.
        return self._stats_from_blocks([WB.toarray()], m, E)

    def _stats_from_blocks(self, blocks, m, E):
        """SVD statistics from an iterable of dense weighted design row
        blocks: the block-accumulated QR (``R'R = sum B_i' B_i``, never
        materializing the full n x m design) followed by the legacy SVD
        tail. Called by ``_legacy_stats`` (a single block from the masked
        design, retained per ADR-009 while test_sparse_core.py exercises
        it); the SVD statistics are invariant to
        R's per-block sign conventions (U1'U1 and V absorb the signs).
        The rank bound is min(m, total block rows) - for the legacy
        one-block call identical to the legacy ``min(m, n, mask.sum())``
        since the masked block count cannot exceed n.

        Parameters
        ----------
        blocks : iterable of np.array of shape (block_i, m)
            weighted design row blocks
        m : int
            number of coefficients
        E : np.array of shape (m, m)
            the penalty-side cholesky factor

        Returns
        -------
        edof_per_coef, cov_base, confound_bases
        """
        R = None
        n_rows = 0
        for B in blocks:
            n_rows += B.shape[0]
            stacked = B if R is None else np.vstack([R, B])
            R = np.linalg.qr(stacked, mode="r")
        if R is None:
            # all rows masked out; unreachable from the single _legacy_stats
            # caller (fail-closed)
            raise ValueError("design matrix has no rows after masking")
        return self._stats_from_R(R, n_rows, m, E)

    def _stats_from_R(self, R, n_rows, m, E):
        """SVD tail of `_stats_from_blocks`: R'R is the weighted Gram matrix."""
        if not np.isfinite(R).all():
            raise ValueError("QR decomposition produced NaN or Inf. Check X data.")
        n_effective = int(min(m, n_rows))

        # SVD
        U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
        # invert, zeroing near-singular values (mgcv-style cutoff, #25)
        d_inv = _mask_small_singular_values(d)

        U1 = U[:n_effective, :n_effective]
        A1 = Vt[:n_effective].T * d_inv[:n_effective]
        edof_per_coef = _edof_per_coef_from_svd(U[:n_effective, :], Vt.T)
        cov_base = A1.dot(U1.T.dot(U1)).dot(A1.T)
        return edof_per_coef, cov_base, self._term_confound_bases(R)

    def _term_confound_bases(self, R):
        """Per-term identifiability confound bases (#163).

        The near-null directions of each term's residualized information
        - the Schur complement ``N_ii - N_ir N_rr+ N_ri`` of the weighted
        Gram (``R'R``), computed after column equilibration so the
        verdict is independent of the features' units - mapped back to
        original coordinates and orthonormalized. These are the
        coefficient directions the data cannot test *given the other
        terms*: exact confounds (a factor's indicators against the
        intercept), the spline constant against the intercept, and
        near-confounded / weakly data-supported directions. The
        sqrt(EPS) ridge in the covariance renders them spuriously
        estimable; _compute_p_value excludes them from the Wald score
        and reference df.

        Tolerance 0.08 on the equilibrated (correlation-scale)
        residual spectrum: a direction the other terms predict >= ~92%
        of is treated as untestable. Measured on the X1b fixtures
        (n=300): flagged directions at 0.046-0.052, kept directions at
        >= 0.124 (~1.6x margin on each side); fully-confounded 1x1
        blocks land at ~1e-16. The spectra are read off the inverse of
        the R factor itself, never off a pseudo-inverse of N_rr: near
        confounds among the *other* terms sit right at a pseudo-inverse
        cut-off, and a wrong rank there corrupts the verdict.
        Terms without a confound map to None, leaving their statistics
        untouched.
        """
        m = R.shape[1]
        d = np.linalg.norm(R, axis=0)
        d_inv = 1.0 / np.where(d > 0, d, 1.0)
        # One factorization for all the terms: the residualized information of
        # term i is the inverse of the i-th diagonal block of (R'R)^-1 = K K',
        # so its eigenvalues are 1 / sv^2 with sv the singular values of the rows
        # K_i. The 1e-8 ridge (1e-16 on the Gram scale) keeps K finite: an
        # exactly confounded direction shows up as sv ~ 1e8.
        ridged = np.linalg.qr(np.vstack([R * d_inv, 1e-8 * np.eye(m)]), mode="r")
        K = sp.linalg.solve_triangular(ridged, np.eye(m), check_finite=False)
        bases = []
        stop = 0
        for term in self.terms:
            start, stop = stop, stop + term.n_coefs
            if stop - start == m:  # a single term: nothing to confound it with
                bases.append(None)
                continue
            U, sv, _ = np.linalg.svd(K[start:stop], full_matrices=False)
            Z = U[:, sv**-2.0 <= 0.08]
            if not Z.shape[1]:
                bases.append(None)
                continue
            # congruent map back: v_orig in null(M_orig) iff D v in
            # null(M_eq), with M_orig = D M_eq D
            q, _ = np.linalg.qr(Z * d_inv[start:stop, None])
            bases.append(q)
        return bases

    def _pirls(self, X, Y, weights, modelmat=None, chunk_size=None, offset=None):
        """
        Performs stable PIRLS iterations to estimate GAM coefficients.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing input data
        Y : array-like of shape (n, )
            containing target data
        weights : array-like of shape (n, )
            containing sample weights
        modelmat : Design of shape (n, m), optional
            pre-built model matrix; built from ``X`` when omitted
            (gridsearch reuses one design across candidates, #90, #107)
        chunk_size : int, optional
            when set, re-evaluate the basis ``chunk_size`` rows at a time
            at every pass instead of storing it
        offset : array-like of shape (n, )
            the fitted offset, added to the linear predictor (zeros
            when absent)

        Returns
        -------
        None
        """
        design = modelmat
        if design is None:
            design = modelmat = self._design(X, chunk_size)
        n, m = design.shape

        # initialize GLM coefficients if model is not yet fitted
        if (
            not self._is_fitted
            or len(self.coef_) != self.terms.n_coefs
            or not np.isfinite(self.coef_).all()
        ):
            # initialize the model
            self.coef_ = self._initial_estimate(Y, design)

        assert np.isfinite(self.coef_).all(), (
            f"coefficients should be well-behaved, but found: {self.coef_}"
        )

        P = self._P()
        S = sp.sparse.diags(np.ones(m) * np.sqrt(EPS))  # improve condition
        # S += self._H # add any user-chosen minimum penalty to the diagonal

        # if we don't have any constraints, the penalty-side cholesky is
        # loop-invariant: computed once, as legacy did. It feeds only the
        # fallback SVD below; the constrained case recomputes it per
        # iteration because _cholesky escalates self._constraint_l2,
        # which _C() reads on the next iteration (legacy ordering)
        constrained = self.terms.hasconstraint
        if not constrained:
            E = self._cholesky(S + P, sparse=False, verbose=self.verbose)
            penalty = (S + P).toarray()

        diff = np.inf
        N = w2 = None

        for _ in range(self.max_iter):
            # recompute penalties/constraints when constraints are present
            if constrained:
                P = self._P()
                C = self._C()
                E = self._cholesky(S + P + C, sparse=False, verbose=self.verbose)
                penalty = (S + P + C).toarray()

            # forward pass
            y = Y.copy()  # callbacks may keep or change it
            # lp0 is the offset-free linear predictor: the pseudo-data
            # regression target for beta must not contain the offset
            # (the offset enters only through mu, hence the weights and
            # the residual term - the standard GLM offset IRLS)
            lp0 = design.dot(self.coef_)
            lp = lp0 + offset
            mu = self.link.mu(lp, self.distribution)
            W = self._W(mu, weights, y)  # create pirls weight matrix
            w = np.asarray(W.diagonal()).ravel()

            # check for weights == 0, nan, and update
            mask = self._mask(w)
            if not mask.all():
                y, lp0, lp, mu = y[mask], lp0[mask], lp[mask], mu[mask]
                W = sp.sparse.diags(w[mask])

            # log on-loop-start stats
            self._on_loop_start(vars())

            # M5 normal equations with the #25 mask (see origam.sparse_core);
            # the legacy dense QR+SVD below is the fallback rung
            z = self._pseudo_data(y, lp0, mu)
            # masked rows carry exact zeros: w and z may be nan or inf there
            w2_old, w2 = w2, np.zeros(n)
            w2[mask] = w[mask] ** 2
            wz = np.zeros(n)
            wz[mask] = w2[mask] * z
            if N is None or not np.array_equal(w2, w2_old):
                N, rhs = design.gram_cached(w2, wz)
            else:  # constant working weights (Gaussian, identity link)
                rhs = design.rmatvec(wz)

            solved = solve_normal_equations(N + penalty, rhs)
            if solved is None and chunk_size is not None:
                raise ValueError(
                    "the chunked fit failed to solve the penalized normal "
                    "equations; try the direct path (chunk_size=None)"
                )
            if solved is None:
                # fallback: the legacy dense path; E was computed above
                # with the legacy escalation ordering
                mm = np.concatenate(list(design.dense_blocks(np.ones(n))))
                coef_new = self._legacy_coef(
                    E,
                    sp.sparse.diags(w[mask]),
                    sp.sparse.csr_array(mm[mask]),
                    z,
                    mask,
                    m,
                    n,
                )
            else:
                coef_new = solved

            diff = np.linalg.norm(self.coef_ - coef_new) / np.linalg.norm(coef_new)
            self.coef_ = coef_new  # update

            # log on-loop-end stats
            self._on_loop_end(vars())

            # check convergence
            if diff < self.tol:
                break

        self._final_state = {
            "design": design,
            "y": Y,
            "weights": weights,
            "offset": offset,
            "w2": w2,
            "gram": N,
            "E": E,
            "mask": mask,
        }
        if self._score_only:
            self._estimate_score()
        else:
            self._estimate_statistics()
        if diff < self.tol:
            return

        warnings.warn("did not converge")
        return

    # set by gridsearch on its candidates: compute only what ranks them.
    # Models that post-process the statistics after fit() opt out
    _score_only = None
    _score_only_supported = True

    @contextmanager
    def _refits(self, X, design=None):
        """Several fits on one X: compile and evaluate the basis once.

        Pass the yielded design to fit(). Only the last fit pays for the full
        statistics; the others stop at edof, scale and GCV/UBRE.
        """
        if design is None:
            self._validate_params()
            X = check_X(X, verbose=self.verbose)
            self._validate_data_dep_params(X)
            design = self._design(X)
        self._score_only = "GCV"
        try:
            yield design
        finally:
            del self._score_only
        self._estimate_statistics()

    def _final_r(self):
        """R with R'R = X'W^2X at the last iteration, as accurate as a QR.

        The covariance does not come from the explicit normal matrix (F1 -
        see sparse_core module notes and Design.r_factor).
        """
        st = self._final_state
        design, w2 = st["design"], st["w2"]
        R = design.r_factor_cached(w2, st["gram"])
        if R is None:
            # a single block when the basis is stored: repeated block QRs
            # crash inside macOS Accelerate (see _legacy_stats)
            R = np.empty((0, design.m))
            for block in design.dense_blocks(np.sqrt(w2), rows=design.n):
                R = np.linalg.qr(np.vstack([R, block]), mode="r")
        return R

    def _estimate_score(self):
        """What a gridsearch objective needs: edof, scale, GCV/UBRE, AIC/AICc."""
        st = self._final_state
        R = self._final_r()
        m = R.shape[1]
        U = np.linalg.svd(np.vstack([R, st["E"]]), full_matrices=False)[0]
        n_effective = min(m, int(st["mask"].sum()))
        self.statistics_["edof"] = float((U[:n_effective] ** 2).sum())
        y, weights = st["y"], st["weights"]
        mu = self.link.mu(
            st["design"].dot(self.coef_) + st["offset"], self.distribution
        )
        if not self.distribution._known_scale:
            self.distribution.scale = (
                self.distribution.phi(
                    y=y, mu=mu, edof=self.statistics_["edof"], weights=weights
                )
                ** 0.5
            )
        self.statistics_["scale"] = self.distribution.scale
        self.statistics_["GCV"], self.statistics_["UBRE"] = self._estimate_GCV_UBRE(
            y=y, weights=weights, gamma=self.gamma, mu=mu
        )
        if self._score_only in ("AIC", "AICc"):
            self.statistics_["AIC"] = self._estimate_AIC(y=y, mu=mu, weights=weights)
            self.statistics_["AICc"] = self._estimate_AICc(y=y, mu=mu, weights=weights)

    def _estimate_statistics(self):
        """Full statistics from the state left by the last PIRLS iteration."""
        st = self._final_state
        R = self._final_r()
        edof_per_coef, cov_base, confound_bases = self._stats_from_R(
            R, int(st["mask"].sum()), R.shape[1], st["E"]
        )
        # ExpectileGAM also passes the REML gate, but its working weights are
        # asymmetric: only the sample-weight product may be reused
        same = np.allclose(st["w2"], st["weights"], rtol=1e-12, atol=0.0)
        self._estimate_model_statistics(
            st["y"],
            st["design"],
            cov_base=cov_base,
            weights=st["weights"],
            edof_per_coef=edof_per_coef,
            confound_bases=confound_bases,
            offset=st["offset"],
            gram=st["gram"] if same else None,
            estimate_scale="scale" not in self.statistics_,
        )
        del self._final_state

    def select_terms(self, X, y, n_budgets=20):
        """Term selection via the non-negative garrote (Marra & Wood
        2011; Breiman 1995): the fitted per-term contributions are
        rescaled under an L1 budget swept along a path; exact zeros
        select terms. Intended on top of a per-term-penalized
        (shrinkage) fit such as `fit_fs` or a REML gridsearch; the
        path criterion is the Gaussian identity-link one (other
        families raise NotImplementedError).

        The model structure is kept: the dropped terms' coefficients
        are zeroed and the intercept is set to the garrote's implied
        intercept, so the re-scaled coefficients reproduce the
        garrote's predictions exactly.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            the input data the model was fitted on
        y : array-like of shape (n_samples, )
            the target values
        n_budgets : int, optional (default=20)
            the number of lasso penalty multipliers along the
            selection path (descending from the all-dropped end)

        Returns
        -------
        dict
            the selection path with the keys:
            - ``budgets``: the lasso penalty multipliers along the path
              (descending; the smallest is t_max * 1e-3, the path's
              effectively unpenalized end)
            - ``masks``: one boolean per-term keep-mask per budget
              (nested drops are expected but not guaranteed for
              correlated designs)
            - ``gcv``: a GCV-style criterion per budget (the kept-term
              count as the effective dof)
            - ``selected_mask``: the mask at the GCV-optimal budget
            - ``coef_``: the re-scaled coefficients (dropped terms
              zeroed, the intercept at the garrote's implied value)
            - ``preds_unpenalized``: the predictions at the smallest
              budget

        The coordinate descent runs up to 200 sweeps per budget (the
        warm-started path converges in a few sweeps; a warning is
        issued on exhaustion).
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")
        if not (isinstance(self, LinearGAM) and self.link._name == "identity"):
            raise NotImplementedError(
                "select_terms scores the garrote path with Gaussian "
                "identity-link least squares; use a LinearGAM"
            )
        if (
            not isinstance(n_budgets, numbers.Integral)
            or isinstance(n_budgets, bool)
            or n_budgets < 2
        ):
            raise ValueError(f"n_budgets must be an integer >= 2; found: {n_budgets}")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if not (np.isfinite(y).all() and np.isfinite(X).all()):
            raise ValueError("X and y must be finite")
        n = len(y)

        # the fitted per-term contributions (the intercept kept aside)
        blocks = []
        start = 0
        for j, term in enumerate(self.terms):
            width = term.n_coefs
            if getattr(term, "isintercept", False):
                start += width
                continue
            mm_j = self._modelmat(X, term=j)
            blocks.append(np.asarray(mm_j @ self.coef_[start : start + width]).ravel())
            start += width
        if not blocks:
            raise ValueError("no non-intercept terms to select from")
        if not np.isfinite(np.column_stack(blocks)).all():
            raise ValueError("the fitted contributions must be finite")
        k = len(blocks)
        F = np.column_stack(blocks)
        # centering removes the intercept
        f_means = F.mean(axis=0)
        F = F - f_means
        y_c = y - y.mean()

        # the non-negative lasso on the rescaling factors: coordinate
        # descent, warm-started along the descending budget path
        col_norms = (F**2).sum(axis=0)
        col_norms[col_norms == 0] = np.inf  # dead terms: never selected
        t_max = float(np.max(np.abs(F.T @ y_c)))
        if t_max > 0:
            budgets = t_max * np.geomspace(1.0, 1e-3, n_budgets)
        else:
            budgets = np.zeros(1)
        c = np.zeros(k)
        masks = []
        gcv = []
        for t in budgets:
            for _ in range(200):
                converged_cd = True
                for j in range(k):
                    if col_norms[j] == np.inf:
                        continue
                    r_j = y_c - F @ c + F[:, j] * c[j]
                    new = max(0.0, (F[:, j] @ r_j - t) / col_norms[j])
                    if abs(new - c[j]) > 1e-10:
                        c[j] = new
                        converged_cd = False
                if converged_cd:
                    break
            else:
                warnings.warn(
                    "the garrote coordinate descent did not converge "
                    "within 200 sweeps at one budget"
                )
            mask = c > 0
            masks.append(mask.copy())
            pred = F @ c + y.mean()
            denom = max(1.0 - mask.sum() / n, 1.0 / n)
            gcv.append(float(np.sum((y - pred) ** 2) / denom**2))
        pred = F @ c + y.mean()  # the smallest budget (unpenalized end)
        gcv = np.array(gcv)
        selected = masks[int(np.argmin(gcv))]

        # re-scale the coefficients: the kept terms by their factor,
        # the dropped ones to zero, and the intercept at the garrote's
        # implied value (the centered formulation fits the centered
        # response with centered contributions) - a no-op for the
        # sum-to-zero s() flow, whose fitted contributions are exactly
        # centered
        coef_new = self.coef_.copy()
        idx = 0
        term_idx = 0
        for term in self.terms:
            width = term.n_coefs
            if getattr(term, "isintercept", False):
                coef_new[idx : idx + width] = y.mean() - f_means @ c
                idx += width
                continue
            if not selected[term_idx]:
                coef_new[idx : idx + width] = 0.0
            else:
                coef_new[idx : idx + width] *= c[term_idx]
            term_idx += 1
            idx += width
        return {
            "budgets": budgets,
            "masks": masks,
            "gcv": gcv,
            "selected_mask": selected,
            "coef_": coef_new,
            "preds_unpenalized": pred,
        }

    def _on_loop_start(self, variables):
        """
        Performs on-loop-start actions like callbacks.

        variables contains local namespace variables.

        Parameters
        ----------
        variables : dict of available variables

        Returns
        -------
        None
        """
        for callback in self.callbacks:
            if hasattr(callback, "on_loop_start"):
                self.logs_[str(callback)].append(callback.on_loop_start(**variables))

    def _on_loop_end(self, variables):
        """
        Performs on-loop-end actions like callbacks.

        variables contains local namespace variables.

        Parameters
        ----------
        variables : dict of available variables

        Returns
        -------
        None
        """
        for callback in self.callbacks:
            if hasattr(callback, "on_loop_end"):
                self.logs_[str(callback)].append(callback.on_loop_end(**variables))

    def fit(self, X, y, weights=None, *, _modelmat=None, chunk_size=None, offset=None):
        """Fit the generalized additive model.

        Parameters
        ----------
        X : array-like, shape (n_samples, m_features)
            Training vectors.
        y : array-like, shape (n_samples, )
            Target values,
            (e.g. integers in classification, real numbers in
            regression)
        weights : array-like shape (n_samples, ) or None, optional
            Sample weights.
            if None, defaults to array of ones
        chunk_size : int or None, optional (default=None)
            when set, the basis is re-evaluated ``chunk_size`` rows at a
            time at every pass over the data instead of being stored (the
            bam idea, Wood, Goude & Shaw 2015): the working set is
            O(m^2 + chunk_size * m) on top of a few vectors of length n.
            An unsolvable penalized system raises instead of falling back
            to the dense QR. None (default) stores the basis, which is
            faster when it fits in memory.
        offset : array-like shape (n_samples, ) or None, optional
            an offset added to the linear predictor during fitting
            (the standard GLM offset: g(mu) = f(X) + offset). At
            prediction time pass the new offset to `predict` /
            `predict_mu`. GCV/UBRE and the pseudo-R2 null model include
            the offset; the REML criterion is computed on the
            offset-inclusive deviance.

        Returns
        -------
        self : object
            Returns fitted GAM object
        """
        # validate parameters
        self._validate_params()
        if chunk_size is not None and (
            not isinstance(chunk_size, numbers.Integral)
            or isinstance(chunk_size, bool)
            or chunk_size < 1
        ):
            raise ValueError(
                f"chunk_size must be a positive integer or None; found: {chunk_size}"
            )

        # validate data
        y = check_y(y, self.link, self.distribution, verbose=self.verbose)
        X = check_X(X, verbose=self.verbose)
        check_X_y(X, y)

        if weights is not None:
            weights = np.array(weights).astype("f").ravel()
            weights = check_array(
                weights, name="sample weights", ndim=1, verbose=self.verbose
            )
            check_lengths(y, weights)
        else:
            weights = np.ones_like(y).astype("float64")

        # validate data-dependent parameters; a shared design comes with the
        # compiled terms it was built from
        self._validate_data_dep_params(X, compile=_modelmat is None)

        # set up logging
        if not hasattr(self, "logs_"):
            self.logs_ = defaultdict(list)

        # begin capturing statistics
        self.statistics_ = {}
        self.statistics_["n_samples"] = len(y)
        self.statistics_["m_features"] = X.shape[1]

        if offset is not None:
            offset = np.asarray(offset, dtype=float).ravel()
            offset = check_array(offset, name="offset", ndim=1, verbose=self.verbose)
            check_lengths(y, offset)
        else:
            offset = np.zeros_like(y).astype("float64")

        # optimize
        self._pirls(
            X, y, weights, modelmat=_modelmat, chunk_size=chunk_size, offset=offset
        )
        # if self._opt == 0:
        #     self._pirls(X, y, weights)
        # if self._opt == 1:
        #     self._pirls_naive(X, y)
        return self

    def score(self, X, y, weights=None):
        """Compute the explained deviance for a trained model for a given X data and
        y labels.

        Parameters
        ----------
        X : array-like
            Input data array of shape (n_samples, m_features)
        y : array-like
            Output data vector of shape (n_samples, )
        weights : array-like shape (n_samples, ) or None, optional
            Sample weights.
            if None, defaults to array of ones

        Returns
        -------
        explained deviance score: np.array() (n_samples, )

        """
        r2 = self._estimate_r2(X=X, y=y, mu=None, weights=weights)

        return r2["explained_deviance"]

    def deviance_residuals(self, X, y, weights=None, scaled=False):
        """
        Method to compute the deviance residuals of the model.

        these are analogous to the residuals of an OLS.

        Parameters
        ----------
        X : array-like
            Input data array of shape (n_samples, m_features)
        y : array-like
            Output data vector of shape (n_samples, )
        weights : array-like shape (n_samples, ) or None, optional
            Sample weights.
            if None, defaults to array of ones
        scaled : bool, optional
            whether to scale the deviance by the (estimated) distribution scale

        Returns
        -------
        deviance_residuals : np.array
            with shape (n_samples, )
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        y = check_y(y, self.link, self.distribution, verbose=self.verbose)
        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )
        check_X_y(X, y)

        if weights is not None:
            weights = np.array(weights).astype("f").ravel()
            weights = check_array(
                weights, name="sample weights", ndim=1, verbose=self.verbose
            )
            check_lengths(y, weights)
        else:
            weights = np.ones_like(y).astype("float64")

        mu = self.predict_mu(X)
        sign = np.sign(y - mu)
        return (
            sign
            * self.distribution.deviance(y, mu, weights=weights, scaled=scaled) ** 0.5
        )

    def _estimate_model_statistics(
        self,
        y,
        modelmat,
        cov_base=None,
        weights=None,
        edof_per_coef=None,
        confound_bases=None,
        offset=None,
        gram=None,
        estimate_scale=True,
    ):
        """
        Method to compute all of the model statistics.

        results are stored in the 'statistics_' attribute of the model, as a
        dictionary keyed by:

        - edof: estimated degrees freedom
        - scale: distribution scale, if applicable
        - cov: coefficient covariances
        - confound_bases: per-term near-null bases of the residualized
          information (Schur complement of the weighted Gram) from
          _legacy_stats (#163); None for terms without a confound
        - se: standard errors
        - AIC: Akaike Information Criterion
        - AICc: corrected Akaike Information Criterion
        - pseudo_r2: dict of Pseudo R-squared metrics
        - GCV: generalized cross-validation
            or
        - UBRE: Un-Biased Risk Estimator
        - REML: Wood (2011) restricted maximum likelihood criterion
        - n_samples: number of samples used in estimation

        Parameters
        ----------
        y : array-like
          output data vector of shape (n_samples, )
        modelmat : array-like, default: None
            contains the spline basis for each feature evaluated at the input
        cov_base : array of shape (m, m)
            scale-free frequentist covariance of the coefficients,
            (V d^-1 U1'U1 d^-1 V') from the stable optimizer
        weights : array-like shape (n_samples, ) or None, default: None
            containing sample weights
        edof_per_coef : array of per-coefficient effective dof from _pirls
        confound_bases : list of arrays or None, default None
            per-term identifiability confound bases from _legacy_stats;
            None entries (or an omitted kwarg) leave the term's Wald on
            the legacy path
        gram : array of shape (m, m) or None, default None
            X' diag(weights) X when the caller already has it (REML)
        estimate_scale : bool, default True
            False when _estimate_score() already did: the robust scale of
            TGAM is one step of an iteration, a second call would move it

        Returns
        -------
        None
        """
        lp = self._linear_predictor(modelmat=modelmat) + offset
        mu = self.link.mu(lp, self.distribution)
        self.statistics_["edof_per_coef"] = edof_per_coef
        self.statistics_["edof"] = self.statistics_["edof_per_coef"].sum()
        if estimate_scale and not self.distribution._known_scale:
            self.distribution.scale = (
                self.distribution.phi(
                    y=y, mu=mu, edof=self.statistics_["edof"], weights=weights
                )
                ** 0.5
            )
        self.statistics_["scale"] = self.distribution.scale
        self.statistics_["cov"] = cov_base * self.distribution.scale**2
        # exactly confounded coefficients have a zero variance, up to a
        # rounding error of either sign
        self.statistics_["se"] = self.statistics_["cov"].diagonal().clip(min=0) ** 0.5
        self.statistics_["confound_bases"] = (
            confound_bases if confound_bases is not None else [None] * len(self.terms)
        )
        loglik = self._loglikelihood(y, mu, weights=weights)
        self.statistics_["AIC"] = self._estimate_AIC(
            y=y, mu=mu, weights=weights, loglik=loglik
        )
        self.statistics_["AICc"] = self._estimate_AICc(y=y, mu=mu, weights=weights)
        self.statistics_["pseudo_r2"] = self._estimate_r2(
            y=y, mu=mu, weights=weights, offset=offset, loglik=loglik
        )
        self.statistics_["GCV"], self.statistics_["UBRE"] = self._estimate_GCV_UBRE(
            y=y, weights=weights, gamma=self.gamma, mu=mu
        )
        self.statistics_["loglikelihood"] = loglik
        self.statistics_["deviance"] = self.distribution.deviance(
            y=y, mu=mu, weights=weights
        ).sum()
        self.statistics_["REML"] = self._estimate_REML(
            modelmat=modelmat,
            weights=weights,
            deviance=self.statistics_["deviance"],
            scale=self.statistics_["scale"],
            gram=gram,
        )
        self.statistics_["p_values"] = self._estimate_p_values()

    def _estimate_AIC(self, y, mu, weights=None, loglik=None):
        """
        Estimate the Akaike Information Criterion.

        Parameters
        ----------
        y : array-like of shape (n_samples, )
            output data vector
        mu : array-like of shape (n_samples, ),
            expected value of the targets given the model and inputs
        weights : array-like shape (n_samples, ) or None, optional
            containing sample weights
            if None, defaults to array of ones
        loglik : float or None, optional (default=None)
            the model log-likelihood, computed by the caller and shared
            with the other statistics; recomputed when None

        Returns
        -------
        None
        """
        estimated_scale = not (
            self.distribution._known_scale
        )  # if we estimate the scale, that adds 2 dof
        if loglik is None:
            loglik = self._loglikelihood(y=y, mu=mu, weights=weights)
        return -2 * loglik + 2 * self.statistics_["edof"] + 2 * estimated_scale

    def _estimate_AICc(self, y, mu, weights=None):
        """
        Estimate the corrected Akaike Information Criterion.

        relies on the estimated degrees of freedom, which must be computed
        before.

        Parameters
        ----------
        y : array-like of shape (n_samples, )
            output data vector
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs
        weights : array-like shape (n_samples, ) or None, optional
            containing sample weights
            if None, defaults to array of ones

        Returns
        -------
        None
        """
        edof = self.statistics_["edof"]
        if self.statistics_["AIC"] is None:
            self.statistics_["AIC"] = self._estimate_AIC(y, mu, weights)
        return self.statistics_["AIC"] + 2 * (edof + 1) * (edof + 2) / (
            y.shape[0] - edof - 2
        )

    def _estimate_r2(
        self, X=None, y=None, mu=None, weights=None, offset=None, loglik=None
    ):
        """
        Estimate some pseudo R^2 values.

        currently only computes explained deviance.
        results are stored

        Parameters
        ----------
        y : array-like of shape (n_samples, )
            output data vector
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs
        weights : array-like shape (n_samples, ) or None, optional
            containing sample weights
            if None, defaults to array of ones
        offset : array-like shape (n_samples, ) or None, optional
            the fitted offset; when given, the null model is the
            intercept-only fit with the offset in its linear predictor
        loglik : float or None, optional (default=None)
            the model log-likelihood, computed by the caller and shared
            with the other statistics; recomputed when None

        Returns
        -------
        dict of pseudo R^2 metrics
        """
        if mu is None:
            mu = self.predict_mu(X=X)

        if weights is None:
            weights = np.ones_like(y).astype("float64")

        # an all-zero offset is the no-offset fit: the null stays y.mean()
        if offset is None or not np.any(offset):
            null_mu = y.mean() * np.ones_like(y).astype("float64")
        else:
            null_mu = self._offset_null_mu(y, offset, weights)

        null_d = self.distribution.deviance(y=y, mu=null_mu, weights=weights)
        full_d = self.distribution.deviance(y=y, mu=mu, weights=weights)

        null_ll = self._loglikelihood(y=y, mu=null_mu, weights=weights)
        full_ll = loglik
        if full_ll is None:
            full_ll = self._loglikelihood(y=y, mu=mu, weights=weights)

        r2 = OrderedDict()
        r2["explained_deviance"] = 1.0 - full_d.sum() / null_d.sum()
        r2["McFadden"] = 1.0 - full_ll / null_ll
        r2["McFadden_adj"] = 1.0 - (full_ll - self.statistics_["edof"]) / null_ll

        return r2

    def _offset_null_mu(self, y, offset, weights=None):
        """The offset-inclusive null model's mu: the intercept-only GLM
        with the offset in its linear predictor, ``mu = link^-1(a + o)``
        at the log-likelihood-maximizing ``a`` (the standard GLM null
        with an offset). Family-agnostic bounded 1D solve; if the
        bounded solve fails to beat the best grid point, the best
        evaluated point is returned.
        """

        def neg_ll(a):
            with np.errstate(all="ignore"):
                mu = self.link.mu(a + offset, self.distribution)
                ll = self._loglikelihood(y=y, mu=mu, weights=weights)
            return -ll if np.isfinite(ll) else np.inf

        with np.errstate(all="ignore"):
            a0 = float(self.link.link(np.mean(y), self.distribution)) - float(
                np.mean(offset)
            )
        if not np.isfinite(a0):
            a0 = 0.0
        lo, hi = a0 - 1.0, a0 + 1.0
        best_a, best_f = a0, neg_ll(a0)
        for _ in range(60):
            grid = np.linspace(lo, hi, 41)
            vals = np.array([neg_ll(g) for g in grid])
            k = int(np.argmin(vals))
            if vals[k] < best_f:
                best_a, best_f = float(grid[k]), float(vals[k])
            if 0 < k < len(grid) - 1:
                lo, hi = float(grid[k - 1]), float(grid[k + 1])
                break
            width = hi - lo
            lo, hi = lo - width, hi + width
        res = optimize.minimize_scalar(
            neg_ll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}
        )
        if np.isfinite(res.fun) and res.fun <= best_f:
            best_a = float(res.x)
        return self.link.mu(best_a + offset, self.distribution)

    def _estimate_REML(self, modelmat, weights, deviance, scale, gram=None):
        """Wood (2011) REML criterion for the penalized likelihood.

        The penalty eigendecomposition splits the coefficients into the
        fixed (null) block delta and the penalized block alpha; the
        criterion is the mixed-model Laplace marginal likelihood with
        delta profiled out (matrix determinant lemma):

            V = D(beta) + beta'P beta + log|N_pp + Lambda|
                - log|Lambda| + log|Schur_delta|

        with D the deviance data part at phi = 1 (pyGAM's statistics
        deviance is scaled by the estimated phi; the lambda-independent
        saturated log-likelihood constant is dropped) and Schur_delta the
        fixed block's information after profiling out the penalized
        block. By
        the block-determinant identity this equals the compact
        pseudo-determinant form actually computed:

            V = D(beta) + beta'P beta + log|A| - log|Lambda_+|

        with A = N + P and |Lambda_+| the product of the penalty's
        positive eigenvalues. Limit checks: an all-fixed model reduces
        to the classic Gaussian REML (-2 l + log|X'X|); a
        fully-penalized model to the Laplace marginal (-2 l + beta'P
        beta + log|A| - log|P|).

        Returns
        -------
        reml : float or None
            None when the model is not Gaussian + identity link (see the
            gate below)
        """
        # REML gate (post-M7 review): the N = X'diag(weights)X below uses
        # the SAMPLE weights, which equal the Fisher information only for
        # the Gaussian + identity-link model (there the IRLS working
        # weight equals the sample weight). For GLMs / non-identity links
        # the information needs the working weights, not formed here, so
        # the criterion would be silently wrong - return None rather than
        # a wrong number. fit_fs already raises for these families, and
        # "REML" is not a gridsearch objective, so nothing downstream
        # consumes it; correct GLM REML needs the mgcv GLM oracle.
        link_name = (
            self.link if isinstance(self.link, str) else getattr(self.link, "_name", "")
        )
        if not (isinstance(self.distribution, NormalDist) and link_name == "identity"):
            return None
        n = modelmat.shape[0]
        if weights is None:
            weights = np.ones(n)
        weights = np.asarray(weights, dtype=float).ravel()
        if np.any(weights < 0):
            raise ValueError("weights must be non-negative for the REML statistic")
        N = modelmat.gram(weights)[0] if gram is None else gram

        P = sp.sparse.csc_array(self._P())
        Pd = np.asarray(P.todense())
        coef = np.asarray(self.coef_).ravel()
        beta_P_beta = float(coef @ (Pd @ coef))

        A = N + Pd
        p_vals = np.linalg.eigvalsh(Pd)
        p_max = p_vals.max()
        if p_max > 0:
            Lam = p_vals[p_vals > 1e-10 * p_max]
        else:
            Lam = p_vals[:0]  # exactly unpenalized: no Occam term

        # a singular A has no determinant, only rounding noise of either sign:
        # decide on the condition number of the unit-diagonal matrix
        d = np.sqrt(np.diag(A).clip(min=np.finfo(float).tiny))
        A = A / d / d[:, None]
        spectrum = np.linalg.eigvalsh(A)
        if spectrum[0] <= 1e-13 * spectrum[-1]:
            return np.inf
        logdet_A = np.log(spectrum).sum() + 2.0 * np.log(d).sum()
        # pyGAM's statistics deviance is scaled by the estimated phi
        # (= scale**2 for Gaussian); the criterion uses the phi = 1
        # convention, for which the determinant terms are derived
        data_part = deviance * scale**2
        reml = data_part + beta_P_beta + logdet_A - np.log(Lam).sum()
        if not np.isfinite(reml):
            # fail closed for a minimization criterion without killing
            # the fit: rank-deficient designs keep finite statistics
            # elsewhere (svd-mask convention)
            return np.inf
        return reml

    def _estimate_GCV_UBRE(
        self,
        X=None,
        y=None,
        modelmat=None,
        gamma=1.4,
        add_scale=True,
        weights=None,
        offset=None,
        mu=None,
    ):
        """
        Generalized Cross Validation and Un-Biased Risk Estimator.

        UBRE is used when the scale parameter is known,
        like Poisson and Binomial families.

        Parameters
        ----------
        y : array-like of shape (n_samples, )
            output data vector
        modelmat : array-like, default: None
            contains the spline basis for each feature evaluated at the input
        gamma : float, default: 1.4
            serves as a weighting to increase the impact of the influence matrix
            on the score
        add_scale : boolean, default: True
            UBRE score can be negative because the distribution scale
            is subtracted. to keep things positive we can add the scale back.
        weights : array-like shape (n_samples, ) or None, default: None
            containing sample weights
            if None, defaults to array of ones
        offset : array-like shape (n_samples, ) or None, optional
            the fitted offset added to the linear predictor before
            scoring
        mu : array-like of shape (n_samples, ) or None, optional (default=None)
            the expected value of the targets, computed by the caller and
            shared with the other statistics; when given it already
            contains the offset and ``offset``/``modelmat``/``X`` are
            unused; recomputed when None

        Returns
        -------
        score : float
            Either GCV or UBRE, depending on if the scale parameter is known.

        Notes
        -----
        Sometimes the GCV or UBRE selected model is deemed to be too wiggly,
        and a smoother model is desired. One way to achieve this, in a
        systematic way, is to increase the amount that each model effective
        degree of freedom counts, in the GCV or UBRE score, by a factor γ ≥ 1

        see Wood 2006 pg. 177-182, 220 for more details.
        """
        if gamma < 1:
            raise ValueError(
                f"gamma scaling should be greater than 1, but found gamma = {gamma}"
            )

        if weights is None:
            weights = np.ones_like(y).astype("float64")

        if mu is None:
            if modelmat is None:
                modelmat = self._modelmat(X)
            lp = self._linear_predictor(modelmat=modelmat)
            if offset is not None:
                lp = lp + offset
            mu = self.link.mu(lp, self.distribution)
        n = y.shape[0]
        edof = self.statistics_["edof"]

        GCV = None
        UBRE = None

        dev = self.distribution.deviance(
            mu=mu, y=y, scaled=False, weights=weights
        ).sum()

        if self.distribution._known_scale:
            # scale is known, use UBRE
            scale = self.distribution.scale
            # logical, not bitwise, negation: ~True is -2, which shifted
            # the score by 2 * scale (#592)
            UBRE = (
                1.0 / n * dev
                - (not add_scale) * (scale)
                + 2.0 * gamma / n * edof * scale
            )
        else:
            # scale unknown, use GCV
            GCV = (n * dev) / (n - gamma * edof) ** 2
        return (GCV, UBRE)

    def _estimate_p_values(self):
        """Estimate the p-values for all features."""
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        p_values = []
        for term_i in range(len(self.terms)):
            p_values.append(self._compute_p_value(term_i))

        return p_values

    def _compute_p_value(self, term_i):
        """Compute the p-value of the desired feature.

        Arguments
        ---------
        term_i : int
            term to select from the data

        Returns
        -------
        p_value : float

        Notes
        -----
        Wood 2006, section 4.8.5:
            The p-values, calculated in this manner, behave correctly for un-penalized
            models, or models with known smoothing parameters, but when smoothing
            parameters have been estimated, the p-values are typically lower than they
            should be, meaning that the tests reject the null too readily.

                (...)

            In practical terms, if these p-values suggest that a term is not needed in
            a model, then this is probably true, but if a term is deemed ‘significant’
            it is important to be aware that this significance may be overstated.

        based on equations from Wood 2006 section 4.8.5 page 191
        and errata https://people.maths.bris.ac.uk/~sw15190/igam/iGAMerrata-12.pdf

        the errata show a correction for the f-statistic.
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        idxs = self.terms.get_coef_indices(term_i)
        cov = self.statistics_["cov"][idxs][:, idxs]
        coef = self.coef_[idxs]
        Z = self.statistics_["confound_bases"][term_i]

        if Z is None:
            # unconfounded terms (e.g. linear): plain pseudoinverse Wald,
            # exact at lam=0 (matches statsmodels.OLS per #163)
            inv_cov, rank = sp.linalg.pinv(cov, return_rank=True)
            score = coef.T.dot(inv_cov).dot(coef)
        else:
            # Wood (2013) estimable-subspace Wald (#163): the term is
            # tested only on the complement of its confounded subspace
            # (e.g. a factor's indicator span minus the intercept
            # direction), which the sqrt(EPS) ridge in the covariance
            # otherwise renders spuriously full-rank. Verified to match
            # the exact OLS partial F at lam=0.
            rank = len(idxs) - Z.shape[1]
            if rank <= 0:
                # fully confounded with the other terms: not testable.
                # Reported as the 1.0 sentinel (mgcv renders NA here);
                # summary() shows it without a significance code
                return 1.0
            L = sp.linalg.null_space(Z.T)
            c_est = L.T @ coef
            LV = L.T @ cov @ L
            # pinv (not inv): if L'cov L is further rank-deficient the
            # score silently drops those directions while the reference
            # df stays at the arithmetic rank - a conservative bias,
            # never a false positive
            # rcond just above rounding: a direction whose variance is noise
            # (~1e-15 relative) would otherwise dominate the score
            LV = (LV + LV.T) / 2.0
            score = float(
                c_est @ np.linalg.pinv(LV, rcond=1e-13, hermitian=True) @ c_est
            )

        # compute p-values
        if self.distribution._known_scale:
            # for known scale use chi-squared statistic
            return 1 - sp.stats.chi2.cdf(x=score, df=rank)
        else:
            # if scale has been estimated, prefer to use f-statistic
            score = score / rank
            return 1 - sp.stats.f.cdf(
                score, rank, self.statistics_["n_samples"] - self.statistics_["edof"]
            )

    def confidence_intervals(self, X, width=0.95, quantiles=None):
        """Estimate confidence intervals for the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            Input data matrix
        width : float on [0,1], optional
        quantiles : array-like of floats in (0, 1), optional
            Instead of specifying the prediction width, one can specify the
            quantiles. So ``width=.95`` is equivalent to ``quantiles=[.025, .975]``

        Returns
        -------
        intervals: np.array of shape (n_samples, 2 or len(quantiles))


        Notes
        -----
        Wood 2006, section 4.9
            Confidence intervals based on section 4.8 rely on large sample results to
            deal with non-Gaussian distributions, and treat the smoothing parameters as
            fixed, when in reality they are estimated from the data.
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )

        return self._get_quantiles(X, width, quantiles, prediction=False)

    def _get_quantiles(
        self,
        X,
        width,
        quantiles,
        lp=None,
        prediction=False,
        xform=True,
        term=-1,
    ):
        """
        Estimate prediction intervals for LinearGAM.

        Parameters
        ----------
        X : array
            input data of shape (n_samples, m_features)
        width : float on (0, 1)
        quantiles : array-like of floats on (0, 1)
            instead of specifying the prediction width, one can specify the
            quantiles. so width=.95 is equivalent to quantiles=[.025, .975]
        lp : array or None, default: None
        prediction : bool, default: True.
            whether to compute prediction intervals (True)
            or confidence intervals (False)
        xform : bool, default: True,
            whether to apply the inverse link function and return values
            on the scale of the distribution mean (True),
            or to keep on the linear predictor scale (False)
        term : int, default: -1

        Returns
        -------
        intervals: np.array of shape (n_samples, 2 or len(quantiles))

        Notes
        -----
        when the scale parameter is known, then we can proceed with a large
        sample approximation to the distribution of the model coefficients
        where B_hat ~ Normal(B, cov)

        when the scale parameter is unknown, then we have to account for
        the distribution of the estimated scale parameter, which is Chi-squared.
        since we scale our estimate of B_hat by the sqrt of estimated scale,
        we get a t distribution: Normal / sqrt(Chi-squared) ~ t

        see Simon Wood section 1.3.2, 1.3.3, 1.5.5, 2.1.5
        """
        if quantiles is not None:
            quantiles = np.atleast_1d(quantiles)
        else:
            alpha = (1 - width) / 2.0
            quantiles = [alpha, 1 - alpha]
        for quantile in quantiles:
            if (quantile >= 1) or (quantile <= 0):
                raise ValueError(f"quantiles must be in (0, 1), but found {quantiles}")

        idxs = self.terms.get_coef_indices(term)
        design = self._term_design(X, term)
        if lp is None:
            lp = design.dot(self.coef_[idxs])

        # diag(X cov X') row by row on the runs: no dense n x m array (#575)
        var = design.quadform(self.statistics_["cov"][np.ix_(idxs, idxs)])
        if prediction:
            var += self.distribution.scale**2

        lines = []
        for quantile in quantiles:
            if self.distribution._known_scale:
                q = sp.stats.norm.ppf(quantile)
            else:
                q = sp.stats.t.ppf(
                    quantile,
                    df=self.statistics_["n_samples"] - self.statistics_["edof"],
                )

            lines.append(lp + q * var**0.5)
        lines = np.vstack(lines).T

        if xform:
            lines = self.link.mu(lines, self.distribution)
        return lines

    @staticmethod
    def _by_grid_value(term):
        """The by-column value that renders a by-term's unit effect on
        a generated grid: 1.0 for a numeric by (the term's
        contribution is by(x) * f(x)), the sub-term's own level code
        for a factor-by sub-term (the build-time level indicator
        compares the by column against by_level).
        """
        by_level = getattr(term, "by_level", None)
        return by_level if by_level is not None else 1.0

    def _flatten_mesh(self, Xs, term):
        """Flatten the mesh and distribute into a feature matrix."""
        n = Xs[0].size

        if self.terms[term].istensor:
            terms = self.terms[term]
        else:
            terms = [self.terms[term]]

        X = np.zeros((n, self.statistics_["m_features"]))
        for term_, x in zip(terms, Xs):
            X[:, term_.feature] = x.ravel()
        by = getattr(self.terms[term], "by", None)
        if by is not None:
            X[:, by] = self._by_grid_value(self.terms[term])
        return X

    def generate_X_grid(self, term, n=100, meshgrid=False):
        """Create a nice grid of X data.

        array is sorted by feature and uniformly spaced,
        so the marginal and joint distributions are likely wrong

        if term is >= 0, we generate n samples per feature,
        which results in n^deg samples,
        where deg is the degree of the interaction of the term

        Parameters
        ----------
        term : int,
            Which term to process. Must be a non-intercept term: the
            intercept has no features to span, so a ValueError is
            raised for it.

        n : int, optional
            The number of equally-spaced points to generate per
            feature in the term. The points span each feature's
            training range (its ``edge_knots_``); they are NOT
            randomly sampled. For a tensor (interaction) term the
            per-feature grids combine into n^deg points, where deg is
            the number of sub-terms.

        meshgrid : bool, optional
            Whether to return a meshgrid (useful for 3d plotting)
            or a feature matrix (useful for inference like partial predictions)

        Notes
        -----
        In the returned feature matrix, the features NOT in the
        requested term are held at zero; a by-variable's column is set
        to the term's unit-rendering value: 1.0 for a numeric by (the
        unit-by effect), the sub-term's own level code for a factor-by
        sub-term (rendering that level's smooth). The zero-fill is
        exactly what `partial_dependence` expects, since it only reads
        the term's own columns - but do not feed this grid to
        full-model predictions like `predict`, which would see the
        other features as zeros.

        Returns
        -------
        if meshgrid is False:
            np.array of shape (n, n_features)
            where m is the number of
            (sub)terms in the requested (tensor)term.
        else:
            tuple of len m,
            where m is the number of (sub)terms in the requested
            (tensor)term.

            each element in the tuple contains a np.ndarray of size (n)^m

        Raises
        ------
        ValueError :
            If the term requested is an intercept
            since it does not make sense to process the intercept term.
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        # cant do Intercept
        if self.terms[term].isintercept:
            raise ValueError("cannot create grid for intercept term")

        # process each subterm in a TensorTerm
        if self.terms[term].istensor:
            Xs = []
            for term_ in self.terms[term]:
                Xs.append(
                    np.linspace(term_.edge_knots_[0], term_.edge_knots_[1], num=n)
                )

            Xs = np.meshgrid(*Xs, indexing="ij")
            if meshgrid:
                return tuple(Xs)
            else:
                return self._flatten_mesh(Xs, term=term)

        # all other Terms
        elif hasattr(self.terms[term], "edge_knots_"):
            x = np.linspace(
                self.terms[term].edge_knots_[0], self.terms[term].edge_knots_[1], num=n
            )

            if meshgrid:
                return (x,)

            # fill in feature matrix with only relevant features for this term
            X = np.zeros((n, self.statistics_["m_features"]))
            X[:, self.terms[term].feature] = x
            if getattr(self.terms[term], "by", None) is not None:
                X[:, self.terms[term].by] = self._by_grid_value(self.terms[term])

            return X

        # don't know what to do here
        else:
            raise TypeError(f"Unexpected term type: {self.terms[term]}")

    def partial_dependence(
        self,
        term,
        X=None,
        width=None,
        quantiles=None,
        meshgrid=False,
        exposure=None,
        probability=False,
    ):
        """
        Computes the term functions for the GAM
        and possibly their confidence intervals.

        if both width=None and quantiles=None,
        then no confidence intervals are computed

        Parameters
        ----------
        term : int, optional
            Term for which to compute the partial dependence functions.

        X : array-like with input data, optional

            if `meshgrid=False`, then `X` should be an array-like
            of shape (n_samples, m_features).

            if `meshgrid=True`, then `X` should be a tuple containing
            an array for each feature in the term.

            if None, an equally spaced grid of points is generated.

        width : float on (0, 1), optional
            Width of the confidence interval.

        quantiles : array-like of floats on (0, 1), optional
            instead of specifying the prediction width, one can specify the
            quantiles. so width=.95 is equivalent to quantiles=[.025, .975].
            if None, defaults to width.

        exposure : array-like of shape (n_samples, ), optional
            when given, the partial dependence is returned on the
            response scale (the inverse link applied) and scaled by
            the exposure - matching `predict`'s exposure semantics for
            the exposure-aware families (#493, #323).

        probability : bool, optional (default=False)
            when True, the partial dependence is returned on the
            response scale (the inverse link applied) - aligned with
            `predict_proba` units for LogisticGAM (#426). The
            confidence intervals are computed on the link scale only:
            combining these options with ``width``/``quantiles``
            raises NotImplementedError.

        meshgrid : bool, whether to return and accept meshgrids.

            Useful for creating outputs that are suitable for
            3D plotting.

            Note, for simple terms with no interactions, the output
            of this function will be the same for ``meshgrid=True`` and
            ``meshgrid=False``, but the inputs will need to be different.

        Returns
        -------
        pdeps : np.array of shape (n_samples, )
        conf_intervals : list of length len(term)
            containing np.arrays of shape (n_samples, 2 or len(quantiles))

        Raises
        ------
        ValueError :
            If the term requested is an intercept
            since it does not make sense to process the intercept term.

        See Also
        --------
        generate_X_grid : for help creating meshgrids.
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        if not isinstance(term, int):
            raise ValueError(f"term must be an integer, but found term: {term}")

        # ensure term exists
        if (term >= len(self.terms)) or (term < -1):
            raise ValueError(
                f"Term {term} out of range for model with {len(self.terms)} terms"
            )

        # cant do Intercept
        if self.terms[term].isintercept:
            raise ValueError("cannot create grid for intercept term")

        if X is None:
            X = self.generate_X_grid(term=term, meshgrid=meshgrid)

        if meshgrid:
            if not isinstance(X, tuple):
                raise ValueError(
                    f"X must be a tuple of grids if `meshgrid=True`, but found X: {X}"
                )
            shape = X[0].shape

            X = self._flatten_mesh(X, term=term)

        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )
        idxs = self.terms.get_coef_indices(term)
        pdep = self._term_design(X, term).dot(self.coef_[idxs])
        if probability or exposure is not None:
            # the response-scale contribution: the inverse link applied
            # to the term's linear-predictor contribution
            pdep = self.link.mu(pdep, self.distribution)
        if exposure is not None:
            pdep = pdep * np.asarray(exposure, dtype=float).ravel()
        if (probability or exposure is not None) and (
            width is not None or quantiles is not None
        ):
            raise NotImplementedError(
                "confidence intervals are computed on the link scale "
                "only; drop width/quantiles when using "
                "probability/exposure"
            )
        out = [pdep]

        compute_quantiles = (width is not None) or (quantiles is not None)
        if compute_quantiles:
            conf_intervals = self._get_quantiles(
                X,
                width=width,
                quantiles=quantiles,
                lp=pdep,
                term=term,
                xform=False,
            )

            out += [conf_intervals]

        if meshgrid:
            for i, array in enumerate(out):
                # add extra dimensions arising from multiple confidence intervals
                if array.ndim > 1:
                    depth = array.shape[-1]
                    shape += (depth,)
                out[i] = np.reshape(array, shape)

        if compute_quantiles:
            return out

        return out[0]

    def summary(self, file=None, return_dict=False, format="text"):
        """Produce a summary of the model statistics.

        Parameters
        ----------
        file : writable text handle or None, optional (default=None)
            when given (e.g. an open file or ``io.StringIO()``), the
            formatted summary table is written to it instead of stdout
            (#316).

        return_dict : bool, optional (default=False)
            when True, also return the machine-readable statistics
            dictionary (distribution, link, model-level edof / scale /
            loglikelihood / AIC / AICc / GCV-or-UBRE / REML, plus
            per-term ``lam``, ``edof`` and ``p_value``), for
            programmatic use or export (#315). Applies to the 'text'
            format.

        format : {'text', 'markdown', 'html'}, optional (default='text')
            the output format. 'text' prints the formatted summary to
            stdout or ``file``; 'markdown' and 'html' render the same
            statistics as a markdown or HTML document, returned as a
            string (or written to ``file``).

        Returns
        -------
        None for 'text' (or the statistics dictionary when
        ``return_dict=True``); the markdown or HTML string for the
        other formats (``None`` when written to ``file``).
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        if format not in ("text", "markdown", "html"):
            raise ValueError("format must be one of 'text', 'markdown' or 'html'")

        # high-level model summary
        width_details = 47
        width_results = 58

        model_fmt = [
            (self.__class__.__name__, "model_details", width_details),
            ("", "model_results", width_results),
        ]

        model_details = []

        objective = "UBRE" if self.distribution._known_scale else "GCV"

        model_details.append(
            {
                "model_details": space_row(
                    "Distribution:",
                    self.distribution.__class__.__name__,
                    total_width=width_details,
                ),
                "model_results": space_row(
                    "Effective DoF:",
                    str(np.round(self.statistics_["edof"], 4)),
                    total_width=width_results,
                ),
            }
        )
        model_details.append(
            {
                "model_details": space_row(
                    "Link Function:",
                    self.link.__class__.__name__,
                    total_width=width_details,
                ),
                "model_results": space_row(
                    "Log Likelihood:",
                    str(np.round(self.statistics_["loglikelihood"], 4)),
                    total_width=width_results,
                ),
            }
        )
        model_details.append(
            {
                "model_details": space_row(
                    "Number of Samples:",
                    str(self.statistics_["n_samples"]),
                    total_width=width_details,
                ),
                "model_results": space_row(
                    "AIC: ",
                    str(np.round(self.statistics_["AIC"], 4)),
                    total_width=width_results,
                ),
            }
        )
        model_details.append(
            {
                "model_results": space_row(
                    "AICc: ",
                    str(np.round(self.statistics_["AICc"], 4)),
                    total_width=width_results,
                )
            }
        )
        model_details.append(
            {
                "model_results": space_row(
                    objective + ":",
                    str(np.round(self.statistics_[objective], 4)),
                    total_width=width_results,
                )
            }
        )
        model_details.append(
            {
                "model_results": space_row(
                    "Scale:",
                    str(np.round(self.statistics_["scale"], 4)),
                    total_width=width_results,
                )
            }
        )
        model_details.append(
            {
                "model_results": space_row(
                    "Pseudo R-Squared:",
                    str(
                        np.round(self.statistics_["pseudo_r2"]["explained_deviance"], 4)
                    ),
                    total_width=width_results,
                )
            }
        )

        # term summary
        data = []
        terms_summary = []

        for i, term in enumerate(self.terms):
            idx = self.terms.get_coef_indices(i)
            edof = np.round(self.statistics_["edof_per_coef"][idx].sum(), 1)

            term_data = {
                "feature_func": repr(term),
                "lam": "" if term.isintercept else np.round(flatten(term.lam), 4),
                "rank": f"{term.n_coefs}",
                "edof": f"{edof}",
                "p_value": "%.2e" % (self.statistics_["p_values"][i]),
                "sig_code": sig_code(self.statistics_["p_values"][i]),
            }

            data.append(term_data)
            terms_summary.append(
                {
                    "feature_func": repr(term),
                    "lam": None if term.isintercept else np.round(flatten(term.lam), 4),
                    "edof": float(edof),
                    "p_value": float(self.statistics_["p_values"][i]),
                }
            )

        fmt = [
            ("Feature Function", "feature_func", 33),
            ("Lambda", "lam", 20),
            ("Rank", "rank", 12),
            ("EDoF", "edof", 12),
            ("P > x", "p_value", 12),
            ("Sig. Code", "sig_code", 12),
        ]

        if format != "text":
            model_rows = [
                ("Distribution:", type(self.distribution).__name__),
                ("Link Function:", type(self.link).__name__),
                ("Number of Samples:", self.statistics_["n_samples"]),
                ("Effective DoF:", np.round(self.statistics_["edof"], 4)),
                ("Log Likelihood:", np.round(self.statistics_["loglikelihood"], 4)),
                ("AIC:", np.round(self.statistics_["AIC"], 4)),
                ("AICc:", np.round(self.statistics_["AICc"], 4)),
                (objective + ":", np.round(self.statistics_[objective], 4)),
                ("Scale:", np.round(self.statistics_["scale"], 4)),
                (
                    "Pseudo R-Squared:",
                    np.round(self.statistics_["pseudo_r2"]["explained_deviance"], 4),
                ),
            ]
            if format == "markdown":
                lines = ["| Statistic | Value |", "|---|---|"]
                lines += [f"| {label} | {value} |" for label, value in model_rows]
                lines.append("")
                lines.append("| " + " | ".join(title for title, _, _ in fmt) + " |")
                lines.append("|" + "---|" * len(fmt))
                lines += [
                    "| " + " | ".join(str(row[key]) for _, key, _ in fmt) + " |"
                    for row in data
                ]
                lines += [
                    "",
                    "Significance codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1",
                    "",
                    _P_VALUE_CAVEAT,
                ]
                output = "\n".join(lines)
            else:

                def esc(cell):
                    return html.escape(str(cell), quote=False)

                parts = ["<table>", "<tr><th>Statistic</th><th>Value</th></tr>"]
                parts += [
                    f"<tr><td>{esc(label)}</td><td>{esc(value)}</td></tr>"
                    for label, value in model_rows
                ]
                parts.append("</table>")
                parts.append("<table>")
                parts.append(
                    "<tr>"
                    + "".join(f"<th>{esc(title)}</th>" for title, _, _ in fmt)
                    + "</tr>"
                )
                for row in data:
                    parts.append(
                        "<tr>"
                        + "".join(f"<td>{esc(row[key])}</td>" for _, key, _ in fmt)
                        + "</tr>"
                    )
                parts.append("</table>")
                parts.append(
                    "<p>Significance codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1</p>"
                )
                parts.append("")
                parts.append(f"<p>{html.escape(_P_VALUE_CAVEAT)}</p>")
                output = "\n".join(parts)
            if file is not None:
                file.write(output + "\n")
                return None
            return output

        if file is not None:

            def emit(line):
                file.write(line + "\n")
        else:
            emit = print

        emit(TablePrinter(model_fmt, ul="=", sep=" ")(model_details))
        emit("=" * 106)
        emit(TablePrinter(fmt, ul="=")(data))
        emit("=" * 106)
        emit("Significance codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1")
        emit("")
        emit(_P_VALUE_CAVEAT)

        if not return_dict:
            return None

        return {
            "distribution": type(self.distribution).__name__,
            "link": type(self.link).__name__,
            "edof": float(np.round(self.statistics_["edof"], 4)),
            "loglikelihood": float(np.round(self.statistics_["loglikelihood"], 4)),
            "AIC": float(np.round(self.statistics_["AIC"], 4)),
            "AICc": float(np.round(self.statistics_["AICc"], 4)),
            "scale": float(np.round(self.statistics_["scale"], 4)),
            objective: float(np.round(self.statistics_[objective], 4)),
            "REML": self.statistics_["REML"],
            "terms": terms_summary,
        }

    def gridsearch(
        self,
        X,
        y,
        weights=None,
        return_scores=False,
        keep_best=True,
        objective="auto",
        progress=True,
        warm_start=True,
        n_jobs=1,
        n_iter=None,
        random_state=None,
        **param_grids,
    ):
        """
        Performs a grid search over a space of parameters for a given
        objective.

        Warnings
        --------
        ``gridsearch`` is lazy and will not remove useless combinations
        from the search space, e.g.

        >> n_splines=np.arange(5,10), fit_splines=[True, False]

        will result in 10 loops, of which 5 are equivalent because
        ``fit_splines = False``

        Also, it is not recommended to search over a grid that alternates
        between known scales and unknown scales, as the scores of the
        candidate models will not be comparable.

        Parameters
        ----------
        X : array-like
          input data of shape (n_samples, m_features)

        y : array-like
          label data of shape (n_samples, )

        weights : array-like shape (n_samples, ), optional
            sample weights

        return_scores : boolean, optional
            whether to return the hyperpamaters and score for each element
            in the grid

        keep_best : boolean, optional
            whether to keep the best GAM as self.

        objective : {'auto', 'AIC', 'AICc', 'GCV', 'UBRE'}, optional
            Metric to optimize.
            If `auto`, then grid search will optimize `GCV` for models with unknown
            scale and `UBRE` for models with known scale.

        progress : bool, optional
            whether to display a progress bar

        warm_start : bool, optional (default: True)
            whether each candidate initializes from the coefficients of
            the best candidate fitted so far (the historical behavior).
            ``warm_start=False`` fits every candidate from its initial
            estimate. The selected lambda is identical either way.

        n_jobs : int, optional (default: 1)
            number of jobs to run candidates in parallel, dispatched
            through joblib. Requires the optional dependency joblib
            (``pip install origam[perf]``). Parallel candidates cannot
            chain warm starts (no execution order): they seed from
            ``self.coef_`` when the model is already fitted.

            Each task pays a serialization cost (the model, X, y and the
            shared model matrix are pickled/memmapped to the worker and
            the fitted candidate ships back). For cheap candidates this
            overhead can exceed the parallel gain - on the M3 benchmark
            workload (LinearGAM 8x20, n=1e5, 7 lam candidates) n_jobs=2
            measured ~35% SLOWER than n_jobs=1. Parallel dispatch pays
            off when per-candidate fit time dominates serialization
            (e.g. GLMs with many PIRLS iterations); measure with your
            own workload.

        n_iter : int, optional (default: None)
            if set, only ``n_iter`` candidates - sampled without
            replacement from the grid - are fitted instead of the full
            cartesian product. Must be >= 1; values larger than the grid
            fit everything.

        random_state : int, optional (default: None)
            seed for ``n_iter`` subsampling. None gives a different
            subset on every call.

        **kwargs
            pairs of parameters and iterables of floats, or
            parameters and iterables of iterables of floats.

            If no parameter are specified, ``lam=np.logspace(-3, 3, 11)`` is used.
            This results in 11 points, placed diagonally across lam space.

            If grid is iterable of iterables of floats,
            the outer iterable must have length ``m_features``.
            the cartesian product of the subgrids in the grid will be tested.

            If grid is a 2d numpy array,
            each row of the array will be tested.

            The method will make a grid of all the combinations of the parameters
            and fit a GAM to each combination.


        Returns
        -------
        if ``return_scores=True``:
            model_scores: dict containing each fitted model as keys and corresponding
            objective scores as values
        else:
            self: ie possibly the newly fitted model

        Examples
        --------
        For a model with 4 terms, and where we expect 4 lam values,
        our search space for lam must have 4 dimensions.

        We can search the space in 3 ways:

        1. via cartesian product by specifying the grid as a list.
        our grid search will consider ``11 ** 4`` points:

        >>> lam = np.logspace(-3, 3, 11)
        >>> lams = [lam] * 4
        >>> gam.gridsearch(X, y, lam=lams)

        2. directly by specifying the grid as a np.ndarray.
        This is useful for when the dimensionality of the search space
        is very large, and we would prefer to execute a randomized search:

        >>> lams = np.exp(np.random.random(50, 4) * 6 - 3)
        >>> gam.gridsearch(X, y, lam=lams)

        3. copying grids for parameters with multiple dimensions.
        if we specify a 1D np.ndarray for lam, we are implicitly testing the
        space where all points have the same value

        >>> gam.gridsearch(lam=np.logspace(-3, 3, 11))

        is equivalent to:

        >>> lam = np.logspace(-3, 3, 11)
        >>> lams = np.array([lam] * 4)
        >>> gam.gridsearch(X, y, lam=lams)
        """
        # special checks if model not fitted
        if not self._is_fitted:
            self._validate_params()

        y = check_y(y, self.link, self.distribution, verbose=self.verbose)
        X = check_X(X, verbose=self.verbose)
        check_X_y(X, y)

        # special checks if model not fitted
        if not self._is_fitted:
            self._validate_data_dep_params(X)

        if weights is not None:
            weights = np.array(weights).astype("f").ravel()
            weights = check_array(
                weights, name="sample weights", ndim=1, verbose=self.verbose
            )
            check_lengths(y, weights)
        else:
            weights = np.ones_like(y).astype("float64")

        # validate objective
        if objective not in ["auto", "GCV", "UBRE", "AIC", "AICc"]:
            raise ValueError(
                "objective mut be in "
                f"['auto', 'GCV', 'UBRE', 'AIC', 'AICc'], '\
                             'but found objective = {objective}"
            )

        # check objective
        if self.distribution._known_scale:
            if objective == "GCV":
                raise ValueError("GCV should be used for models withunknown scale")
            if objective == "auto":
                objective = "UBRE"

        else:
            if objective == "UBRE":
                raise ValueError("UBRE should be used for models with known scale")
            if objective == "auto":
                objective = "GCV"

        # if no params, then set up default gridsearch
        if not bool(param_grids):
            param_grids["lam"] = np.logspace(-3, 3, 11)

        # validate params
        admissible_params = list(self.get_params()) + self._plural
        params = []
        grids = []
        for param, grid in list(param_grids.items()):
            # check param exists
            if param not in (admissible_params):
                raise ValueError(f"unknown parameter: {param}")

            # check grid is iterable at all
            if not (isiterable(grid) and (len(grid) > 1)):
                raise ValueError(
                    f"{param} grid must either be iterable of "
                    "iterables, or an iterable of lengnth > 1, "
                    f"but found {grid}"
                )

            # prepare grid
            if any(isiterable(g) for g in grid):
                # get required parameter shape
                target_len = len(flatten(getattr(self, param)))

                # check if cartesian product needed
                cartesian = not isinstance(grid, np.ndarray) or grid.ndim != 2

                # build grid
                grid = [np.atleast_1d(g) for g in grid]

                # check shape
                msg = (
                    f"{param} grid should have {target_len} columns, "
                    f"but found grid with {len(grid)} columns"
                )
                if cartesian:
                    if len(grid) != target_len:
                        raise ValueError(msg)
                    grid = combine(*grid)

                if not all([len(subgrid) == target_len for subgrid in grid]):
                    raise ValueError(msg)

            # save param name and grid
            params.append(param)
            grids.append(grid)

        # build a list of dicts of candidate model params
        param_grid_list = []
        for candidate in combine(*grids):
            param_grid_list.append(dict(zip(params, candidate)))

        # optional random subsampling of the grid (#130)
        if n_iter is not None:
            if n_iter < 1:
                raise ValueError(f"n_iter must be >= 1, but found n_iter = {n_iter}")
            if len(param_grid_list) > n_iter:
                rng = np.random.default_rng(random_state)
                keep = np.sort(
                    rng.choice(len(param_grid_list), size=n_iter, replace=False)
                )
                param_grid_list = [param_grid_list[i] for i in keep]

        # set up data collection
        best_model = None  # keep the best model
        best_score = np.inf
        scores = []
        models = []
        n_fitted = 0

        # check if our model has been fitted already and store it
        if self._is_fitted:
            n_fitted += 1
            best_model = self
            best_score = self.statistics_[objective]
            if return_scores:
                models.append(self)
                scores.append(best_score)

        # make progressbar optional
        if progress:
            pbar = ProgressBar()
        else:

            def pbar(x):
                return x

        # the model matrix depends only on the basis structure: when no
        # searched parameter touches it, build it once and hand it to
        # every candidate (#90, #107). A throwaway probe is compiled on
        # THIS X so the shared matrix matches per-candidate compilation
        # without mutating self's own compiled state
        shared_modelmat, base = None, self
        if not _grid_touches_model_matrix(param_grids):
            probe = deepcopy(self)
            probe._validate_data_dep_params(X)
            shared_modelmat, base = probe._design(X), probe
            # return_scores=True hands every fitted model to the caller
            if self._score_only_supported and not return_scores:
                probe._score_only = objective

        # candidate fitting: sequential (streaming, memory flat in grid
        # size) or dispatched to joblib workers (#406, #124)
        if n_jobs != 1:
            try:
                from joblib import Parallel, delayed
            except ImportError as error:
                raise ImportError(
                    "gridsearch(n_jobs != 1) requires joblib; "
                    "install it with: pip install origam[perf]"
                ) from error
            # no execution order, so no chain of warm starts: every candidate
            # starts from the same coefficients, those of the first one
            warm_coef = self.coef_ if warm_start and self._is_fitted else None

            def fitted():
                shared = (base, X, y, weights)
                todo, coef = param_grid_list, warm_coef
                if warm_start and coef is None:
                    first = _fit_gridsearch_candidate(
                        *shared, todo[0], shared_modelmat, None, objective
                    )
                    yield first
                    todo = todo[1:]
                    coef = first[0].coef_ if first is not None else None
                yield from Parallel(n_jobs=n_jobs, return_as="generator")(
                    delayed(_fit_gridsearch_candidate)(
                        *shared, param_grid, shared_modelmat, coef, objective
                    )
                    for param_grid in todo
                )

        else:

            def fitted():
                for param_grid in param_grid_list:
                    try:
                        # define new model
                        gam = deepcopy(base)
                        gam.set_params(**param_grid)

                        # warm start with parameters from the best build
                        # so far
                        if warm_start and best_model is not None:
                            coef = best_model.coef_
                            gam.set_params(coef_=coef, force=True, verbose=False)
                        # weights by keyword: subclasses like PoissonGAM
                        # take an exposure parameter before weights, so a
                        # positional call applies the exposure twice (#600)
                        gam.fit(X, y, weights=weights, _modelmat=shared_modelmat)
                    except (TypeError, ValueError) as error:
                        msg = str(error) + "\non model with params:\n" + str(param_grid)
                        msg += "\nskipping...\n"
                        if self.verbose:
                            warnings.warn(msg)
                        continue
                    yield gam, gam.statistics_[objective]

        for result in pbar(fitted()):
            if result is None:
                # worker-reported candidate failure (same policy as the
                # sequential path)
                continue
            gam, score = result
            # record results
            n_fitted += 1
            if return_scores:
                # opt-in historical contract: every fitted candidate is
                # returned (memory scales with the grid)
                models.append(gam)
                scores.append(score)

            # track best: with return_scores=False only the running best
            # candidate is retained, so retained memory stays flat in
            # grid size (#242, #187)
            if score < best_score:
                best_model = gam
                best_score = score

        # problems
        if n_fitted == 0:
            msg = "No models were fitted."
            if self.verbose:
                warnings.warn(msg)
            return self

        if best_model is not self and best_model._score_only:
            del best_model._score_only
            best_model._final_state["design"] = shared_modelmat
            best_model._estimate_statistics()

        # copy over the best
        # skipping when self is already the best is behavior-neutral (the
        # update installs a value-identical deepcopy) and keeps object
        # identity meaningful for subclasses that track state adoption
        if keep_best and best_model is not self:
            # wholesale state copy: get_params no longer exposes fitted state,
            # and __dict__ of a fitted clone is internally consistent
            self.__dict__.update(deepcopy(best_model).__dict__)
        if return_scores:
            return OrderedDict(zip(models, scores))
        else:
            return self

    def sample(
        self,
        X,
        y,
        quantity="y",
        sample_at_X=None,
        weights=None,
        n_draws=100,
        n_bootstraps=5,
        objective="auto",
        random_state=None,
    ):
        """Simulate from the posterior of the coefficients and smoothing params.

        Samples are drawn from the posterior of the coefficients and smoothing
        parameters given the response in an approximate way. The GAM must
        already be fitted before calling this method; if the model has not
        been fitted, then an exception is raised. Moreover, it is recommended
        that the model and its hyperparameters be chosen with `gridsearch`
        (with the parameter `keep_best=True`) before calling `sample`, so that
        the result of that gridsearch can be used to generate useful response
        data and so that the model's coefficients (and their covariance matrix)
        can be used as the first bootstrap sample.

        These samples are drawn as follows. Details are in the reference below.

        1. ``n_bootstraps`` many "bootstrap samples" of the response (``y``) are
        simulated by drawing random samples from the model's distribution
        evaluated at the expected values (``mu``) for each sample in ``X``.

        2. A copy of the model is fitted to each of those bootstrap samples of
        the response. The result is an approximation of the distribution over
        the smoothing parameter ``lam`` given the response data ``y``.

        3. Samples of the coefficients are simulated from a multivariate normal
        using the bootstrap samples of the coefficients and their covariance
        matrices.

        Notes
        -----
        A ``gridsearch`` is done ``n_bootstraps`` many times, so keep
        ``n_bootstraps`` small. Make ``n_bootstraps < n_draws`` to take advantage
        of the expensive bootstrap samples of the smoothing parameters.

        Parameters
        ----------
        X : array of shape (n_samples, m_features)
              empirical input data

        y : array of shape (n_samples, )
              empirical response vector

        quantity : {'y', 'coef', 'mu'}, default: 'y'
            What quantity to return pseudorandom samples of.
            If `sample_at_X` is not None and `quantity` is either `'y'` or
            `'mu'`, then samples are drawn at the values of `X` specified in
            `sample_at_X`.

        sample_at_X : array of shape (n_samples_to_simulate, m_features) or
            None, optional
            Input data at which to draw new samples.

            Only applies for `quantity` equal to `'y'` or to `'mu`'.
            If `None`, then `sample_at_X` is replaced by `X`.

        weights : np.array of shape (n_samples, )
            sample weights

        n_draws : positive int, optional (default=100)
            The number of samples to draw from the posterior distribution of
            the coefficients and smoothing parameters

        n_bootstraps : positive int, optional (default=5)
            The number of bootstrap samples to draw from simulations of the
            response (from the already fitted model) to estimate the
            distribution of the smoothing parameters given the response data.
            If `n_bootstraps` is 1, then only the already fitted model's
            smoothing parameter is used, and the distribution over the
            smoothing parameters is not estimated using bootstrap sampling.

        objective : string, optional (default='auto')
            metric to optimize in grid search. must be in
            ['AIC', 'AICc', 'GCV', 'UBRE', 'auto']
            if 'auto', then grid search will optimize GCV for models with
            unknown scale and UBRE for models with known scale.

        random_state : int or None, optional (default=None)
            seed for the internal numpy RNG. When set, repeated calls
            with the same seed return identical draws (the bootstrap
            refits, the coefficient draws, and the response sampling
            all ride the legacy global numpy RNG, so seeding it around
            the call is exact), and the global RNG state is restored
            before returning. None keeps the unpinned default
            behavior. (#255) Note: not thread-safe with respect to
            other threads drawing from the global numpy RNG during the
            call - they transiently observe the seeded stream.

        Returns
        -------
        draws : 2D array of length n_draws
            Simulations of the given `quantity` using samples from the
            posterior distribution of the coefficients and smoothing parameter
            given the response data. Each row is a pseudorandom sample.

            If `quantity == 'coef'`, then the number of columns of `draws` is
            the number of coefficients (`len(self.coef_)`).

            Otherwise, the number of columns of `draws` is the number of
            rows of `sample_at_X` if `sample_at_X` is not `None` or else
            the number of rows of `X`.

        References
        ----------
        | Simon N. Wood, 2006
        | Generalized Additive Models: an introduction with R
        | Section 4.9.3 (pages 198–199) and Section 5.4.2 (page 256–257).
        """
        if quantity not in {"mu", "coef", "y"}:
            raise ValueError(
                f"`quantity` must be one of 'mu', 'coef', 'y'; got {quantity}"
            )

        if random_state is not None:
            # every internal draw rides the legacy global numpy RNG;
            # restore the state afterwards (#255)
            rng_state = np.random.get_state()
            np.random.seed(random_state)
        try:
            coef_draws = self._sample_coef(
                X,
                y,
                weights=weights,
                n_draws=n_draws,
                n_bootstraps=n_bootstraps,
                objective=objective,
            )

            if quantity == "coef":
                return coef_draws

            if sample_at_X is None:
                sample_at_X = X

            linear_predictor = self._modelmat(sample_at_X).dot(coef_draws.T)
            mu_shape_n_draws_by_n_samples = self.link.mu(
                linear_predictor, self.distribution
            ).T
            if quantity == "mu":
                return mu_shape_n_draws_by_n_samples
            else:
                return self.distribution.sample(mu_shape_n_draws_by_n_samples)
        finally:
            if random_state is not None:
                np.random.set_state(rng_state)

    def _sample_coef(
        self, X, y, weights=None, n_draws=100, n_bootstraps=1, objective="auto"
    ):
        """Simulate from the posterior of the coefficients.

        NOTE: A `gridsearch` is done `n_bootstraps` many times, so keep
        `n_bootstraps` small. Make `n_bootstraps < n_draws` to take advantage
        of the expensive bootstrap samples of the smoothing parameters.

        Parameters
        ----------
        X : array of shape (n_samples, m_features)
              input data

        y : array of shape (n_samples, )
              response vector

        weights : np.array of shape (n_samples, )
            sample weights

        n_draws : positive int, optional (default=100)
            The number of samples to draw from the posterior distribution of
            the coefficients and smoothing parameters

        n_bootstraps : positive int, optional (default=1)
            The number of bootstrap samples to draw from simulations of the
            response (from the already fitted model) to estimate the
            distribution of the smoothing parameters given the response data.
            If `n_bootstraps` is 1, then only the already fitted model's
            smoothing parameters is used.

        objective : string, optional (default='auto')
            metric to optimize in grid search. must be in
            ['AIC', 'AICc', 'GCV', 'UBRE', 'auto']
            if 'auto', then grid search will optimize GCV for models with
            unknown scale and UBRE for models with known scale.

        Returns
        -------
        coef_samples : array of shape (n_draws, n_samples)
            Approximate simulations of the coefficients drawn from the
            posterior distribution of the coefficients and smoothing
            parameters given the response data

        References
        ----------
        | Simon N. Wood, 2006.
        | Generalized Additive Models: an introduction with R
        | Section 4.9.3 (pages 198–199) and Section 5.4.2 (page 256–257).
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")
        if n_bootstraps < 1:
            raise ValueError(f"n_bootstraps must be >= 1; got {n_bootstraps}")
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1; got {n_draws}")

        coef_bootstraps, cov_bootstraps = self._bootstrap_samples_of_smoothing(
            X, y, weights=weights, n_bootstraps=n_bootstraps, objective=objective
        )
        coef_draws = self._simulate_coef_from_bootstraps(
            n_draws, coef_bootstraps, cov_bootstraps
        )

        return coef_draws

    def _bootstrap_samples_of_smoothing(
        self, X, y, weights=None, n_bootstraps=1, objective="auto"
    ):
        """Sample the smoothing parameters using simulated response data.

        For now, the grid of `lam` values is 11 random points in M-dimensional
        space, where M = the number of lam values, ie len(flatten(gam.lam))

        all values are in [1e-3, 1e3]
        """
        mu = self.predict_mu(X)  # Wood pg. 198 step 1
        coef_bootstraps = [self.coef_]
        cov_bootstraps = [load_diagonal(self.statistics_["cov"])]

        for _ in range(n_bootstraps - 1):  # Wood pg. 198 step 2
            # generate response data from fitted model (Wood pg. 198 step 3)
            y_bootstrap = self.distribution.sample(mu)

            # fit smoothing parameters on the bootstrap data
            # (Wood pg. 198 step 4)
            # TODO: Either enable randomized searches over hyperparameters
            # (like in sklearn's RandomizedSearchCV), or draw enough samples of
            # `lam` so that each of these bootstrap samples get different
            # values of `lam`. Right now, each bootstrap sample uses the exact
            # same grid of values for `lam`, so it is not worth setting
            # `n_bootstraps > 1`.
            gam = deepcopy(self)
            gam.set_params(self.get_params())

            # create a random search of 11 points in lam space
            # with all values in [1e-3, 1e3]
            lam_grid = np.random.randn(11, len(flatten(self.lam))) * 6 - 3
            lam_grid = np.exp(lam_grid)
            # n_iter must stay unset here: sample()'s random_state
            # reproducibility relies on the legacy global RNG, and
            # gridsearch's n_iter subsampling path would create an
            # unseeded default_rng
            gam.gridsearch(
                X, y_bootstrap, weights=weights, lam=lam_grid, objective=objective
            )
            lam = gam.lam

            # fit coefficients on the original data given the smoothing params
            # (Wood pg. 199 step 5)
            gam = deepcopy(self)
            gam.set_params(self.get_params())
            gam.lam = lam
            gam.fit(X, y, weights=weights)

            coef_bootstraps.append(gam.coef_)

            cov = load_diagonal(gam.statistics_["cov"])

            cov_bootstraps.append(cov)
        return coef_bootstraps, cov_bootstraps

    def _simulate_coef_from_bootstraps(self, n_draws, coef_bootstraps, cov_bootstraps):
        """Simulate coefficients using bootstrap samples."""
        # Sample indices uniformly from {0, ..., n_bootstraps - 1}
        # (Wood pg. 199 step 6)
        random_bootstrap_indices = np.random.choice(
            np.arange(len(coef_bootstraps)), size=n_draws, replace=True
        )

        # Simulate `n_draws` many random coefficient vectors from a
        # multivariate normal distribution with mean and covariance given by
        # the bootstrap samples (indexed by `random_bootstrap_indices`) of
        # `coef_bootstraps` and `cov_bootstraps`. Because it's faster to draw
        # many samples from a certain distribution all at once, we make a dict
        # mapping bootstrap indices to draw indices and use the `size`
        # parameter of `np.random.multivariate_normal` to sample the draws
        # needed from that bootstrap sample all at once.
        bootstrap_index_to_draw_indices = defaultdict(list)
        for draw_index, bootstrap_index in enumerate(random_bootstrap_indices):
            bootstrap_index_to_draw_indices[bootstrap_index].append(draw_index)

        coef_draws = np.empty((n_draws, len(self.coef_)))

        for bootstrap, draw_indices in bootstrap_index_to_draw_indices.items():
            coef_draws[draw_indices] = np.random.multivariate_normal(
                coef_bootstraps[bootstrap],
                cov_bootstraps[bootstrap],
                size=len(draw_indices),
            )

        return coef_draws

    def save(self, path):
        """
        Save the fitted model to ``path`` as a pickle-free npz archive.

        The archive bundles a plain-JSON metadata block (model class,
        constructor parameters, term specifications, compiled knots,
        statistics) with the fitted coefficient arrays, so it loads with
        ``np.load(..., allow_pickle=False)`` (#491, #344).

        Parameters
        ----------
        path : str or path-like
            destination file

        Raises
        ------
        AttributeError
            if the model has not been fitted
        ValueError
            if a non-built-in callback cannot be represented pickle-free
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        params = {}
        # the dist ctor param persists via meta["distribution"]["params"]
        # only; a copy here would fork persistence
        dist_param = getattr(self, "_dist_param", None)
        for k, v in self.get_params(deep=False).items():
            if k in ("terms", "callbacks", "distribution", "link") or (k == dist_param):
                continue
            params[k] = _jsonable(v)

        callbacks = []
        for callback in self.callbacks:
            if callback.__class__ not in CALLBACKS.values():
                raise ValueError(
                    "save() is pickle-free and only supports built-in "
                    f"callbacks; found {callback.__class__.__name__}"
                )
            callbacks.append(callback._name)

        statistics = {
            k: _jsonable(self.statistics_.get(k))
            for k in (
                "n_samples",
                "m_features",
                "edof",
                "scale",
                "AIC",
                "AICc",
                "GCV",
                "UBRE",
                "loglikelihood",
                "deviance",
            )
        }
        statistics["pseudo_r2"] = _jsonable(self.statistics_["pseudo_r2"])
        statistics["p_values"] = _jsonable(self.statistics_["p_values"])

        meta = {
            "origam_version": importlib.metadata.version("origam"),
            "class": self.__class__.__name__,
            "params": params,
            "callbacks": callbacks,
            "distribution": {
                "name": self.distribution._name,
                "scale": _jsonable(self.distribution.scale),
                "params": _jsonable(self.distribution.get_params(deep=False)),
            },
            "link": self.link._name,
            "classes_": (
                _jsonable(self.classes_) if hasattr(self, "classes_") else None
            ),
            "terms": _jsonable(self.terms.info),
            "term_knots": _jsonable(_collect_knots(self.terms)),
            "term_sum_to_zero": _jsonable(_collect_sum_to_zero(self.terms)),
            "term_range_q": _collect_range_q(self.terms),
            "statistics": statistics,
        }

        with open(path, "wb") as fh:
            np.savez(
                fh,
                meta=np.array(json.dumps(meta)),
                coef_=self.coef_,
                stat__edof_per_coef=self.statistics_["edof_per_coef"],
                stat__cov=self.statistics_["cov"],
                stat__se=self.statistics_["se"],
            )

    @classmethod
    def load(cls, path):
        """
        Load a model saved with :meth:`save` (#491, #344).

        Parameters
        ----------
        path : str or path-like
            archive written by :meth:`save`

        Returns
        -------
        GAM instance of the saved subclass

        Raises
        ------
        ValueError
            if the file is not a pyGAM archive, or was saved from a
            different model class than the one load was called on
        """
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                coef_ = data["coef_"]
                stats_arrays = {
                    "edof_per_coef": data["stat__edof_per_coef"],
                    "cov": data["stat__cov"],
                    "se": data["stat__se"],
                }
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
            raise ValueError(f"{path} is not a valid pyGAM archive") from error

        if not isinstance(meta, dict):
            raise ValueError(f"{path} is not a valid pyGAM archive")
        try:
            class_name = meta["class"]
            classes_meta = meta["classes_"]
            term_knots = meta["term_knots"]
            term_stz = meta.get("term_sum_to_zero")
            term_range_q = meta.get("term_range_q")
            statistics_meta = meta["statistics"]
            params = meta["params"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"{path} is not a valid pyGAM archive") from error
        if not isinstance(class_name, str) or not isinstance(statistics_meta, dict):
            raise ValueError(f"{path} is not a valid pyGAM archive")

        if cls is not GAM:
            if class_name != cls.__name__:
                raise ValueError(
                    f"archive holds a {class_name}, but {cls.__name__}.load was called"
                )
        elif class_name != cls.__name__:
            # GAM.load dispatches to the saved model's class (#491)
            registry = {}

            def _collect(klass):
                for subklass in klass.__subclasses__():
                    registry[subklass.__name__] = subklass
                    _collect(subklass)

            _collect(cls)
            if class_name not in registry:
                raise ValueError(f"archive holds unknown model class {class_name}")
            return registry[class_name].load(path)

        try:
            distribution = DISTRIBUTIONS[meta["distribution"]["name"]](
                **(meta["distribution"].get("params") or {})
            )
            if meta["distribution"]["scale"] is not None:
                distribution.scale = meta["distribution"]["scale"]
            link = LINKS[meta["link"]]()
            terms = TermList.build_from_info(meta["terms"])

            gam = cls(terms=terms, callbacks=meta["callbacks"], **params)
            # compiled knots belong to the working copy only: _terms_init
            # stays the pristine constructor spec built above
            _restore_knots(gam.terms, term_knots)
            if term_stz is not None:
                _restore_sum_to_zero(gam.terms, term_stz)
            if term_range_q is not None:
                _restore_range_q(gam.terms, term_range_q)
            gam.distribution = distribution
            gam.link = link
            gam._validate_params()
        except (KeyError, TypeError, ValueError, RecursionError) as error:
            raise ValueError(f"{path} is not a valid pyGAM archive") from error

        if coef_.ndim != 1 or len(coef_) != gam.terms.n_coefs:
            raise ValueError(
                f"archive is inconsistent: {coef_.shape} coefficients "
                f"for {gam.terms.n_coefs} term coefficients"
            )
        gam.coef_ = coef_
        if classes_meta is not None:
            if not isinstance(classes_meta, (list, tuple)) or len(classes_meta) != 2:
                raise ValueError(
                    "archive is inconsistent: classes_ must hold exactly 2 labels"
                )
            gam.classes_ = np.asarray(classes_meta)
        gam.statistics_ = {**statistics_meta, **stats_arrays}
        gam.logs_ = defaultdict(list)
        return gam

    def _exposure_to_weights(self, y, exposure=None, weights=None):
        """Simple tool to create a common API.

        Parameters
        ----------
        y : array-like, shape (n_samples, )
            Target values (integers in classification, real numbers in
            regression)
            For classification, labels must correspond to classes.
        exposure : array-like shape (n_samples, ) or None, default: None
            containing exposures
            if None, defaults to array of ones
        weights : array-like shape (n_samples, ) or None, default: None
            containing sample weights
            if None, defaults to array of ones

        Returns
        -------
        y : y normalized by exposure
        weights : array-like shape (n_samples, )
        """
        y = y.ravel()

        if exposure is not None:
            exposure = np.array(exposure).astype("f").ravel()
            exposure = check_array(
                exposure, name="sample exposure", ndim=1, verbose=self.verbose
            )
        else:
            exposure = np.ones_like(y.ravel()).astype("float64")

        # check data
        exposure = exposure.ravel()
        check_lengths(y, exposure)

        # normalize response
        y = y / exposure

        if weights is not None:
            weights = np.array(weights).astype("f").ravel()
            weights = check_array(
                weights, name="sample weights", ndim=1, verbose=self.verbose
            )
        else:
            weights = np.ones_like(y).astype("float64")
        check_lengths(weights, exposure)

        # set exposure as the weight
        # we do this because we have divided our response
        # so if we make an error of 1 now, we need it to count more heavily.
        weights = weights * exposure

        return y, weights

    def prediction_intervals(
        self,
        X,
        y,
        sample_at_X=None,
        width=0.95,
        quantiles=None,
        n_draws=100,
        n_bootstraps=5,
        random_state=None,
    ):
        """Prediction intervals for non-Gaussian GAMs (#229).

        Percentiles of posterior-predictive draws (Wood 2006 sections
        4.9.3 and 5.4.2, via `sample`): `n_bootstraps` responses are
        simulated from the fitted model, each is refit with lambda
        re-selected by `sample`'s random gridsearch, `n_draws` responses
        are drawn from the conditional distribution at `sample_at_X`,
        and the empirical quantiles of those draws form the intervals.
        Empirical percentiles interpolate between order statistics, so
        endpoints need not lie on the distribution's support.

        Requires the training response `y`: the bootstrap refits on it,
        and the model does not store it after fit. LinearGAM overrides
        this method with the Gaussian closed form, which needs no `y`.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            the training data the model was fitted on; the bootstrap
            refits on it
        y : array-like of shape (n_samples,)
            the training response the model was fitted on
        sample_at_X : array-like of shape (m_eval, m_features), optional
            where to evaluate the intervals; defaults to `X`
        width : float on (0, 1), optional (default=0.95)
            nominal coverage; 1 - width is split evenly between the
            tails unless `quantiles` is given
        quantiles : array-like of floats in (0, 1), default: None
            explicit quantiles instead of `width`, e.g. [.025, .975]
        n_draws : int, optional (default=100)
            posterior-predictive draws per bootstrap; see `sample`
        n_bootstraps : int, optional (default=5)
            bootstrap refits; see `sample` (cost: one gridsearch-grade
            fit per bootstrap)
        random_state : int, optional (default=None)
            seeds the legacy global RNG for the duration of the call,
            making the intervals reproducible; not thread-safe (the
            codebase's RNG idiom is the legacy global stream)

        Returns
        -------
        intervals : np.array of shape (rows of `sample_at_X` if given,
            else of `X`, 2 or len(quantiles))
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")
        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )
        if quantiles is None:
            if not 0 < width < 1:
                raise ValueError(f"width must be in (0, 1); found {width}")
            quantiles = [(1 - width) / 2, 1 - (1 - width) / 2]
        quantiles = np.atleast_1d(np.asarray(quantiles, dtype=float))
        if np.any(quantiles <= 0) or np.any(quantiles >= 1):
            raise ValueError(f"quantiles must be in (0, 1); found {quantiles}")
        y = np.asarray(y, dtype=float).ravel()
        if len(y) != X.shape[0]:
            raise ValueError(
                f"y has {len(y)} rows but X has {X.shape[0]}; the bootstrap "
                "refits on the training response"
            )

        state = None
        if random_state is not None:
            state = np.random.get_state()
            np.random.seed(random_state)
        try:
            draws = self.sample(
                X,
                y,
                quantity="y",
                sample_at_X=sample_at_X,
                n_draws=n_draws,
                n_bootstraps=n_bootstraps,
            )
        finally:
            if state is not None:
                np.random.set_state(state)

        intervals = np.column_stack(
            [np.percentile(draws, 100 * q, axis=0) for q in quantiles]
        )
        if not np.all(np.isfinite(intervals)):
            raise ValueError(
                "prediction intervals are not finite: the draws contain "
                "non-finite values"
            )
        return intervals


class LinearGAM(GAM):
    """Linear GAM.

    This is a GAM with a Normal error distribution, and an identity link.

    Parameters
    ----------
    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.

        For example:

        >>> GAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.

    callbacks : list of str or list of CallBack objects, optional
        Names of callback objects to call during the optimization loop.

    fit_intercept : bool, optional
        Specifies if a constant (a.k.a. bias or intercept) should be
        added to the decision function.
        Note: the intercept receives no smoothing penalty.

    max_iter : int, optional
        Maximum number of iterations allowed for the solver to converge.

    tol : float, optional
        Tolerance for stopping criteria.

    verbose : bool, optional
        whether to show pyGAM warnings.

    Attributes
    ----------
    coef_ : array, shape (n_classes, m_features)
        Coefficient of the features in the decision function.
        If fit_intercept is True, then self.coef_[-1] will contain the bias.

    statistics_ : dict
        Dictionary containing model statistics like GCV/UBRE scores, AIC/c,
        parameter covariances, estimated degrees of freedom, etc.

    logs_ : dict
        Dictionary containing the outputs of any callbacks at each
        optimization loop.

        The logs are structured as ``{callback: [...]}``

    References
    ----------
    | Simon N. Wood, 2006
    | Generalized Additive Models: an introduction with R
    |
    | Hastie, Tibshirani, Friedman
    | The Elements of Statistical Learning
    | http://www.stat.ucla.edu/~ywu/research/documents/BOOKS/ElementsLearningII.pdf

    | Paul Eilers, Brian Marx, and Maria Durbán, 2015
    | Twenty years of P-splines
    | https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content
    """

    def __init__(
        self,
        terms="auto",
        max_iter=100,
        tol=1e-4,
        scale=None,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        self.scale = scale
        super(LinearGAM, self).__init__(
            terms=terms,
            distribution=NormalDist(scale=self.scale),
            link="identity",
            callbacks=callbacks,
            max_iter=max_iter,
            tol=tol,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )

        self._exclude += ["distribution", "link"]

    def _validate_params(self):
        """
        Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.distribution = NormalDist(scale=self.scale)
        super(LinearGAM, self)._validate_params()

    def prediction_intervals(self, X, width=0.95, quantiles=None):
        """
        Estimate prediction intervals for LinearGAM.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            input data matrix
        width : float on [0,1], optional (default=0.95
        quantiles : array-like of floats in [0, 1], default: None)
            instead of specifying the prediction width, one can specify the
            quantiles. so width=.95 is equivalent to quantiles=[.025, .975]

        Returns
        -------
        intervals: np.array of shape (n_samples, 2 or len(quantiles))
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )

        return self._get_quantiles(X, width, quantiles, prediction=True)

    def tolerance_intervals(self, X, proportion=0.9, confidence=0.95):
        """Statistical tolerance intervals for LinearGAM (#139).

        The band ``mu_hat(x) +- k * sigma_hat`` with ``k`` the exact
        normal-theory tolerance factor for a ``proportion``-content,
        ``confidence``-confidence interval when the fitted mean is the
        center and ``sigma_hat`` carries ``nu = n - edof`` residual
        degrees of freedom:

            k = z_{(1 + proportion) / 2} * sqrt(nu / chi2_{1 - confidence, nu})

        Across repeated fits, the AVERAGE coverage of the observation
        distribution across the covariate distribution is at least
        ``proportion`` with ``confidence`` probability. The smooth's
        own estimation error is not inflated into ``k`` (boundary
        effects average out of the average-coverage semantics; a
        simultaneous min-over-x band would need a larger factor): this
        is the tolerance interval of the residual distribution around
        the fitted mean (a presentation-grade band), not a confidence
        band for the mean - use `confidence_intervals` for that.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            input data matrix
        proportion : float on (0, 1), optional (default=0.9)
            the minimum population proportion the interval must contain
        confidence : float on (0, 1), optional (default=0.95)
            the probability that the interval contains at least
            `proportion` of the population

        Returns
        -------
        intervals : np.array of shape (n_samples, 2)
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")
        if not 0 < proportion < 1 or not 0 < confidence < 1:
            raise ValueError(
                "proportion and confidence must be in (0, 1); found "
                f"proportion={proportion}, confidence={confidence}"
            )
        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )

        nu = max(self.statistics_["n_samples"] - self.statistics_["edof"], 1.0)
        z = stats.norm.ppf((1 + proportion) / 2)
        k = z * np.sqrt(nu / stats.chi2.ppf(1 - confidence, nu))
        mu = self.predict_mu(X)
        half = k * self.statistics_["scale"]
        return np.column_stack([mu - half, mu + half])


class DistributionParamMixin:
    """For the parametric GAM subclasses whose ctor param is carried by
    ``self.distribution`` (TGAM: ``df``, TweedieGAM: ``power``,
    QuantileGAM: ``quantile``, NegativeBinomialGAM: ``alpha``).

    The param is a live get_params/set_params view over the distribution
    object: sklearn's clone() (which rebuilds from get_params(deep=False))
    round-trips it, and set_params(<param>=v) routes into
    ``self.distribution`` with the same semantics as the nested
    ``distribution__<param>`` route. When both spellings are passed in
    one call, the nested route is applied last and wins. No mirror
    attribute and no fit-time sync: the view cannot go stale, and a
    tampered ``distribution__<param>`` is honored and preserved.
    """

    _dist_param = None

    def get_params(self, deep=False):
        params = super(DistributionParamMixin, self).get_params(deep=deep)
        params[self._dist_param] = getattr(self.distribution, self._dist_param)
        return params

    def set_params(self, deep=False, force=False, **parameters):
        if self._dist_param in parameters:
            value = parameters.pop(self._dist_param)
            self.distribution.set_params(**{self._dist_param: value})
        return super(DistributionParamMixin, self).set_params(
            deep=deep, force=force, **parameters
        )


class TGAM(DistributionParamMixin, GAM):
    """Student-t GAM (#137): robust regression via heavy tails.

    This is a GAM with a location-scale Student-t error distribution
    and an identity link. The t is not an exponential family: the fit
    alternates the mean PIRLS fit (with the robust downweighting of
    Lange, Little and Taylor 1989) with the robust scale update, which
    is why ``fit`` runs a few PIRLS passes.

    Parameters
    ----------
    df : float, optional (default=4.0)
        degrees of freedom of the t distribution; must be > 0.
        User-specified and fixed: smaller df downweights outliers more
        aggressively; large df approaches `LinearGAM`.

    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.
    """

    _dist_param = "df"
    _score_only_supported = False

    def __init__(
        self,
        terms=None,
        df=4.0,
        max_iter=100,
        tol=0.0001,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        if kwargs.get("link", "identity") != "identity":
            # the robust weights bypass the link-gradient factor: a
            # non-identity link would get silently wrong weights
            raise NotImplementedError("TGAM supports the identity link only")
        super(TGAM, self).__init__(
            terms=terms,
            distribution=TDist(df),
            link="identity",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )
        # ignore any variables
        self._exclude += ["distribution", "link"]

    def fit(self, X, y, weights=None, *, _modelmat=None):
        """Fit the model with the robust scale and mean alternating
        (Lange, Little and Taylor 1989): each PIRLS pass re-estimates
        the scale from the new mean fit; iterate until the relative
        scale change drops below 1e-6, with a hard cap of 10 passes
        (a warning is issued on exhaustion, mirroring the PIRLS
        convention).

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        y : array-like of shape (n_samples, )
            containing target values
        weights : array-like of shape (n_samples, ), optional
            containing sample weights

        Returns
        -------
        self : the fitted GAM
        """
        prev = None
        with self._refits(X, _modelmat) as design:
            for _ in range(10):
                super(TGAM, self).fit(X, y, weights=weights, _modelmat=design)
                sigma = self.distribution.scale
                if prev is not None and abs(sigma - prev) <= 1e-6 * max(1.0, sigma):
                    break
                prev = sigma
            else:
                warnings.warn("TGAM scale alternation did not converge")
        return self


class TweedieGAM(DistributionParamMixin, GAM):
    """Tweedie GAM (#314): the compound Poisson-Gamma family for
    1 < power < 2 with a log link.

    The variance is ``phi * mu**power``: continuous positive responses
    with a point mass at zero (zero-inflated continuous data, e.g.
    insurance claims). The dispersion ``phi`` is estimated as the
    Pearson chi-square over the degrees of freedom after fitting and is
    stored distribution-side as the standard-deviation-style scale
    (scale**2 = phi, the house convention); ``power`` is
    user-specified and fixed (profile-likelihood power estimation is a
    possible follow-up).

    Parameters
    ----------
    power : float, optional (default=1.5)
        variance power; must satisfy 1 < p < 2 (p = 1 is Poisson-like
        and p = 2 is gamma: use `PoissonGAM` / `GammaGAM`).

    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.
    """

    _dist_param = "power"

    def __init__(
        self,
        terms=None,
        power=1.5,
        max_iter=100,
        tol=0.0001,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        super(TweedieGAM, self).__init__(
            terms=terms,
            distribution=TweedieDist(power),
            link="log",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )
        # ignore any variables
        self._exclude += ["distribution", "link"]


class QuantileGAM(DistributionParamMixin, GAM):
    """Quantile regression GAM (#154): estimates the tau-th conditional
    quantile via the asymmetric Laplace distribution.

    The asymmetric Laplace likelihood's maximizer in mu is exactly the
    tau-th quantile regression estimator (Yu & Moyeed 2001): the fit
    minimizes the check loss ``rho_tau(u) = u (tau - 1{u < 0})``
    through the residual-dependent IRLS working weights of the
    `AsymmetricLaplaceDist`. Fitting several quantiles (e.g. 0.025,
    0.5, 0.975) yields reference curves that bound the conditional
    response distribution directly.

    Parameters
    ----------
    quantile : float, optional (default=0.9)
        the quantile tau to regress; must be in (0, 1).

    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.
    """

    _dist_param = "quantile"

    def __init__(
        self,
        terms=None,
        quantile=0.9,
        max_iter=100,
        tol=0.0001,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        if kwargs.get("link", "identity") != "identity":
            # the check-loss working weights bypass the link-gradient
            # factor: a non-identity link would get silently wrong
            # weights
            raise NotImplementedError("QuantileGAM supports the identity link only")
        super(QuantileGAM, self).__init__(
            terms=terms,
            distribution=AsymmetricLaplaceDist(quantile),
            link="identity",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )
        # ignore any variables
        self._exclude += ["distribution", "link"]

    def _validate_params(self):
        """Validate the quantile as well as the base parameters (the
        set_params routing bypasses __init__).
        """
        q = self.distribution.quantile
        if q is None or not 0 < q < 1:
            raise ValueError(
                f"quantile must be in (0, 1) for the asymmetric laplace "
                f"distribution; found: {q}"
            )
        return super(QuantileGAM, self)._validate_params()


class LogisticGAM(GAM):
    """Logistic GAM.

    This is a GAM with a Binomial error distribution, and a logit link.

    Parameters
    ----------
    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.

        For example:

        >>> GAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.

    callbacks : list of str or list of CallBack objects, optional
        Names of callback objects to call during the optimization loop.

    fit_intercept : bool, optional
        Specifies if a constant (a.k.a. bias or intercept) should be
        added to the decision function.
        Note: the intercept receives no smoothing penalty.

    max_iter : int, optional
        Maximum number of iterations allowed for the solver to converge.

    tol : float, optional
        Tolerance for stopping criteria.

    verbose : bool, optional
        whether to show pyGAM warnings.

    Attributes
    ----------
    coef_ : array, shape (n_classes, m_features)
        Coefficient of the features in the decision function.
        If fit_intercept is True, then self.coef_[-1] will contain the bias.

    statistics_ : dict
        Dictionary containing model statistics like GCV/UBRE scores, AIC/c,
        parameter covariances, estimated degrees of freedom, etc.

    logs_ : dict
        Dictionary containing the outputs of any callbacks at each
        optimization loop.

        The logs are structured as ``{callback: [...]}``

    References
    ----------
    | Simon N. Wood, 2006
    | Generalized Additive Models: an introduction with R
    |
    | Hastie, Tibshirani, Friedman
    | The Elements of Statistical Learning
    | http://www.stat.ucla.edu/~ywu/research/documents/BOOKS/ElementsLearningII.pdf

    | Paul Eilers, Brian Marx, and Maria Durbán, 2015
    | Twenty years of P-splines
    | https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content
    """

    def __init__(
        self,
        terms="auto",
        max_iter=100,
        tol=1e-4,
        callbacks=["deviance", "diffs", "accuracy"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        # call super
        super(LogisticGAM, self).__init__(
            terms=terms,
            distribution="binomial",
            link="logit",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )
        # ignore any variables
        self._exclude += ["distribution", "link"]

    def __sklearn_tags__(self):
        """sklearn >= 1.6 estimator tags protocol (#481, #422).

        scikit-learn is imported lazily: it stays an optional dependency,
        and this method is only invoked by sklearn itself.
        """
        from sklearn.utils import ClassifierTags, Tags, TargetTags

        return Tags(
            estimator_type="classifier",
            target_tags=TargetTags(required=True),
            classifier_tags=ClassifierTags(),
        )

    def fit(self, X, y, weights=None, *, _modelmat=None):
        """
        Fit the LogisticGAM, accepting any two class labels.

        Labels are encoded via their sorted unique values and exposed as
        ``classes_`` (#578).
        """
        y_encoded, uniques = self._encode_labels(y)
        self.classes_ = uniques
        return super(LogisticGAM, self).fit(X, y_encoded, weights, _modelmat=_modelmat)

    def gridsearch(self, X, y, *args, **kwargs):
        """
        Encode raw labels before GAM.gridsearch validates the response (#578).
        """
        y_encoded, uniques = self._encode_labels(y)
        classes_before = getattr(self, "classes_", None)
        result = super(LogisticGAM, self).gridsearch(X, y_encoded, *args, **kwargs)
        # keep_best=True installs a deepcopy of the best model's state (and is
        # skipped entirely when self itself is the best), so an adopted
        # candidate always arrives with a fresh classes_ array holding [0, 1]
        # from the encoded refit. Restore the raw labels on that identity
        # change; keep_best=False and self-win leave the original array.
        if self._is_fitted and getattr(self, "classes_", None) is not classes_before:
            self.classes_ = uniques
        return result

    def _encode_labels(self, y):
        """
        Validate two-class labels and return them encoded as 0/1 floats.

        Does not mutate the model; callers decide where ``classes_`` goes.

        Returns
        -------
        (encoded labels, sorted unique labels)

        Raises
        ------
        ValueError
            if the labels contain NaN/None or do not form exactly 2 classes
        """
        y = np.asarray(y).ravel()
        if y.dtype == object and any(v is None for v in y):
            raise ValueError("y data must not contain None")
        if np.any(y != y):
            # NaN in any dtype, including object arrays (#578)
            raise ValueError("y data must not contain NaN")
        if np.issubdtype(y.dtype, np.floating) and not np.isfinite(y).all():
            raise ValueError("y data must not contain Inf")
        uniques = np.unique(y)
        if uniques.size != 2:
            raise ValueError(
                "LogisticGAM requires exactly 2 classes, "
                f"but found {uniques.size}: {uniques[:10]}"
            )
        return (y == uniques[1]).astype("float64"), uniques

    def accuracy(self, X=None, y=None, mu=None):
        """
        Computes the accuracy of the LogisticGAM.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features), optional (default=None)
            containing input data
        y : array-like of shape (n, )
            containing target data
        mu : array-like of shape (n_samples, ), optional (default=None)
            expected value of the targets given the model and inputs

        Returns
        -------
        float in [0, 1]
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        if y is not None and hasattr(self, "classes_"):
            # y must use the original labels from classes_
            y_array = np.asarray(y).ravel()
            if not np.isin(np.unique(y_array), self.classes_).all():
                raise ValueError(
                    f"y data contains labels outside classes_: {self.classes_}"
                )
            y = (y_array == self.classes_[1]).astype("float64")
        y = check_y(y, self.link, self.distribution, verbose=self.verbose)
        if X is not None:
            X = check_X(
                X,
                n_feats=self.statistics_["m_features"],
                edge_knots=self.edge_knots_,
                dtypes=self.dtype,
                features=self.feature,
                verbose=self.verbose,
            )

        if mu is None:
            mu = self.predict_mu(X)
        check_X_y(mu, y)
        return ((mu > 0.5).astype(int) == y).mean()

    def score(self, X, y):
        """Compute the accuracy for a trained model for given X data and y labels.

        Parameters
        ----------
        X : array-like
            Input data array of shape (n_samples, m_features)
        y : array-like
            Output data vector of shape (n_samples, )

        Returns
        -------
        accuracy score: np.array() (n_samples, )

        """
        return self.accuracy(X, y, None)

    def predict(self, X):
        """
        Predict binary targets given model and input X.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features), optional (default=None)
            containing the input dataset

        Returns
        -------
        y : np.array of shape (n_samples, )
            containing predicted labels under the model, drawn from
            ``classes_``
        """
        return self.classes_[(self.predict_mu(X) > 0.5).astype(int)]

    def predict_proba(self, X):
        """
        Predict class probabilities under the model, sklearn-style (#477).

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset

        Returns
        -------
        proba : np.array of shape (n_samples, 2)
            column 0 is P(classes_[0]), column 1 is P(classes_[1]);
            every row sums to 1
        """
        mu = self.predict_mu(X)
        return np.column_stack([1 - mu, mu])


class PoissonGAM(GAM):
    """Poisson GAM.

    This is a GAM with a Poisson error distribution, and a log link.

    Parameters
    ----------
    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.

        For example:

        >>> GAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.

    callbacks : list of str or list of CallBack objects, optional
        Names of callback objects to call during the optimization loop.

    fit_intercept : bool, optional
        Specifies if a constant (a.k.a. bias or intercept) should be
        added to the decision function.
        Note: the intercept receives no smoothing penalty.

    max_iter : int, optional
        Maximum number of iterations allowed for the solver to converge.

    tol : float, optional
        Tolerance for stopping criteria.

    verbose : bool, optional
        whether to show pyGAM warnings.

    Attributes
    ----------
    coef_ : array, shape (n_classes, m_features)
        Coefficient of the features in the decision function.
        If fit_intercept is True, then self.coef_[-1] will contain the bias.

    statistics_ : dict
        Dictionary containing model statistics like GCV/UBRE scores, AIC/c,
        parameter covariances, estimated degrees of freedom, etc.

    logs_ : dict
        Dictionary containing the outputs of any callbacks at each
        optimization loop.

        The logs are structured as ``{callback: [...]}``

    References
    ----------
    | Simon N. Wood, 2006
    | Generalized Additive Models: an introduction with R
    |
    | Hastie, Tibshirani, Friedman
    | The Elements of Statistical Learning
    | http://www.stat.ucla.edu/~ywu/research/documents/BOOKS/ElementsLearningII.pdf

    | Paul Eilers, Brian Marx, and Maria Durbán, 2015
    | Twenty years of P-splines
    | https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content
    """

    def __init__(
        self,
        terms="auto",
        max_iter=100,
        tol=1e-4,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        # call super
        super(PoissonGAM, self).__init__(
            terms=terms,
            distribution="poisson",
            link="log",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )
        # ignore any variables
        self._exclude += ["distribution", "link"]

    def _loglikelihood(self, y, mu, weights=None, rescale_y=True):
        """
        Compute the log-likelihood of the dataset using the current model.

        Parameters
        ----------
        y : array-like of shape (n, )
            containing target values
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs
        weights : array-like of shape (n, )
            containing sample weights
        rescale_y : boolean, default: True
            whether to scale the targets back up.
            useful when fitting with an exposure, in which case the count observations
            were scaled into rates. this rescales rates into counts.

        Returns
        -------
        log-likelihood : np.array of shape (n, )
            containing log-likelihood scores
        """
        if rescale_y:
            y = np.round(y * weights).astype("int")

        return self.distribution.log_pdf(y=y, mu=mu, weights=weights).sum()

    def loglikelihood(self, X, y, exposure=None, weights=None):
        """
        Compute the log-likelihood of the dataset using the current model.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        y : array-like of shape (n, )
            containing target values
        exposure : array-like shape (n_samples, ) or None, default: None
            containing exposures
            if None, defaults to array of ones
        weights : array-like of shape (n, )
            containing sample weights

        Returns
        -------
        log-likelihood : np.array of shape (n, )
            containing log-likelihood scores
        """
        y = check_y(y, self.link, self.distribution, verbose=self.verbose)
        mu = self.predict_mu(X)

        if weights is not None:
            weights = np.array(weights).astype("f").ravel()
            weights = check_array(
                weights, name="sample weights", ndim=1, verbose=self.verbose
            )
            check_lengths(y, weights)
        else:
            weights = np.ones_like(y).astype("float64")

        y, weights = self._exposure_to_weights(y, exposure, weights)
        return self._loglikelihood(y, mu, weights=weights, rescale_y=True)

    def fit(
        self,
        X,
        y,
        exposure=None,
        weights=None,
        *,
        _modelmat=None,
        chunk_size=None,
        offset=None,
    ):
        """Fit the generalized additive model.

        Parameters
        ----------
        X : array-like, shape (n_samples, m_features)
            Training vectors, where n_samples is the number of samples
            and m_features is the number of features.

        y : array-like, shape (n_samples, )
            Target values (integers in classification, real numbers in
            regression)
            For classification, labels must correspond to classes.

        exposure : array-like shape (n_samples, ) or None, default: None
            containing exposures
            if None, defaults to array of ones

        weights : array-like shape (n_samples, ) or None, default: None
            containing sample weights
            if None, defaults to array of ones

        chunk_size : int or None, optional (default=None)
            when set, fit with the bam-style chunk-accumulated PIRLS
            (see `GAM.fit`); None keeps the direct path

        offset : array-like shape (n_samples, ) or None, optional
            an offset added to the linear predictor during fitting
            (see `GAM.fit`)

        Returns
        -------
        self : object
            Returns fitted GAM object
        """
        y, weights = self._exposure_to_weights(y, exposure, weights)
        return super(PoissonGAM, self).fit(
            X, y, weights, _modelmat=_modelmat, chunk_size=chunk_size, offset=offset
        )

    def predict(self, X, exposure=None):
        """
        Predict expected value of target given model and input X
        often this is done via expected value of GAM given input X.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features), default: None
            containing the input dataset

        exposure : array-like shape (n_samples, ) or None, default: None
            containing exposures
            if None, defaults to array of ones

        Returns
        -------
        y : np.array of shape (n_samples, )
            containing predicted values under the model
        """
        if not self._is_fitted:
            raise AttributeError("GAM has not been fitted. Call fit first.")

        X = check_X(
            X,
            n_feats=self.statistics_["m_features"],
            edge_knots=self.edge_knots_,
            dtypes=self.dtype,
            features=self.feature,
            verbose=self.verbose,
        )

        if exposure is not None:
            exposure = np.array(exposure).astype("f")
        else:
            exposure = np.ones(X.shape[0]).astype("f")
        check_lengths(X, exposure)

        return self.predict_mu(X) * exposure

    def gridsearch(
        self,
        X,
        y,
        exposure=None,
        weights=None,
        return_scores=False,
        keep_best=True,
        objective="auto",
        **param_grids,
    ):
        """
        Performs a grid search over a space of parameters for a given objective.

        NOTE:
        gridsearch method is lazy and will not remove useless combinations
        from the search space, e.g.

        >> n_splines=np.arange(5,10), fit_splines=[True, False]

        will result in 10 loops, of which 5 are equivalent because
        even though fit_splines==False

        it is not recommended to search over a grid that alternates
        between known scales and unknown scales, as the scores of the
        candidate models will not be comparable.

        Parameters
        ----------
        X : array
            input data of shape (n_samples, m_features)

        y : array
            label data of shape (n_samples, )

        exposure : array-like shape (n_samples, ) or None, default: None
            containing exposures
            if None, defaults to array of ones

        weights : array-like shape (n_samples, ) or None, default: None
            containing sample weights
            if None, defaults to array of ones

        return_scores : boolean, default False
            whether to return the hyperparameters
            and score for each element in the grid

        keep_best : boolean
            whether to keep the best GAM as self.
            default: True

        objective : string, default: 'auto'
            metric to optimize. must be in ['AIC', 'AICc', 'GCV', 'UBRE', 'auto']
            if 'auto', then grid search will optimize GCV for models with unknown
            scale and UBRE for models with known scale.

        **param_grids : dict, default {'lam': np.logspace(-3, 3, 11)}
            pairs of parameters and iterables of floats, or
            parameters and iterables of iterables of floats.

            if iterable of iterables of floats, the outer iterable must have
            length m_features.

            the method will make a grid of all the combinations of the parameters
            and fit a GAM to each combination.


        Returns
        -------
        if return_values == True:
            model_scores : dict
                Contains each fitted model as keys and corresponding
                objective scores as values
        else:
            self, ie possibly the newly fitted model
        """
        y, weights = self._exposure_to_weights(y, exposure, weights)
        return super(PoissonGAM, self).gridsearch(
            X,
            y,
            weights=weights,
            return_scores=return_scores,
            keep_best=keep_best,
            objective=objective,
            **param_grids,
        )


class ZeroInflatedPoissonGAM(PoissonGAM):
    """Zero-inflated Poisson GAM (#264): a latent Poisson GAM with a
    constant structural-zero probability, fitted by the EM alternation
    of Lambert (1992, Technometrics 34(1):1-14).

    The zero-inflated Poisson is a two-part mixture, not an
    exponential dispersion family:

        P(Y = 0) = pi + (1 - pi) exp(-mu)
        P(Y = y) = (1 - pi) exp(-mu) mu^y / y!,   y > 0

        E[Y] = (1 - pi) mu
        Var[Y] = (1 - pi) mu (1 + pi mu)

    with ``mu`` the latent count intensity (what the spline terms
    model) and ``pi`` the structural-zero probability. Each EM pass
    computes the posterior structural-zero responsibilities of the
    exact zeros, re-estimates ``pi`` in closed form, and re-fits the
    latent Poisson GAM weighted by ``(1 - responsibility)``.

    ``predict_mu`` reports the latent intensity: the marginal mean of
    the response is ``(1 - pi_) * predict_mu(X)``. The deviance and
    scale statistics reflect the latent Poisson component; the public
    ``loglikelihood()`` is the ZIP mixture likelihood, and the
    likelihood-derived statistics (log-likelihood, AIC, AICc, pseudo
    R2) are recomputed with unit weights after the EM; the AIC/AICc
    parameter count adds one for ``pi`` when it is estimated.

    Parameters
    ----------
    pi : float or None, optional (default=None)
        the structural-zero probability. If None it is estimated by
        the EM (initialized from the excess zeros); if a float in
        [0, 1) it is user-fixed and only the latent intensity is
        estimated. The fitted value is exposed as ``pi_``.

    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.
    """

    _score_only_supported = False

    def __init__(
        self,
        terms=None,
        pi=None,
        max_iter=100,
        tol=0.0001,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        super(ZeroInflatedPoissonGAM, self).__init__(
            terms=terms,
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )
        self.pi = pi

    def _validate_params(self):
        """Validate the zero-inflation parameter as well as the base
        parameters (set_params and direct attribute assignment bypass
        __init__).
        """
        if self.pi is not None and not 0 <= self.pi < 1:
            raise ValueError(
                f"pi must be None or in [0, 1) for the zero-inflated "
                f"Poisson model; found: {self.pi}"
            )
        return super(ZeroInflatedPoissonGAM, self)._validate_params()

    @property
    def pi_(self):
        """The fitted structural-zero probability (the EM estimate, or
        the user-specified ``pi``).
        """
        return self.pi

    def _structural_responsibility(self, X, y):
        """E-step (Lambert 1992): the posterior probability that an
        exact zero is structural,
        ``r_i = pi / (pi + (1 - pi) exp(-mu_i))``; zero for positive
        observations.
        """
        if not self.pi:
            return np.zeros(len(y))
        mu = self.predict_mu(X)
        return np.where(
            np.asarray(y) == 0,
            self.pi / (self.pi + (1.0 - self.pi) * np.exp(-mu)),
            0.0,
        )

    def fit(self, X, y, exposure=None, weights=None, *, _modelmat=None):
        """Fit the latent Poisson GAM and the structural-zero
        probability by EM alternation (Lambert 1992): each pass
        re-estimates ``pi`` in closed form from the zero
        responsibilities and re-fits the latent Poisson GAM weighted
        by ``(1 - responsibility)``, until the ZIP log-likelihood of
        the data improves by less than 1e-6 (relative), with a hard
        cap of 50 passes (a warning is issued on exhaustion; the ZIP
        EM is known to converge slowly when the zero fraction is
        high). A user-fixed ``pi`` skips the pi updates.

        exposure is not supported for the zero-inflated model (the ZIP
        likelihood assumes integer counts): passing it raises
        ``ValueError``.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        y : array-like of shape (n_samples, )
            containing target values
        exposure : None
            must be None: exposure is not supported for the
            zero-inflated model
        weights : array-like of shape (n_samples, ), optional
            containing sample weights

        Returns
        -------
        self : the fitted GAM
        """
        if exposure is not None:
            raise ValueError(
                "exposure is not supported for ZeroInflatedPoissonGAM: "
                "the ZIP likelihood assumes integer counts"
            )
        fixed = self.pi is not None
        if weights is None:
            weights = np.ones(len(y))
        with self._refits(X, _modelmat) as design:
            # the initial latent fit: a plain (weighted) Poisson GAM
            super(ZeroInflatedPoissonGAM, self).fit(
                X, y, weights=weights, _modelmat=design
            )
            if not fixed:
                # initialize pi from the excess zeros (Lambert 1992):
                # observed zeros minus the Poisson-expected zeros
                pi_init = (
                    float(np.sum(np.asarray(y) == 0))
                    - float(np.sum(np.exp(-self.predict_mu(X))))
                ) / len(y)
                self.pi = max(0.0, pi_init)
            prev_ll = None
            for _ in range(50):
                r = self._structural_responsibility(X, y)
                super(ZeroInflatedPoissonGAM, self).fit(
                    X, y, weights=weights * (1.0 - r), _modelmat=design
                )
                self.pi = self.pi if fixed else float(np.mean(r))
                # stop on the objective: the EM monotonically improves the
                # ZIP log-likelihood of the data, and the parameter drift
                # can be slow even when the likelihood has settled
                ll = self._loglikelihood(y, self.predict_mu(X), weights=None)
                if prev_ll is not None and (ll - prev_ll) <= 1e-6 * max(1.0, abs(ll)):
                    break
                prev_ll = ll
            else:
                warnings.warn("ZeroInflatedPoissonGAM EM did not converge")
        # the EM's (1 - r) weights are fitting machinery, not the
        # likelihood of the data: recompute the likelihood-derived
        # statistics with unit weights from the final state; pi counts
        # as one estimated parameter unless the user fixed it
        mu = self.predict_mu(X)
        ll = self._loglikelihood(y, mu, weights=None)
        self.statistics_["loglikelihood"] = ll
        n_params = self.statistics_["edof"] + (0 if fixed else 1)
        aic = -2 * ll + 2 * n_params
        self.statistics_["AIC"] = aic
        self.statistics_["AICc"] = aic + 2 * (n_params + 1) * (n_params + 2) / (
            len(y) - n_params - 2
        )
        self._estimate_r2(X=X, y=y, mu=mu, weights=None)
        return self

    def loglikelihood(self, X, y, exposure=None, weights=None):
        """
        Compute the log-likelihood of the dataset under the
        zero-inflated Poisson model. exposure is not supported (the
        ZIP likelihood assumes integer counts): passing it raises
        ``ValueError``.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        y : array-like of shape (n_samples, )
            containing target values
        exposure : None
            must be None: exposure is not supported for the
            zero-inflated model
        weights : array-like of shape (n_samples, ), optional
            containing sample weights

        Returns
        -------
        log-likelihood : float
            containing the summed log-likelihood
        """
        if exposure is not None:
            raise ValueError(
                "exposure is not supported for ZeroInflatedPoissonGAM: "
                "the ZIP likelihood assumes integer counts"
            )
        return super(ZeroInflatedPoissonGAM, self).loglikelihood(X, y, weights=weights)

    def predict(self, X, exposure=None):
        """Predict the latent intensity mu given X. exposure is not
        supported for the zero-inflated model: passing it raises
        ``ValueError``.
        """
        if exposure is not None:
            raise ValueError("exposure is not supported for ZeroInflatedPoissonGAM")
        return super(ZeroInflatedPoissonGAM, self).predict(X)

    def gridsearch(
        self,
        X,
        y,
        exposure=None,
        weights=None,
        return_scores=False,
        keep_best=True,
        objective="auto",
        **param_grids,
    ):
        """Gridsearch over the hyperparameters. exposure is not
        supported for the zero-inflated model (the ZIP likelihood
        assumes integer counts): passing it raises ``ValueError``.
        """
        if exposure is not None:
            raise ValueError(
                "exposure is not supported for ZeroInflatedPoissonGAM: "
                "the ZIP likelihood assumes integer counts"
            )
        return super(ZeroInflatedPoissonGAM, self).gridsearch(
            X,
            y,
            weights=weights,
            return_scores=return_scores,
            keep_best=keep_best,
            objective=objective,
            **param_grids,
        )

    def _loglikelihood(self, y, mu, weights=None, rescale_y=True):
        """
        The zero-inflated Poisson log-likelihood (Lambert 1992): the
        structural-zero atom ``log(pi + (1 - pi) exp(-mu))`` at the
        exact zeros and ``log(1 - pi) + Poisson logpmf`` at the counts.
        Sample weights multiply the per-observation log-likelihood;
        exposure rescaling is not supported for the zero-inflated
        model (``rescale_y`` is accepted for signature compatibility
        and ignored).

        Returns
        -------
        log-likelihood : float
            containing the summed log-likelihood
        """
        pi = 0.0 if self.pi is None else self.pi
        y = np.asarray(y)
        mu = np.asarray(mu, dtype=float)
        if weights is None:
            weights = np.ones_like(mu)
        zero = y == 0
        out = np.empty(np.shape(y), dtype=float)
        log_pi = np.log(pi) if pi > 0 else -np.inf
        out[zero] = np.logaddexp(log_pi, np.log1p(-pi) - mu[zero])
        out[~zero] = np.log1p(-pi) + sp.stats.poisson.logpmf(y[~zero], mu[~zero])
        return np.sum(weights * out)


class NegativeBinomialGAM(DistributionParamMixin, GAM):
    """Negative Binomial GAM (#110).

    This is a GAM with a negative binomial (NB2) error distribution and
    a log link. The dispersion parameter ``alpha`` is user-specified
    and not estimated by fitting; larger ``alpha`` approaches
    `PoissonGAM` (the variance function ``mu + mu**2 / alpha``
    approaches ``mu``).

    Parameters
    ----------
    alpha : float, optional (default=1.0)
        dispersion parameter of the NB2 variance function; must be > 0

    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.

        For example:

        >>> NegativeBinomialGAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.
    """

    _dist_param = "alpha"

    def __init__(
        self,
        terms=None,
        alpha=1.0,
        max_iter=100,
        tol=0.0001,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        super(NegativeBinomialGAM, self).__init__(
            terms=terms,
            distribution=NegativeBinomialDist(alpha),
            link="log",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )
        # ignore any variables
        self._exclude += ["distribution", "link"]

    def _loglikelihood(self, y, mu, weights=None, rescale_y=True):
        """
        Compute the log-likelihood of the dataset using the current model.

        Parameters
        ----------
        y : array-like of shape (n, )
            containing target values
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs
        weights : array-like of shape (n, )
            containing sample weights
        rescale_y : boolean, default: True
            whether to scale the targets back up.
            useful when fitting with an exposure, in which case the count observations
            were scaled into rates. this rescales rates into counts.

        Returns
        -------
        log-likelihood : np.array of shape (n, )
            containing log-likelihood scores
        """
        if rescale_y:
            y = np.round(y * weights).astype("int")

        return self.distribution.log_pdf(y=y, mu=mu, weights=weights).sum()

    def loglikelihood(self, X, y, exposure=None, weights=None):
        """
        Compute the log-likelihood of the dataset using the current model.

        exposure follows the Poisson convention (counts are rates times
        exposure); the NB dispersion alpha applies to the count scale,
        so the reported likelihood is the fixed-alpha count-scale
        likelihood.

        Parameters
        ----------
        X : array-like of shape (n_samples, m_features)
            containing the input dataset
        y : array-like of shape (n, )
            containing target values
        exposure : array-like shape (n_samples, ) or None, default: None
            containing exposures
        weights : array-like of shape (n, )
            containing sample weights

        Returns
        -------
        log-likelihood : np.array of shape (n, )
            containing log-likelihood scores
        """
        y = check_y(y, self.link, self.distribution, verbose=self.verbose)
        mu = self.predict_mu(X)

        if weights is not None:
            weights = np.array(weights).astype("f").ravel()
            weights = check_array(
                weights, name="sample weights", ndim=1, verbose=self.verbose
            )
            check_lengths(y, weights)
        else:
            weights = np.ones_like(y).astype("float64")

        y, weights = self._exposure_to_weights(y, exposure, weights)
        return self._loglikelihood(y, mu, weights=weights, rescale_y=True)


class GammaGAM(GAM):
    """Gamma GAM.

    This is a GAM with a Gamma error distribution, and a log link.

    NB
    Although canonical link function for the Gamma GLM is the inverse link,
    this function can create problems for numerical software because it becomes
    difficult to enforce the requirement that the mean of the Gamma distribution
    be positive. The log link guarantees this.

    If you need to use the inverse link function, simply construct a custom GAM:

    >>> from origam import GAM
    >>> gam = GAM(distribution='gamma', link='inverse')


    Parameters
    ----------
    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.

        For example:

        >>> GAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.

    callbacks : list of str or list of CallBack objects, optional
        Names of callback objects to call during the optimization loop.

    fit_intercept : bool, optional
        Specifies if a constant (a.k.a. bias or intercept) should be
        added to the decision function.
        Note: the intercept receives no smoothing penalty.

    max_iter : int, optional
        Maximum number of iterations allowed for the solver to converge.

    tol : float, optional
        Tolerance for stopping criteria.

    verbose : bool, optional
        whether to show pyGAM warnings.

    Attributes
    ----------
    coef_ : array, shape (n_classes, m_features)
        Coefficient of the features in the decision function.
        If fit_intercept is True, then self.coef_[-1] will contain the bias.

    statistics_ : dict
        Dictionary containing model statistics like GCV/UBRE scores, AIC/c,
        parameter covariances, estimated degrees of freedom, etc.

    logs_ : dict
        Dictionary containing the outputs of any callbacks at each
        optimization loop.

        The logs are structured as ``{callback: [...]}``

    References
    ----------
    | Simon N. Wood, 2006
    | Generalized Additive Models: an introduction with R
    |
    | Hastie, Tibshirani, Friedman
    | The Elements of Statistical Learning
    | http://www.stat.ucla.edu/~ywu/research/documents/BOOKS/ElementsLearningII.pdf

    | Paul Eilers, Brian Marx, and Maria Durbán, 2015
    | Twenty years of P-splines
    | https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content
    """

    def __init__(
        self,
        terms="auto",
        max_iter=100,
        tol=1e-4,
        scale=None,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        self.scale = scale
        super(GammaGAM, self).__init__(
            terms=terms,
            distribution=GammaDist(scale=self.scale),
            link="log",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )

        self._exclude += ["distribution", "link"]

    def _validate_params(self):
        """
        Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.distribution = GammaDist(scale=self.scale)
        super(GammaGAM, self)._validate_params()


class InvGaussGAM(GAM):
    """Inverse Gaussian GAM.

    This is a GAM with an Inverse Gaussian error distribution, and a log link.

    NB
    Although canonical link function for the Inverse Gaussian GLM is the inverse squared
    link, this function can create problems for numerical software because it becomes
    difficult to enforce the requirement that the mean of the Inverse Gaussian
    distribution be positive. The log link guarantees this.

    If you need to use the inverse squared link function, simply construct a custom GAM:

    >>> from origam import GAM
    >>> gam = GAM(distribution='inv_gauss', link='inv_squared')


    Parameters
    ----------
    terms : expression specifying terms to model, optional.

        By default a univariate spline term will be allocated for each feature.

        For example:

        >>> GAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.

    callbacks : list of str or list of CallBack objects, optional
        Names of callback objects to call during the optimization loop.

    fit_intercept : bool, optional
        Specifies if a constant (a.k.a. bias or intercept) should be
        added to the decision function.
        Note: the intercept receives no smoothing penalty.

    max_iter : int, optional
        Maximum number of iterations allowed for the solver to converge.

    tol : float, optional
        Tolerance for stopping criteria.

    verbose : bool, optional
        whether to show pyGAM warnings.

    Attributes
    ----------
    coef_ : array, shape (n_classes, m_features)
        Coefficient of the features in the decision function.
        If fit_intercept is True, then self.coef_[-1] will contain the bias.

    statistics_ : dict
        Dictionary containing model statistics like GCV/UBRE scores, AIC/c,
        parameter covariances, estimated degrees of freedom, etc.

    logs_ : dict
        Dictionary containing the outputs of any callbacks at each
        optimization loop.

        The logs are structured as ``{callback: [...]}``

    References
    ----------
    | Simon N. Wood, 2006
    | Generalized Additive Models: an introduction with R
    |
    | Hastie, Tibshirani, Friedman
    | The Elements of Statistical Learning
    | http://www.stat.ucla.edu/~ywu/research/documents/BOOKS/ElementsLearningII.pdf

    | Paul Eilers, Brian Marx, and Maria Durbán, 2015
    | Twenty years of P-splines
    | https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content
    """

    def __init__(
        self,
        terms="auto",
        max_iter=100,
        tol=1e-4,
        scale=None,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        verbose=False,
        **kwargs,
    ):
        self.scale = scale
        super(InvGaussGAM, self).__init__(
            terms=terms,
            distribution=InvGaussDist(scale=self.scale),
            link="log",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )

        self._exclude += ["distribution", "link"]

    def _validate_params(self):
        """
        Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.distribution = InvGaussDist(scale=self.scale)
        super(InvGaussGAM, self)._validate_params()


class ExpectileGAM(GAM):
    """Expectile GAM.

    This is a GAM with a Normal distribution and an Identity Link,
    but minimizing the Least Asymmetrically Weighted Squares

    .. hint::
       In general, a quantile of value `q` will NOT equal an expectile of value `q`.

       However, we can automatically search for the for a desired quantile:

       >>>  ExpectileGAM().fit_quantile(0.95, X, y)

    Parameters
    ----------
    terms : expression specifying terms to model, default: 'auto'.

        By default a univariate spline term will be allocated for each feature.

        We can be more specific:

        >>> ExpectileGAM(s(0) + l(1) + f(2) + te(3, 4))

        will fit a spline term on feature 0, a linear term on feature 1,
        a factor term on feature 2, and a tensor term on features 3 and 4.

    expectile : float on [0, 1], default: 0.5,
        expectile to fit.

        .. note::
           In general an quantile of value `q` will NOT equal an expectile of value `q`

           However, we can automatically search for the expectile that maximally approximates a quantile.

           For example, we can fit a model equivalent to the ``0.95`` quantile:

           >>>  ExpectileGAM().fit_quantile(0.95, X, y)

    callbacks : list of str or list of CallBack objects, optional
        Names of callback objects to call during the optimization loop.

    fit_intercept : bool, optional
        Specifies if a constant (a.k.a. bias or intercept) should be
        added to the decision function.

        .. note::
           The intercept receives no smoothing penalty.

    max_iter : int, optional
        Maximum number of iterations allowed for the solver to converge.

    tol : float, optional
        Tolerance for stopping criteria.

    verbose : bool, optional
        whether to show pyGAM warnings.

    Attributes
    ----------
    coef_ : array, shape (n_classes, m_features)
        Coefficient of the features in the decision function.
        If fit_intercept is True, then self.coef_[-1] will contain the bias.

    statistics_ : dict
        Dictionary containing model statistics like GCV/UBRE scores, AIC/c,
        parameter covariances, estimated degrees of freedom, etc.

    logs_ : dict
        Dictionary containing the outputs of any callbacks at each
        optimization loop.

        The logs are structured as ``{callback: [...]}``

    References
    ----------
    | Simon N. Wood, 2006
    | Generalized Additive Models: an introduction with R
    |
    | Hastie, Tibshirani, Friedman
    | The Elements of Statistical Learning
    | http://www.stat.ucla.edu/~ywu/research/documents/BOOKS/ElementsLearningII.pdf

    | Paul Eilers, Brian Marx, and Maria Durbán, 2015
    | Twenty years of P-splines
    | https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content
    """

    def __init__(
        self,
        terms="auto",
        max_iter=100,
        tol=1e-4,
        scale=None,
        callbacks=["deviance", "diffs"],
        fit_intercept=True,
        expectile=0.5,
        verbose=False,
        **kwargs,
    ):
        self.scale = scale
        self.expectile = expectile
        super(ExpectileGAM, self).__init__(
            terms=terms,
            distribution=NormalDist(scale=self.scale),
            link="identity",
            max_iter=max_iter,
            tol=tol,
            callbacks=callbacks,
            fit_intercept=fit_intercept,
            verbose=verbose,
            **kwargs,
        )

        self._exclude += ["distribution", "link"]

    def _validate_params(self):
        """
        Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if self.expectile >= 1 or self.expectile <= 0:
            raise ValueError(f"expectile must be in (0,1), but found {self.expectile}")
        self.distribution = NormalDist(scale=self.scale)
        super(ExpectileGAM, self)._validate_params()

    def _W(self, mu, weights, y=None):
        """
        Compute the PIRLS weights for model predictions.

        TODO lets verify the formula for this.
        if we use the square root of the mu with the stable opt,
        we get the same results as when we use non-sqrt mu with naive opt.

        this makes me think that they are equivalent.

        also, using non-sqrt mu with stable opt gives very small edofs
        for even lam=0.001 and the parameter variance is huge. this seems strange to me.

        computed [V * d(link)/d(mu)] ^(-1/2) by hand and the math checks out as hoped.

        ive since moved the square to the naive pirls method to make the code modular.

        Parameters
        ----------
        mu : array-like of shape (n_samples, )
            expected value of the targets given the model and inputs
        weights : array-like of shape (n_samples, )
            containing sample weights
        y = array-like of shape (n_samples, ) or None, default None
            useful for computing the asymmetric weight.

        Returns
        -------
        weights : scipy.sparse array of shape (n_samples, n_samples)
        """
        # asymmetric weight
        asym = (y > mu) * self.expectile + (y <= mu) * (1 - self.expectile)

        return sp.sparse.diags(
            (
                self.link.gradient(mu, self.distribution) ** 2
                * self.distribution.V(mu=mu)
                * weights**-1
            )
            ** -0.5
            * asym**0.5
        )

    def _get_quantile_ratio(self, X, y):
        """Find the empirical quantile of the model.

        Parameters
        ----------
        X : array-like, shape (n_samples, m_features)
            Training vectors, where n_samples is the number of samples
            and m_features is the number of features.
        y : array-like, shape (n_samples, )
            Target values (integers in classification, real numbers in
            regression)
            For classification, labels must correspond to classes.

        Returns
        -------
        ratio : float on [0, 1]
        """
        y_pred = self.predict(X)
        return (y_pred > y).mean()

    def fit_quantile(self, X, y, quantile, max_iter=20, tol=0.01, weights=None):
        """Fit ExpectileGAM to a desired quantile via binary search.

        Parameters
        ----------
        X : array-like, shape (n_samples, m_features)
            Training vectors, where n_samples is the number of samples
            and m_features is the number of features.
        y : array-like, shape (n_samples, )
            Target values (integers in classification, real numbers in
            regression)
            For classification, labels must correspond to classes.
        quantile : float on (0, 1)
            desired quantile to fit.
        max_iter : int, default: 20
            maximum number of binary search iterations to perform
        tol : float > 0, default: 0.01
            maximum distance between desired quantile and fitted quantile
        weights : array-like shape (n_samples, ) or None, default: None
            containing sample weights
            if None, defaults to array of ones

        Returns
        -------
        self : fitted GAM object
        """

        def _within_tol(a, b, tol):
            return np.abs(a - b) <= tol

        # validate arguments
        if quantile <= 0 or quantile >= 1:
            raise ValueError(f"quantile must be on (0, 1), but found {quantile}")

        if tol <= 0:
            raise ValueError(f"tol must be float > 0 {tol}")

        if max_iter <= 0:
            raise ValueError(f"max_iter must be int > 0 {max_iter}")

        # perform a first fit if necessary
        if not self._is_fitted:
            self.fit(X, y, weights=weights)

        # do binary search
        max_ = 1.0
        min_ = 0.0
        ratio = self._get_quantile_ratio(X, y)
        if _within_tol(ratio, quantile, tol):
            return self
        with self._refits(X) as design:
            for _ in range(max_iter):
                if ratio < quantile:
                    min_ = self.expectile
                else:
                    max_ = self.expectile
                self.set_params(expectile=(max_ + min_) / 2.0)
                self.fit(X, y, weights=weights, _modelmat=design)
                ratio = self._get_quantile_ratio(X, y)
                if _within_tol(ratio, quantile, tol):
                    break

        # print diagnostics
        if not _within_tol(ratio, quantile, tol) and self.verbose:
            warnings.warn("maximum iterations reached")

        return self

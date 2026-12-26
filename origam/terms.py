"""Terms"""

import warnings
from abc import ABCMeta, abstractmethod, abstractproperty
from collections import defaultdict
from copy import deepcopy

import numpy as np
import scipy as sp

# the factor-by expansion cap (#305/#289/#238): each level adds a full
# spline block and dense statistics scale with the square of the total
# coefficient count
MAX_FACTOR_BY_LEVELS = 1000

from origam import _design
from origam.core import Core, nice_repr
from origam.penalties import CONSTRAINTS, PENALTIES
from origam.utils import (
    b_spline_basis,
    check_param,
    dense_col,
    flatten,
    gen_edge_knots,
    isiterable,
    tensor_product,
)


class Term(Core):
    """Creates an instance of a Term.

    Parameters
    ----------
    feature : int
        Index of the feature to use for the feature function.

    lam :  float or iterable of floats
        Strength of smoothing penalty. Must be a positive float.
        Larger values enforce stronger smoothing.

        If single value is passed, it will be repeated for every penalty.

        If iterable is passed, the length of `lam` must be equal to the
        length of `penalties`

    lam_bounds : float or iterable of floats, optional (default: None)
        Minimum smoothing bound, following Wood (2006) pg 177: the
        penalty matrix H = sum(b_i * S_i) is added to the term penalty,
        imposing a floor on the smoothing associated with each penalty.

        If a single value is passed, it will be repeated for every
        penalty. If an iterable is passed, the length of `lam_bounds`
        must be equal to the length of `penalties`.

    penalties : {'auto', 'derivative', 'l2', None} or callable or iterable
        Type of smoothing penalty to apply to the term.

        If an iterable is used, multiple penalties are applied to the term.
        The length of the iterable must match the length of `lam`.

        If 'auto', then 2nd derivative smoothing for 'numerical' dtypes,
        and L2/ridge smoothing for 'categorical' dtypes.

        Custom penalties can be passed as a callable.

    constraints : {None, 'convex', 'concave', 'monotonic_inc', 'monotonic_dec'}
        or callable or iterable

        Type of constraint to apply to the term.

        If an iterable is used, multiple penalties are applied to the term.

    dtype : {'numerical', 'categorical'}
        String describing the data-type of the feature.

    fit_linear : bool
        whether to fit a linear model of the feature

    fit_splines : bool
        whether to fit spliens to the feature

    Attributes
    ----------
    n_coefs : int
        Number of coefficients contributed by the term to the model

    istensor : bool
        whether the term is a tensor product of sub-terms

    isintercept : bool
        whether the term is an intercept

    hasconstraint : bool
        whether the term has any constraints

    info : dict
        contains dict with the sufficient information to duplicate the term
    """

    __metaclass__ = ABCMeta

    def __init__(
        self,
        feature,
        lam=0.6,
        lam_bounds=None,
        dtype="numerical",
        fit_linear=False,
        fit_splines=True,
        penalties="auto",
        constraints=None,
        verbose=False,
    ):
        self.feature = feature

        self.lam = lam
        # Wood (2006) pg 177: minimum-smoothing bound; only spline terms
        # apply it, but every term accepts it so term info round-trips (#26)
        self.lam_bounds = lam_bounds
        self.dtype = dtype
        self.fit_linear = fit_linear
        self.fit_splines = fit_splines
        self.penalties = penalties
        self.constraints = constraints
        self.verbose = verbose

        if not (hasattr(self, "_name")):
            self._name = "term"

        super(Term, self).__init__(name=self._name)
        self._validate_arguments()

    def __len__(self):
        return 1

    def __eq__(self, other):
        if isinstance(other, Term):
            return self.info == other.info
        return False

    def __radd__(self, other):
        return TermList(other, self)

    def __add__(self, other):
        return TermList(self, other)

    def __mul__(self, other):
        raise NotImplementedError()

    def __repr__(self):
        if hasattr(self, "_minimal_name"):
            name = self._minimal_name
        else:
            name = self.__class__.__name__

        features = [] if self.feature is None else self.feature
        features = np.atleast_1d(features).tolist()
        return nice_repr(
            name,
            {},
            line_width=self._line_width,
            line_offset=self._line_offset,
            decimals=4,
            args=features,
        )

    def _validate_arguments(self):
        """Method to sanitize model parameters."""
        # dtype
        if self.dtype not in ["numerical", "categorical"]:
            raise ValueError(
                "dtype must be in ['numerical','categorical'], "
                f"but found dtype = {self.dtype}"
            )

        # fit_linear XOR fit_splines
        if self.fit_linear == self.fit_splines:
            raise ValueError(
                "term must have fit_linear XOR fit_splines, but found: "
                f"fit_linear= {self.fit_linear}, fit_splines={self.fit_splines}"
            )

        # penalties
        if not isiterable(self.penalties):
            self.penalties = [self.penalties]

        for i, p in enumerate(self.penalties):
            if not (hasattr(p, "__call__") or (p in PENALTIES) or (p is None)):
                raise ValueError(
                    "penalties must be callable or in "
                    f"{list(PENALTIES.keys())}, but found {p} for {i}th penalty"
                )

        # check lams and distribute to penalties
        if not isiterable(self.lam):
            self.lam = [self.lam]

        for lam in self.lam:
            check_param(lam, param_name="lam", dtype="float", constraint=">= 0")

        if len(self.lam) == 1:
            self.lam = self.lam * len(self.penalties)

        if len(self.lam) != len(self.penalties):
            raise ValueError(
                f"expected 1 lam per penalty, but found lam = {self.lam}, penalties = {self.penalties}"
            )

        # check lam_bounds: a real bound (or one per penalty) added to the
        # penalty (#26)
        if self.lam_bounds is not None:
            if not isiterable(self.lam_bounds):
                self.lam_bounds = [self.lam_bounds]
            for bound in self.lam_bounds:
                check_param(
                    bound, param_name="lam_bounds", dtype="float", constraint=">= 0"
                )
            if len(self.lam_bounds) == 1:
                self.lam_bounds = list(self.lam_bounds) * len(self.penalties)
            if len(self.lam_bounds) != len(self.penalties):
                raise ValueError(
                    "expected 1 lam_bounds per penalty, but found "
                    f"lam_bounds = {self.lam_bounds}, penalties = {self.penalties}"
                )

        # constraints
        if not isiterable(self.constraints):
            self.constraints = [self.constraints]

        for i, c in enumerate(self.constraints):
            if not (hasattr(c, "__call__") or (c in CONSTRAINTS) or (c is None)):
                raise ValueError(
                    "constraints must be callable or in "
                    f"{list(CONSTRAINTS.keys())}, but found {c} for {i}th constraint"
                )

        return self

    @property
    def istensor(self):
        return isinstance(self, TensorTerm)

    @property
    def isintercept(self):
        return isinstance(self, Intercept)

    @property
    def info(self):
        """Get information about this term.

        Returns
        -------
        dict
            the information to duplicate this term
        """
        info = self.get_params()
        info.update({"term_type": self._name})
        return info

    @classmethod
    def build_from_info(cls, info):
        """Build a Term instance from a dict.

        Parameters
        ----------
        cls : class

        info : dict
            contains all information needed to build the term

        Return
        ------
        Term instance
        """
        info = deepcopy(info)
        if "term_type" in info:
            cls_ = TERMS[info.pop("term_type")]

            if issubclass(cls_, MetaTermMixin):
                return cls_.build_from_info(info)
        else:
            cls_ = cls
        return cls_(**info)

    @property
    def hasconstraint(self):
        """bool, whether the term has any constraints."""
        return np.not_equal(np.atleast_1d(self.constraints), None).any()

    def _has_effective_constraint(self):
        """bool: any constraint other than the no-op 'none' (#530).

        'none' is an explicit no-constraint and must not suppress the
        sum-to-zero reparametrization.
        """
        return any(
            c is not None and c != "none" for c in np.atleast_1d(self.constraints)
        )

    @property
    @abstractproperty
    def n_coefs(self):
        """Number of coefficients contributed by the term to the model."""
        pass

    @abstractmethod
    def compile(self, X, verbose=False):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            Input dataset

        verbose : bool
            whether to show warnings

        Returns
        -------
        self
            the term, for call chaining
        """
        return self

    @abstractmethod
    def build_columns(self, X, verbose=False):
        """Construct the model matrix columns for the term.

        Parameters
        ----------
        X : array-like
            Input dataset with n rows

        verbose : bool
            whether to show warnings

        Returns
        -------
        scipy sparse array with n rows
        """
        pass

    def _raw_coef_size(self):
        """Coefficient count before the sum-to-zero reduction."""
        return self.n_coefs

    # -- run representation, see origam/_design.py --------------------------

    def _raw_width(self):
        """Number of raw columns stored by the runs (one by default)."""
        return 1

    def _run_lengths(self):
        """Consecutive non-zeros per row of every run."""
        return [1]

    def _run_transform(self):
        """Sparse (raw width, n_coefs) map from coefficients to raw columns."""
        return sp.sparse.eye_array(1, format="csc")

    def _runs(self, X):
        """(starts, vals): one start vector and one (n, length) block per run."""
        raise NotImplementedError

    def build_penalties(self, verbose=False):
        """
        Builds the GAM block-diagonal penalty matrix in quadratic form
        out of penalty matrices specified for each feature.

        each feature penalty matrix is multiplied by a lambda for that feature.

        so for m features:
        P = block_diag[lam0 * P0, lam1 * P1, lam2 * P2, ... , lamm * Pm]

        Returns
        -------
        P : sparse CSC matrix containing the model penalties in quadratic form
        """
        if self.isintercept:
            return np.array([[0.0]])

        Ps = []
        base_matrices = []
        Z = getattr(self, "_sum_to_zero_Z_", None)
        suppressed = getattr(self, "_suppress_sum_to_zero", False)
        if Z is not None and suppressed:
            # unreachable at fit time (compile deletes marginal Zs under
            # suppression); guarded so a restored inconsistent state
            # cannot conjugate with the wrong metric
            Z = None
        # with the transform the penalties act on the original
        # coefficients (beta = Z alpha) and are conjugated below;
        # without it (uncompiled term) everything stays at n_coefs
        m_size = self._raw_coef_size() if Z is not None else self.n_coefs
        for penalty, lam in zip(self.penalties, self.lam):
            if penalty == "auto":
                if self.dtype == "numerical":
                    if self._name == "spline_term":
                        if self.basis in ["cp"]:
                            penalty = "periodic"
                        else:
                            penalty = "derivative"
                    else:
                        penalty = "l2"
                if self.dtype == "categorical":
                    penalty = "l2"
            if penalty is None:
                penalty = "none"
            if penalty in PENALTIES:
                penalty = PENALTIES[penalty]

            P = penalty(m_size, coef=None)  # penalties dont need coef
            base_matrices.append(P)
            Ps.append(np.multiply(P, lam))
        total = np.sum(Ps)
        # Wood (2006) pg 177: the minimum-smoothing matrix H = sum(b_i * S_i)
        # is added to the term penalty (#26), one bound per penalty
        bounds = self.lam_bounds
        if bounds is not None:
            total = total + np.sum(
                [np.multiply(M, b) for M, b in zip(base_matrices, bounds)]
            )
        if Z is not None:
            # sum-to-zero identifiability (#530, #24): the penalty acts
            # on the original coefficients beta = Z alpha
            total = sp.sparse.csc_array(total)
            total = Z.T.dot(total).dot(Z)
        return total

    def build_constraints(self, coef, constraint_lam, constraint_l2):
        """
        Builds the GAM block-diagonal constraint matrix in quadratic form
        out of constraint matrices specified for each feature.

        behaves like a penalty, but with a very large lambda value, ie 1e6.

        The constraint is built from the term's current state:

        Parameters
        ----------
        coef : array-like
            the coefficients of the term

        constraint_lam : float
            the penalty to impose on the constraint (typically a very
            large number)

        constraint_l2 : float
            the loading to improve the numerical conditioning of the
            constraint matrix (typically a very small number)

        Returns
        -------
        C : sparse CSC matrix containing the model constraints in quadratic form
        """
        if self.isintercept:
            return np.array([[0.0]])

        Z = getattr(self, "_sum_to_zero_Z_", None)
        if Z is not None and not getattr(self, "_suppress_sum_to_zero", False):
            # the reduced coefficients alpha parametrize the original
            # coefficients as beta = Z alpha; the violation masks are
            # defined on beta
            coef = Z.dot(np.asarray(coef).ravel())
            m_size = self._raw_coef_size()
        else:
            # uncompiled term: size-consistent with n_coefs
            m_size = self.n_coefs
            Z = None

        Cs = []
        for constraint in self.constraints:
            if constraint is None:
                constraint = "none"
            if constraint in CONSTRAINTS:
                constraint = CONSTRAINTS[constraint]

            C = constraint(m_size, coef) * constraint_lam
            Cs.append(C)

        Cs = np.sum(Cs)
        if Z is not None:
            Cs = Z.T.dot(sp.sparse.csc_array(Cs)).dot(Z)

        # improve condition
        if Cs.nnz > 0:
            Cs += sp.sparse.diags(constraint_l2 * np.ones(Cs.shape[0]))

        return Cs


class MetaTermMixin:
    _plural = [
        "feature",
        "dtype",
        "fit_linear",
        "fit_splines",
        "lam",
        "lam_bounds",
        "n_splines",
        "spline_order",
        "constraints",
        "penalties",
        "basis",
        "edge_knots_",
    ]
    _term_location = "_terms"

    def _super_get(self, name):
        return super(MetaTermMixin, self).__getattribute__(name)

    def _super_has(self, name):
        try:
            self._super_get(name)
            return True
        except AttributeError:
            return False

    def _has_terms(self):
        """bool, whether the instance has any sub-terms."""
        loc = self._super_get("_term_location")
        return (
            self._super_has(loc)
            and isiterable(self._super_get(loc))
            and len(self._super_get(loc)) > 0
            and all([isinstance(term, Term) for term in self._super_get(loc)])
        )

    def _get_terms(self):
        """Get the terms in the instance.

        Returns
        -------
        list
            the terms in the instance
        """
        if self._has_terms():
            return getattr(self, self._term_location)

    def __setattr__(self, name, value):
        if self._has_terms() and name in self._super_get("_plural"):
            self._distribute_plural(name, value, validate=True)
            return
        super(MetaTermMixin, self).__setattr__(name, value)

    def _distribute_plural(self, name, value, validate=True):
        """
        Distribute a plural parameter's values over the sub-terms.

        Parameters
        ----------
        name : str
            plural parameter name, e.g. ``lam``
        value : float or iterable of floats
            value(s) to distribute
        validate : boolean, default: True
            whether to validate each term immediately after setting its
            values. Set to False when distributing several plural
            parameters at once (see _set_plurals)
        """
        # get the total number of arguments
        size = np.atleast_1d(flatten(getattr(self, name))).size

        # check shapes
        if isiterable(value):
            value = flatten(value)
            if len(value) != size:
                raise ValueError(
                    f"Expected {name} to have length {size}, but found {name} = {value}"
                )
        else:
            value = [value] * size

        # now set each term's sequence of arguments
        for term in self._get_terms()[::-1]:
            # skip intercept
            if term.isintercept:
                continue

            # how many values does this term get?
            n = np.atleast_1d(getattr(term, name)).size

            # get the next n values and set them on this term
            vals = [value.pop() for _ in range(n)][::-1]
            setattr(term, name, vals[0] if n == 1 else vals)

            if validate:
                term._validate_arguments()

    def _set_plurals(self, plural_kwargs):
        """
        Distribute several plural parameters, then validate each term once.

        Validation happens against the final state of all plural parameters,
        so combinations that are jointly valid but transiently invalid
        (e.g. a small n_splines distributed before a matching low
        spline_order, issue #230) do not raise.
        """
        for name, value in plural_kwargs.items():
            self._distribute_plural(name, value, validate=False)

        for term in self._get_terms():
            if term.isintercept:
                continue
            term._validate_arguments()

    def __getattr__(self, name):
        if self._has_terms() and name in self._super_get("_plural"):
            # collect value from each term
            values = []
            for term in self._get_terms():
                # skip the intercept
                if term.isintercept:
                    continue

                values.append(getattr(term, name, None))
            return values

        return self._super_get(name)


class Intercept(Term):
    """Creates an instance of an Intercept term.

    Attributes
    ----------
    n_coefs : int
        Number of coefficients contributed by the term to the model

    istensor : bool
        whether the term is a tensor product of sub-terms

    isintercept : bool
        whether the term is an intercept

    hasconstraint : bool
        whether the term has any constraints

    info : dict
        contains dict with the sufficient information to duplicate the term
    """

    def __init__(self, verbose=False, lam_bounds=None):
        self._name = "intercept_term"
        self._minimal_name = "intercept"

        super(Intercept, self).__init__(
            feature=None,
            fit_linear=False,
            fit_splines=False,
            lam=None,
            lam_bounds=lam_bounds,
            penalties=None,
            constraints=None,
            verbose=verbose,
        )

        self._exclude += [
            "fit_splines",
            "fit_linear",
            "lam",
            "penalties",
            "constraints",
            "feature",
            "dtype",
        ]
        self._args = []

    def __repr__(self):
        return self._minimal_name

    def _validate_arguments(self):
        """Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        self
            the term, for call chaining
        """
        return self

    @property
    def n_coefs(self):
        """Number of coefficients contributed by the term to the model."""
        return 1

    def compile(self, X, verbose=False):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            Input dataset

        verbose : bool
            whether to show warnings

        Returns
        -------
        self
            the term, for call chaining
        """
        return self

    def build_columns(self, X, verbose=False):
        """Construct the model matrix columns for the term.

        Parameters
        ----------
        X : array-like
            Input dataset with n rows

        verbose : bool
            whether to show warnings

        Returns
        -------
        scipy sparse array with n rows
        """
        return sp.sparse.csc_array(np.ones((X.shape[0], 1)))

    def _runs(self, X):
        n = X.shape[0]
        return [np.zeros(n, dtype=np.int32)], [np.ones((n, 1))]


class LinearTerm(Term):
    """Creates an instance of a LinearTerm.

    Parameters
    ----------
    feature : int
        Index of the feature to use for the feature function.

    lam :  float or iterable of floats
        Strength of smoothing penalty. Must be a positive float.
        Larger values enforce stronger smoothing.

        If single value is passed, it will be repeated for every penalty.

        If iterable is passed, the length of `lam` must be equal to the
        length of `penalties`

    lam_bounds : float or iterable of floats, optional (default: None)
        Minimum smoothing bound, following Wood (2006) pg 177: the
        penalty matrix H = sum(b_i * S_i) is added to the term penalty,
        imposing a floor on the smoothing associated with each penalty.

        If a single value is passed, it will be repeated for every
        penalty. If an iterable is passed, the length of `lam_bounds`
        must be equal to the length of `penalties`.

    penalties : {'auto', 'derivative', 'l2', None} or callable or iterable
        Type of smoothing penalty to apply to the term.

        If an iterable is used, multiple penalties are applied to the term.
        The length of the iterable must match the length of `lam`.

        If 'auto', then 2nd derivative smoothing for 'numerical' dtypes,
        and L2/ridge smoothing for 'categorical' dtypes.

        Custom penalties can be passed as a callable.

    Attributes
    ----------
    n_coefs : int
        Number of coefficients contributed by the term to the model

    istensor : bool
        whether the term is a tensor product of sub-terms

    isintercept : bool
        whether the term is an intercept

    hasconstraint : bool
        whether the term has any constraints

    info : dict
        contains dict with the sufficient information to duplicate the term
    """

    def __init__(
        self, feature, lam=0.6, lam_bounds=None, penalties="auto", verbose=False
    ):
        self._name = "linear_term"
        self._minimal_name = "l"
        super(LinearTerm, self).__init__(
            feature=feature,
            lam=lam,
            lam_bounds=lam_bounds,
            penalties=penalties,
            constraints=None,
            dtype="numerical",
            fit_linear=True,
            fit_splines=False,
            verbose=verbose,
        )
        self._exclude += ["fit_splines", "fit_linear", "dtype", "constraints"]

    @property
    def n_coefs(self):
        """Number of coefficients contributed by the term to the model."""
        return 1

    def compile(self, X, verbose=False):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            Input dataset

        verbose : bool
            whether to show warnings

        Returns
        -------
        None
        """
        if self.feature >= X.shape[1]:
            raise ValueError(
                f"term requires feature {self.feature}, but X has only {X.shape[1]} dimensions"
            )

        self.edge_knots_ = gen_edge_knots(
            dense_col(X[:, self.feature]), self.dtype, verbose=verbose
        )
        return self

    def build_columns(self, X, verbose=False):
        """Construct the model matrix columns for the term.

        Parameters
        ----------
        X : array-like
            Input dataset with n rows

        verbose : bool
            whether to show warnings

        Returns
        -------
        scipy sparse array with n rows
        """
        return sp.sparse.csc_array(dense_col(X[:, self.feature])[:, np.newaxis])

    def _runs(self, X):
        x = dense_col(X[:, self.feature]).astype(float)
        return [np.zeros(len(x), dtype=np.int32)], [x[:, np.newaxis]]


class SplineTerm(Term):
    """Creates an instance of a SplineTerm.

    Parameters
    ----------
    feature : int
        Index of the feature to use for the feature function.

    n_splines : int, default=20
        Number of splines to use for the feature function.

        Must be non-negative.

    spline_order : int, default=3
        Order of spline to use for the feature function.

        Must be non-negative.

    lam :  float or iterable of floats, default=0.6
        Strength of smoothing penalty. Must be a positive float.

        Larger values enforce stronger smoothing.

        If single value is passed, it will be repeated for every penalty.

        If iterable is passed, the length of ``lam`` must be equal to the
        length of ``penalties``

    penalties : {'auto', 'derivative', 'l2', None} or callable or iterable, default='auto'

        Type of smoothing penalty to apply to the term.

        If an iterable is used, multiple penalties are applied to the term.
        The length of the iterable must match the length of ``lam``.

        If ``'auto'``, then 2nd derivative smoothing for ``'numerical'`` dtypes,
        and L2/ridge smoothing for ``'categorical'`` dtypes.

        Custom penalties can be passed as callables.

    constraints : {None, 'convex', 'concave', 'monotonic_inc', 'monotonic_dec'}
        or callable or iterable, defualt=None

        Type of constraint to apply to the term.

        If an iterable is used, multiple penalties are applied to the term.

    dtype : {'numerical', 'categorical'}, default='numerical'
        String describing the data-type of the feature.

    basis : {'ps', 'cp'}, default='ps'
        Type of basis function to use in the term.

        ps :
            p-spline basis
        cp :
            Cyclic p-spline basis, useful for building periodic functions.

            By default, the maximum and minimum of the feature values
            are used to determine the function's period.

            To specify a custom period use argument ``edge_knots``

    edge_knots : optional, array-like of floats of length 2, default=None

        These values specify minimum and maximum domain of the spline function.

        In the case that ``basis="cp"``, ``edge_knots`` determines
        the period of the cyclic function.

        When ``edge_knots=None`` these values are inferred from the data.

    by : int, optional, default=None
        Feature to use as a by-variable in the term.

        For example, if ``feature`` = 2 ``by`` = 0, then the term will produce:

        >>> x0 * f(x2)

    by_dtype : {'numeric', 'factor'}, optional, default='numeric'

        How the by-variable modulates the term. ``'numeric'`` multiplies
        the basis rows by the by-column's values. ``'factor'`` fits one
        smooth per level of the by-column (non-negative integer codes),
        each with its own smoothing parameter and its own sum-to-zero
        constraint over the level's rows (#305, #289, #238).

    Attributes
    ----------
    n_coefs : int
        Number of coefficients contributed by the term to the model

    istensor : bool
        whether the term is a tensor product of sub-terms

    isintercept : bool
        whether the term is an intercept

    hasconstraint : bool
        whether the term has any constraints

    info : dict
        contains dict with the sufficient information to duplicate the term
    """

    _bases = ["ps", "cp"]

    def __init__(
        self,
        feature,
        n_splines=20,
        spline_order=3,
        lam=0.6,
        lam_bounds=None,
        penalties="auto",
        constraints=None,
        dtype="numerical",
        basis="ps",
        by=None,
        by_dtype="numeric",
        by_level=None,
        by_levels=None,
        edge_knots=None,
        verbose=False,
    ):
        self.basis = basis
        self.n_splines = n_splines
        self.spline_order = spline_order
        self.by = by
        self.by_dtype = by_dtype
        self.by_level = by_level
        self.by_levels = by_levels
        self._name = "spline_term"
        self._minimal_name = "s"

        if edge_knots is not None:
            self.edge_knots_ = edge_knots

        super(SplineTerm, self).__init__(
            feature=feature,
            lam=lam,
            lam_bounds=lam_bounds,
            penalties=penalties,
            constraints=constraints,
            fit_linear=False,
            fit_splines=True,
            dtype=dtype,
            verbose=verbose,
        )

        self._exclude += ["fit_linear", "fit_splines"]

    def _validate_arguments(self):
        """Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        super(SplineTerm, self)._validate_arguments()

        if self.basis not in self._bases:
            raise ValueError(
                f"basis must be one of {self._bases}, but found: {self.basis}"
            )

        # n_splines
        self.n_splines = check_param(
            self.n_splines, param_name="n_splines", dtype="int", constraint=">= 0"
        )

        # spline_order
        self.spline_order = check_param(
            self.spline_order, param_name="spline_order", dtype="int", constraint=">= 0"
        )

        # n_splines + spline_order
        if not self.n_splines > self.spline_order:
            raise ValueError(
                "n_splines must be > spline_order. "
                f"found: n_splines = {self.n_splines} and spline_order = {self.spline_order}"
            )

        # by
        if self.by is not None:
            self.by = check_param(
                self.by, param_name="by", dtype="int", constraint=">= 0"
            )
        if self.by_dtype not in ("numeric", "factor"):
            raise ValueError(
                f"by_dtype must be 'numeric' or 'factor', found: {self.by_dtype}"
            )
        if self.by_dtype == "factor" and self.by is None:
            raise ValueError("by_dtype='factor' requires a by variable")
        if self.by_dtype == "numeric" and self.by_level is not None:
            raise ValueError("by_level requires by_dtype='factor'")
        if (self.by_level is None) != (self.by_levels is None):
            raise ValueError(
                "by_level and by_levels must be set together (expanded "
                "factor-by sub-terms carry both)"
            )
        if self.by_level is not None and self.by_level not in self.by_levels:
            raise ValueError(
                f"by_level {self.by_level} is not in by_levels {self.by_levels}"
            )

        return self

    @property
    def n_coefs(self):
        """Number of coefficients contributed by the term to the model.

        Sum-to-zero identifiability (#530, #24): the spline constant
        direction is constrained away, so the term contributes one
        coefficient fewer than basis functions. Numeric-by terms keep
        the full basis: the by-modulated constant direction is a
        genuine function there, not an intercept confound. Factor-by
        sub-terms (one per level, ``by_level`` set) are reduced like
        plain splines: each level's smooth is constrained to sum to
        zero over its own active rows. Terms with inequality
        constraints also keep the full basis: those stay on the legacy
        big-lambda penalty hack, whose violation masks are defined on
        the unreduced coefficients.
        """
        if self._sum_to_zero_eligible():
            return self.n_splines - 1
        return self.n_splines

    def _sum_to_zero_eligible(self):
        """Whether the term's basis gets the sum-to-zero transform
        (#530, #24): no by variable (factor-by sub-terms - ``by_level``
        set - excepted: their constraint is the level's own rows), no
        effective (non-'none') constraint, and no tensor-level
        suppression - every tensor
        keeps ALL its marginals raw and carries ONE tensor-level
        constraint itself (per-marginal constraints would remove the
        main effects from the tensor span; sign-sensitive per-fiber
        violation masks break under the sign-mixed reduced
        coefficients).
        """
        return (
            (self.by is None or self.by_level is not None)
            and not self._has_effective_constraint()
            and not getattr(self, "_suppress_sum_to_zero", False)
        )

    def _raw_coef_size(self):
        """Coefficient count before the sum-to-zero reduction."""
        return self.n_splines

    def _expand_factor_by(self, X):
        """Expand a factor-by term into one sub-term per level (#305,
        #289, #238). Each sub-term multiplies its basis by the level
        indicator, so the existing sum-to-zero builder derives the
        per-level constraint from the level's own rows; each shares the
        fitted level list. Levels are the sorted unique contiguous
        non-negative integer codes of the by-column, capped at
        MAX_FACTOR_BY_LEVELS (an ID-scale column would expand into
        unbounded coefficients and dense statistics).
        """
        if self.by >= X.shape[1]:
            raise ValueError(
                f"by variable requires feature {self.by}, but X has only "
                f"{X.shape[1]} dimensions"
            )
        codes = np.asarray(X[:, self.by], dtype=float)
        if (
            not np.all(np.isfinite(codes))
            or not np.all(codes == np.round(codes))
            or np.any(codes < 0)
        ):
            raise ValueError(
                "by_dtype='factor' requires non-negative integer level codes"
            )
        levels = [int(v) for v in np.unique(codes)]
        if len(levels) < 2:
            raise ValueError(
                "factor by-variable requires at least 2 levels in the training data"
            )
        if levels != list(range(levels[0], levels[-1] + 1)):
            raise ValueError(
                "factor by-variable level codes must be contiguous integers; "
                f"found: {levels}"
            )
        if len(levels) > MAX_FACTOR_BY_LEVELS:
            raise ValueError(
                f"factor by-variable has {len(levels)} levels; the maximum "
                f"supported is {MAX_FACTOR_BY_LEVELS} (each level adds "
                f"{self.n_splines} coefficients and dense statistics scale "
                "with the square)"
            )
        subterms = []
        for level in levels:
            sub = deepcopy(self)
            sub.by_level = level
            sub.by_levels = levels
            subterms.append(sub)
        return subterms

    def compile(self, X, verbose=False):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            Input dataset

        verbose : bool
            whether to show warnings

        Returns
        -------
        None
        """
        if self.feature >= X.shape[1]:
            raise ValueError(
                f"term requires feature {self.feature}, but X has only {X.shape[1]} dimensions"
            )

        if self.by is not None and self.by >= X.shape[1]:
            raise ValueError(
                f"by variable requires feature {self.by}, but X has only {X.shape[1]} dimensions"
            )

        if not hasattr(self, "edge_knots_"):
            self.edge_knots_ = gen_edge_knots(
                dense_col(X[:, self.feature]), self.dtype, verbose=verbose
            )

        # a stale tensor-level suppression flag must not survive a
        # standalone re-compile (a marginal extracted from a suppressed
        # tensor is eligible again on its own)
        self._suppress_sum_to_zero = False
        # sum-to-zero identifiability (#530, #24): the constraint
        # direction is the constant function's representation in the
        # RAW basis (Wood 2006 pg 164/A.5) - NOT the plain coefficient
        # mean, which edge effects make inexact. The transform is
        # computed once at fit time and reused at predict. Terms with
        # inequality constraints are excluded: their violation-mask
        # penalties are per-fiber sign-sensitive and break under the
        # sign-mixed reduced coefficients (measured R2 collapse on the
        # hepatitis tensor fixture); they keep the legacy raw basis.
        if self._sum_to_zero_eligible():
            self._sum_to_zero_Z_ = self._build_sum_to_zero_Z(X, verbose)
        return self

    def _build_sum_to_zero_Z(self, X, verbose=False):
        """The sum-to-zero transform for the training data: the null
        basis of the constraint row c = B' 1 (#530, #24, Wood 2006 pg
        164/A.5) - the sample mean of the fitted function. The
        constraint must live in the function space: a coefficient-sum
        constraint (c = 1_m) is nearly parallel to the constant in the
        ill-conditioned function metric and leaves the intercept ~99%
        unidentifiable on the sample (measured residual information
        0.0088 on the X2 fixture).

        The basis is the sparse pivot-absorption form: with p the
        pivot (largest |c|), column j maps coefficient j to
        beta_j - (c_j / c_p) beta_p - two nonzeros per column, so the
        transformed model matrix stays sparse (an OOM regression guard:
        a dense Householder basis materializes O(m^2) memory). The
        constraint direction is computed from the sparse column sums
        (O(nnz), never densifying the raw basis).
        """
        return _design.sum_to_zero(self._column_sums(X))

    def _column_sums(self, X):
        """Column sums of the plain basis over the term's own rows."""
        x = dense_col(X[:, self.feature])
        if self.by_level is not None:  # factor level: its rows only
            x = x[dense_col(X[:, self.by]) == self.by_level]
        return _design.column_sums(
            x, self.edge_knots_, self.n_splines, self.spline_order, self.basis == "cp"
        )

    def _raw_width(self):
        return _design.raw_columns(
            self.n_splines, self.spline_order, self.basis == "cp"
        )

    def _run_lengths(self):
        return [self.spline_order + 1]

    def _fold(self):
        """Raw columns -> basis functions (periodic bases are stored unwrapped)."""
        return _design.fold(self.n_splines, self.spline_order, self.basis == "cp")

    def _run_transform(self):
        Z = getattr(self, "_sum_to_zero_Z_", None)
        if Z is None or getattr(self, "_suppress_sum_to_zero", False):
            return self._fold()
        return self._fold() @ Z

    def _basis_runs(self, X):
        """(start, val) of the plain basis: no by-variable, no transform."""
        return _design.spline_runs(
            dense_col(X[:, self.feature]),
            self.edge_knots_,
            self.n_splines,
            self.spline_order,
            self.basis == "cp",
        )

    def _runs(self, X):
        if self.by_level is not None:
            # a factor level needs the level indicator, not the raw codes:
            # factor-by terms are evaluated via _design._group_runs
            raise NotImplementedError("factor-by terms are evaluated via _group_runs")
        start, val = self._basis_runs(X)
        if self.by is not None:  # numeric by; factor levels: _design._group_runs
            val = val * dense_col(X[:, self.by])[:, np.newaxis]
        return [start], [val]

    def _raw_columns(self, X, verbose=False):
        """The term's basis before the sum-to-zero transform."""
        x = dense_col(X[:, self.feature])

        splines = b_spline_basis(
            x,
            edge_knots=self.edge_knots_,
            spline_order=self.spline_order,
            n_splines=self.n_splines,
            sparse=True,
            periodic=self.basis in ["cp"],
            verbose=verbose,
        )

        if self.by is not None:
            bycol = X[:, self.by]
            if self.by_level is not None:
                if not np.all(np.isin(bycol, self.by_levels)):
                    unknown = np.setdiff1d(np.unique(bycol), self.by_levels)
                    raise ValueError(
                        "factor by-variable contains level codes unseen at "
                        f"fit time: {unknown.tolist()}"
                    )
                bycol = (bycol == self.by_level).astype(float)
            splines = splines.multiply(dense_col(bycol)[:, np.newaxis])

        return splines

    def build_columns(self, X, verbose=False):
        """Construct the model matrix columns for the term.

        Parameters
        ----------
        X : array-like
            Input dataset with n rows

        verbose : bool
            whether to show warnings

        Returns
        -------
        scipy sparse array with n rows
        """
        splines = self._raw_columns(X, verbose=verbose)

        Z = getattr(self, "_sum_to_zero_Z_", None)
        if Z is not None and not getattr(self, "_suppress_sum_to_zero", False):
            # splines is sparse here by construction (b_spline_basis)
            splines = splines.dot(Z)

        return splines


class FactorTerm(SplineTerm):
    """Creates an instance of a FactorTerm.

    Parameters
    ----------
    feature : int
        Index of the feature to use for the feature function.

    lam :  float or iterable of floats
        Strength of smoothing penalty. Must be a positive float.
        Larger values enforce stronger smoothing.

        If single value is passed, it will be repeated for every penalty.

        If iterable is passed, the length of `lam` must be equal to the
        length of `penalties`

    lam_bounds : float or iterable of floats, optional (default: None)
        Minimum smoothing bound, following Wood (2006) pg 177: the
        penalty matrix H = sum(b_i * S_i) is added to the term penalty,
        imposing a floor on the smoothing associated with each penalty.

        If a single value is passed, it will be repeated for every
        penalty. If an iterable is passed, the length of `lam_bounds`
        must be equal to the length of `penalties`.

    penalties : {'auto', 'derivative', 'l2', None} or callable or iterable
        Type of smoothing penalty to apply to the term.

        If an iterable is used, multiple penalties are applied to the term.
        The length of the iterable must match the length of `lam`.

        If 'auto', then 2nd derivative smoothing for 'numerical' dtypes,
        and L2/ridge smoothing for 'categorical' dtypes.

        Custom penalties can be passed as a callable.

    coding : {'one-hot', 'dummy'} type of contrast encoding to use.
        'one-hot' keeps all columns while 'dummy' drops the first column.

        .. note:: Superseded by the sum-to-zero identifiability
           constraints (#530): both codings now produce the identical
           deviation-coded basis with ``n_levels - 1`` coefficients;
           the kwarg is accepted for API compatibility only.

    Attributes
    ----------
    n_coefs : int
        Number of coefficients contributed by the term to the model

    istensor : bool
        whether the term is a tensor product of sub-terms

    isintercept : bool
        whether the term is an intercept

    hasconstraint : bool
        whether the term has any constraints

    info : dict
        contains dict with the sufficient information to duplicate the term
    """

    _encodings = ["one-hot", "dummy"]

    def __init__(
        self,
        feature,
        lam=0.6,
        lam_bounds=None,
        penalties="auto",
        coding="one-hot",
        verbose=False,
    ):
        self.coding = coding
        super(FactorTerm, self).__init__(
            feature=feature,
            lam=lam,
            lam_bounds=lam_bounds,
            dtype="categorical",
            spline_order=0,
            penalties=penalties,
            by=None,
            constraints=None,
            verbose=verbose,
        )
        self._name = "factor_term"
        self._minimal_name = "f"
        self._exclude += [
            "dtype",
            "spline_order",
            "by",
            "by_dtype",
            "by_level",
            "by_levels",
            "n_splines",
            "basis",
            "constraints",
        ]

    def _validate_arguments(self):
        """Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        super(FactorTerm, self)._validate_arguments()
        if self.coding not in self._encodings:
            raise ValueError(
                f"coding must be one of {self._encodings}, but found: {self.coding}"
            )

        return self

    def compile(self, X, verbose=False):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            Input dataset

        verbose : bool
            whether to show warnings

        Returns
        -------
        None
        """
        # n_splines (the level count) must be set before super().compile:
        # the sum-to-zero transform is sized by it
        self.n_splines = len(np.unique(dense_col(X[:, self.feature])))
        self.edge_knots_ = gen_edge_knots(
            dense_col(X[:, self.feature]), self.dtype, verbose=verbose
        )
        super(FactorTerm, self).compile(X, verbose=verbose)
        return self

    def build_columns(self, X, verbose=False):
        """Construct the model matrix columns for the term.

        Parameters
        ----------
        X : array-like
            Input dataset with n rows

        verbose : bool
            whether to show warnings

        Returns
        -------
        scipy sparse array with n rows
        """
        # the sum-to-zero transform (#530) supersedes the coding choice:
        # `coding` is still accepted for backwards compatibility but no
        # longer changes the basis
        return super(FactorTerm, self).build_columns(X, verbose=verbose)


def _kron_all(matrices):
    out = matrices[0]
    for M in matrices[1:]:
        out = sp.sparse.kron(out, M, format="csc")
    return sp.sparse.csc_array(out)


def _marginal_fold(term):
    """Fold of a marginal: marginals never carry their own transform."""
    return term._fold() if isinstance(term, SplineTerm) else term._run_transform()


class TensorTerm(SplineTerm, MetaTermMixin):
    """Creates an instance of a Tensor Term.

    This is useful for creating interactions between features or other terms.

    .. note::
       ``te(...)`` is preferred over ``TensorTerm(...)``

       although they are equivalent.


    The marginals combine into the tensor-product basis; each accepts the
    per-term options listed below.

    *args : Terms or Indices of features to combine into a tensorm product.

        For example, we can create a tensor term from marginal spline terms on features 0 and 1:

        >>> te(0, 1)

        Or we can do it more explicitly by first instantiating the splines on each feature:

        >>> te(s(0), s(1))

        This representation is useful in order to control specific arguments individual marginal terms:

        >>> te(s(0), s(1, n_splines=20))

        .. note::
           This is the preferred way to specify marginal terms.

           Marginal terms can alternatively be specified via the kwarg ``feature=...``
           but not both.

    feature : list of Terms or list of integers to use for marginal terms, default=None

        If None, then must be specified via ``*args``

        .. note::
           This is *not* the preferred way to specify marginal terms.

           The preferred way is via ``*args``

           This format exists mostly for symmetry, since it can be easier to align arguments of terms

        For example we can build as follows:

        >>> te(feature=(0, 1), n_splines=(10,20))

        which is equivalent to

        >>> te(s(0, n_splines=10), s(1, n_splines=20))

    n_splines : int or list of integers, one per maginal term, default=10

        Number of splines to use for each marginal term.

        If single value is passed, it will be repeated for every marginal term.

        If iterable is passed, it must be of same length as ``feature``.

    spline_order : int or list of integers, one per marginal term, default=3

        Order of spline to use for the feature function.

        If iterable is passed, it must be of same length as ``feature``.

    lam :  float or iterable of floats, default=0.6

        Strength of smoothing penalty. Must be a positive float.

        Larger values enforce stronger smoothing.

        If a single value is passed, it will be repeated for every penalty.

        If an iterable is passed, the length of ``lam`` must equal the
        length of ``feature``

        Multiple smoothing penalties are allowed per merginal term.

        In this case, lam should be an iterable of iterables of floats, where the
        outer length matches the length of ``feature`` and the
        length of each inner iterable matches the number of penalties per term.

    penalties : {'auto', 'derivative', 'l2', 'periodic', None} or callable, or iterable of these, default='auto'

        Type of smoothing penalty to apply to the term.

        If 'auto', then 2nd derivative smoothing for 'numerical' dtypes,
        and L2/ridge smoothing for 'categorical' dtypes.

        If an iterable is passed, the length of ``penalties`` must match the
        length of ``feature``.

        Multiple smoothing penalties can be applied to each marginal term.

        In this case, ``penalties`` should be an iterable of iterables of penalties.
        The outer length must match the length of ``feature`` and
        the length of each inner iterable should match the number of penalties per term.

        Custom penalties can be passed as callables.

    constraints : {None, 'convex', 'concave', 'monotonic_inc', 'monotonic_dec'} or callable, or iterable of these, default=None

        Type of constraint to apply to the term.

        If an iterable is passed, the length of ``constraints`` must match
        the length of ``feature``.

        Multiple constraints can be applied to each term.

        In this case, `constraints` should be an iterable of iterables of constraints.
        The outer length must match the length of ``feature`` and
        the length of each inner iterable should match the number of constraints per term.

        Custom constraints can be passed as callables.

    dtype : list of {'numerical', 'categorical'}
        String describing the data-type of the feature.

        Must be of same length as ``feature``.

    basis : list of {'ps', 'cp'}
        Type of basis function to use in the term.

        ps :
            p-spline basis
        cp :
            cyclic p-spline basis, useful for building periodic functions.
            by default, the maximum and minimum of the feature values
            are used to determine the function's period.
            To specify a custom period use argument ``edge_knots``

        Must be of same length as ``feature``.

    edge_knots : optional, array-like of floats of length 2, iterable of array-like, default=None

        These values specify minimum and maximum domain of the marginal term spline functions.

        In the case that ``basis="cp"``, ``edge_knots`` determines
        the period of the cyclic function.

        When ``edge_knots=None`` these values are inferred from the data.

    by : int, optional
        Feature to use as an overall by-variable in the complete Tensor Term.

        For example, with ``feature`` set to [1, 2] and ``by`` set to 0,
        the term will produce:

        >>> x0 * te(x1, x2)

        In order to apply a by-variable to a marginal term, then it must be added
        explicitly to the marginal term before building the Tensor Term.

    Examples
    --------
    We can build a tensor term where each marginal term has a by-variable

    >>> te(s(0, by=2), s(1, by=3))


    Attributes
    ----------
    n_coefs : int
        Number of coefficients contributed by the term to the model

    istensor : bool
        whether the term is a tensor product of sub-terms

    isintercept : bool
        whether the term is an intercept

    hasconstraint : bool
        whether the term has any constraints

    info : dict
        contains dict with the sufficient information to duplicate the term
    """

    _N_SPLINES = 10  # default num splines

    def __init__(self, *args, **kwargs):
        self.verbose = kwargs.pop("verbose", False)
        by = kwargs.pop("by", None)

        # take feature indices from keyword, then from args, but not both
        if "feature" in kwargs and args is not tuple():
            raise ValueError(
                "Marginal features in a TensorTerm must be specified either as `args` "
                "or via keyword as `feature=...` but not both."
            )

        args = kwargs.pop("feature", args)
        terms = self._parse_terms(args, **kwargs)

        feature = [term.feature for term in terms]
        super(TensorTerm, self).__init__(feature, by=by, verbose=self.verbose)

        self._name = "tensor_term"
        self._minimal_name = "te"

        self._exclude = [
            "feature",
            "dtype",
            "fit_linear",
            "fit_splines",
            "lam",
            "n_splines",
            "spline_order",
            "constraints",
            "penalties",
            "basis",
        ]
        for param in self._exclude:
            delattr(self, param)

        self._terms = terms

    def _parse_terms(self, args, **kwargs):
        m = len(args)
        if m < 2:
            raise ValueError("TensorTerm requires at least 2 marginal terms")

        for k, v in kwargs.items():
            if isiterable(v):
                if len(v) != m:
                    raise ValueError(
                        f"Expected {k} to have length {m}, but found {k} = {v}"
                    )
            else:
                kwargs[k] = [v] * m

        terms = []
        for i, arg in enumerate(np.atleast_1d(args)):
            if isinstance(arg, TensorTerm):
                raise ValueError(
                    "TensorTerm does not accept other TensorTerms. "
                    "Please build a flat TensorTerm instead of a nested one."
                )

            if isinstance(arg, Term):
                if self.verbose and kwargs:
                    warnings.warn(
                        "kwargs are skipped when Term instances are passed to TensorTerm constructor"  # noqa: E501
                    )
                terms.append(arg)
                continue

            kwargs_ = {"n_splines": self._N_SPLINES}
            kwargs_.update({k: v[i] for k, v in kwargs.items()})

            terms.append(SplineTerm(arg, **kwargs_))

        return terms

    def __len__(self):
        return len(self._terms)

    def __getitem__(self, i):
        return self._terms[i]

    def _validate_arguments(self):
        """Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if self._has_terms():
            [term._validate_arguments() for term in self._terms]
        else:
            super(TensorTerm, self)._validate_arguments()

        return self

    @property
    def info(self):
        """Get information about this term.

        Returns
        -------
        dict
            the information to duplicate this term
        """
        info = super(TensorTerm, self).info
        info.update({"terms": [term.info for term in self._terms]})
        return info

    @classmethod
    def build_from_info(cls, info):
        """Build a TensorTerm instance from a dict.

        Parameters
        ----------
        cls : class

        info : dict
            contains all information needed to build the term

        Return
        ------
        TensorTerm instance
        """
        terms = []
        for term_info in info["terms"]:
            terms.append(SplineTerm.build_from_info(term_info))
        return cls(*terms)

    @property
    def hasconstraint(self):
        """bool, whether the term has any constraints."""
        constrained = False
        for term in self._terms:
            constrained = constrained or term.hasconstraint
        return constrained

    @property
    def n_coefs(self):
        """Number of coefficients contributed by the term to the model.

        With the tensor-level sum-to-zero constraint (#530) one
        coefficient fewer than the raw kron product.
        """
        if getattr(self, "_sum_to_zero_Z_", None) is not None:
            return int(np.prod([t._raw_coef_size() for t in self._terms])) - 1
        return int(np.prod([term.n_coefs for term in self._terms]))

    def compile(self, X, verbose=False):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            Input dataset

        verbose : bool
            whether to show warnings

        Returns
        -------
        None
        """
        # by-variable marginals inside a tensor are out of scope (X4b):
        # a factor-by marginal's per-level row-masked constraints do not
        # compose with the tensor-level single constraint, and a
        # numeric-by marginal has no constant direction for it - raise
        # instead of a murky fit
        for t in self._terms:
            if getattr(t, "by", None) is not None:
                raise NotImplementedError(
                    "by= variables inside tensor terms are not supported; "
                    "fit the by-term outside the tensor (see #305, #289)"
                )
        for term in self._terms:
            term.compile(X, verbose=False)

        # tensor-level sum-to-zero (#530, #24): ONE constraint - the
        # tensor's own constant direction (the kron of the marginal
        # constant representations). Per-marginal constraints would
        # remove the main effects (1 (x) v requires beta_1 = 0 under
        # them - the te() span must retain additive structure, Wood
        # 2017 te() semantics), so ALL marginals stay raw and the
        # tensor conjugates its own penalty/constraints.
        for t in self._terms:
            t._suppress_sum_to_zero = True
            if getattr(t, "_sum_to_zero_Z_", None) is not None:
                del t._sum_to_zero_Z_

        if self.by is None and all(isinstance(t, SplineTerm) for t in self._terms):
            # every marginal is a partition-of-unity spline family: the
            # tensor has a constant direction to constrain. A linear
            # marginal has none (its column is not constant anywhere),
            # so the tensor is already identified and stays raw.
            self._sum_to_zero_Z_ = self._build_tensor_sum_to_zero_Z(X)

        if self.by is not None and self.by >= X.shape[1]:
            raise ValueError(
                f"by variable requires feature {self.by}, but X has only {X.shape[1]} dimensions"
            )
        return self

    def _build_tensor_sum_to_zero_Z(self, X):
        """The tensor-level sum-to-zero transform: the sparse
        pivot-absorption null basis of the tensor's constant direction
        - the kron of the marginal constant representations (each
        marginal's column-sum direction). O(prod(m_i)) memory via the
        2-nonzero-per-column form.
        """
        c = np.ones(1)
        for term in self._terms:
            c_i = term._column_sums(X)
            c = np.kron(c, c_i / np.linalg.norm(c_i))
        return _design.sum_to_zero(c)

    def build_columns(self, X, verbose=False):
        """Construct the model matrix columns for the term.

        Parameters
        ----------
        X : array-like
            Input dataset with n rows

        verbose : bool
            whether to show warnings

        Returns
        -------
        scipy sparse array with n rows
        """
        splines = self._terms[0].build_columns(X, verbose=verbose)
        for term in self._terms[1:]:
            marginal_splines = term.build_columns(X, verbose=verbose)
            splines = tensor_product(splines, marginal_splines)

        if self.by is not None:
            splines *= dense_col(X[:, self.by])[:, np.newaxis]

        Z = getattr(self, "_sum_to_zero_Z_", None)
        if Z is not None and not getattr(self, "_suppress_sum_to_zero", False):
            if sp.sparse.issparse(splines):
                splines = splines.dot(Z)
            else:
                # tensor_product densifies the kron of its marginals;
                # convert back to sparse before conjugating - the
                # kron-of-raw-marginals is sparse-representable, and
                # ndarray.dot(sparse) dispatches to a legacy np.matrix
                splines = sp.sparse.csc_array(splines).dot(Z)

        return sp.sparse.csc_array(splines)

    def _raw_width(self):
        return int(np.prod([t._raw_width() for t in self._terms]))

    def _run_lengths(self):
        lengths = [t._run_lengths()[0] for t in self._terms]
        return [lengths[-1]] * int(np.prod(lengths[:-1]))

    def _run_transform(self):
        F = _kron_all([_marginal_fold(t) for t in self._terms])
        Z = getattr(self, "_sum_to_zero_Z_", None)
        if Z is None or getattr(self, "_suppress_sum_to_zero", False):
            return F
        return F @ Z

    def _runs(self, X):
        """Row-wise Kronecker product, kept as runs of the last marginal."""
        (start,), (val,) = self._terms[0]._runs(X)
        starts = [start + np.int32(i) for i in range(val.shape[1])]
        vals = [val[:, i : i + 1] for i in range(val.shape[1])]
        for k, term in enumerate(self._terms[1:], start=1):
            last = k == len(self._terms) - 1
            (start,), (val,) = term._runs(X)
            width = np.int32(term._raw_width())
            # every non-last marginal contributes single columns, the last one runs
            pieces = (
                [(start, val)]
                if last
                else [
                    (start + np.int32(j), val[:, j : j + 1])
                    for j in range(val.shape[1])
                ]
            )
            starts, vals = (
                [s0 * width + s1 for s0 in starts for s1, _ in pieces],
                [v0 * v1 for v0 in vals for _, v1 in pieces],
            )
        if self.by is not None:
            by = dense_col(X[:, self.by])[:, np.newaxis]
            vals = [v * by for v in vals]
        return starts, vals

    def _raw_coef_size(self):
        """The raw kron coefficient count (before the tensor's own
        sum-to-zero reduction).
        """
        return int(np.prod([t._raw_coef_size() for t in self._terms]))

    def build_penalties(self):
        """
        Builds the GAM block-diagonal penalty matrix in quadratic form
        out of penalty matrices specified for each feature.

        each feature penalty matrix is multiplied by a lambda for that feature.

        so for m features:
        P = block_diag[lam0 * P0, lam1 * P1, lam2 * P2, ... , lamm * Pm]

        Returns
        -------
        P : sparse CSC array containing the model penalties in quadratic form
        """
        raw = int(np.prod([t._raw_coef_size() for t in self._terms]))
        P = sp.sparse.coo_array((raw, raw))
        for i in range(len(self._terms)):
            P += self._build_marginal_penalties(i)

        P = sp.sparse.csc_array(P)
        Z = getattr(self, "_sum_to_zero_Z_", None)
        if Z is not None:
            # the tensor-level sum-to-zero constraint (#530): the raw
            # kron penalty conjugated into the reduced space
            P = Z.T.dot(P).dot(Z)
        return P

    def _build_marginal_penalties(self, i):
        for j, term in enumerate(self._terms):
            # make appropriate marginal penalty
            if j == i:
                P = term.build_penalties()
            else:
                P = sp.sparse.eye(term._raw_coef_size())

            # compose with other dimensions
            if j == 0:
                P_total = P
            else:
                P_total = sp.sparse.kron(P_total, P)

        return P_total

    def build_constraints(self, coef, constraint_lam, constraint_l2):
        """
        Builds the GAM block-diagonal constraint matrix in quadratic form
        out of constraint matrices specified for each feature.

        Parameters
        ----------
        coef : array-like
            the coefficients of the term

        constraint_lam : float
            the penalty to impose on the constraint (typically a very
            large number)

        constraint_l2 : float
            the loading to improve the numerical conditioning of the
            constraint matrix (typically a very small number)

        Returns
        -------
        C : sparse CSC matrix containing the model constraints in quadratic form
        """
        Z = getattr(self, "_sum_to_zero_Z_", None)
        if Z is not None and not getattr(self, "_suppress_sum_to_zero", False):
            # the violation masks act on the raw kron coefficients
            # beta = Z alpha
            coef = Z.dot(np.asarray(coef).ravel())
        else:
            Z = None
        raw = int(np.prod([t._raw_coef_size() for t in self._terms]))
        C = sp.sparse.csc_array((raw, raw))
        for i in range(len(self._terms)):
            C += self._build_marginal_constraints(
                i, coef, constraint_lam, constraint_l2
            )
        if Z is not None:
            C = Z.T.dot(C).dot(Z)
        return C.tocsc()

    def _build_marginal_constraints(self, i, coef, constraint_lam, constraint_l2):
        """Builds a constraint matrix for a marginal term in the tensor term.

        takes a tensor's coef vector, and slices it into pieces corresponding
        to term i, then builds a constraint matrix for each piece of the coef vector,
        and assembles them into a composite constraint matrix

        Parameters
        ----------
        i : int,
            index of the marginal term for which to build a constraint matrix

        coefs : array-like containing the coefficients of the tensor term

        constraint_lam : float,
            penalty to impose on the constraint.

            typically this is a very large number.

        constraint_l2 : float,
            loading to improve the numerical conditioning of the constraint
            matrix.

            typically this is a very small number.

        Returns
        -------
        C : sparse CSC matrix containing the model constraints in quadratic form
        """
        data = []
        rows = []
        cols = []
        for slice_ in self._iterate_marginal_coef_slices(i):
            # get the slice of the RAW coefficient vector (the violation
            # masks are defined on the raw kron coefficients)
            coef_slice = coef[slice_]

            # build the constraint matrix for current slice
            slice_C = self._terms[i].build_constraints(
                coef_slice, constraint_lam, constraint_l2
            )

            # crucial to collect data in correct order
            slice_C.sort_indices()
            data.append(slice_C.data)

            # now map back to overall tensor coef indices
            ii, jj = slice_C.nonzero()
            rows.append(slice_[ii])
            cols.append(slice_[jj])

        # build in (v,(i,j)) format
        composite_C = sp.sparse.coo_array(
            (
                np.hstack(data),  # data, ie v
                (np.hstack(rows), np.hstack(cols)),
            ),  # entries, ie i,j
            shape=(len(coef), len(coef)),
        )
        return composite_C.tocsc()

    def _iterate_marginal_coef_slices(self, i):
        """Iterator of indices into tensor's coef vector for marginal term i's coefs.

        takes a tensor_term and returns an iterator of indices
        that chop up the tensor's coef vector into slices belonging to term i

        Parameters
        ----------
        i : int,
            index of marginal term

        Yields
        ------
        np.ndarray of ints
        """
        dims = [term_.n_coefs for term_ in self]

        # make all linear indices
        idxs = np.arange(np.prod(dims))

        # reshape indices to a Nd matrix
        idxs = idxs.reshape(dims)

        # reshape to a 2d matrix, where we can loop over rows
        idxs = np.moveaxis(idxs, i, 0).reshape(
            idxs.shape[i], int(idxs.size / idxs.shape[i])
        )

        # loop over rows
        for slice_ in idxs.T:
            yield slice_


class TermList(Core, MetaTermMixin):
    """Creates an instance of a TermList.

    If duplicate terms are supplied, only the first instance will be kept.

    The inputs accepted by ``TermList`` (``verbose`` arrives via
    ``**kwargs``):

    *terms : list
        the terms to include in the term list; if duplicates are
        supplied, only the first instance will be kept

    verbose : bool
        whether to show warnings

    Attributes
    ----------
    n_coefs : int
        Total number of coefficients in the model

    hasconstraint : bool
        whether the model has any constraints

    info : dict
        contains dict with the sufficient information to duplicate the term list
    """

    _terms = []

    def __init__(self, *terms, **kwargs):
        super(TermList, self).__init__()
        self.verbose = kwargs.pop("verbose", False)

        if bool(kwargs):
            raise ValueError(f"Unexpected keyword argument {kwargs.keys()}")

        def deduplicate(term, term_list, uniques_dict):
            """Adds a term to the term_list only if it is new.

            Parameters
            ----------
            term : Term
                new term in consideration

            term_list : list
                contains all unique terms

            uniques_dict : defaultdict
                keys are term info,
                values are bool: True if the term has been seen already

            Returns
            -------
            term_list : list
                contains `term` if it was unique
            """
            key = str(sorted(term.info.items()))
            if not uniques_dict[key]:
                uniques_dict[key] = True
                term_list.append(term)
            else:
                if self.verbose:
                    warnings.warn(f"skipping duplicate term: {repr(term)}")
            return term_list

        # process terms
        uniques = defaultdict(bool)
        term_list = []
        for term in terms:
            if isinstance(term, Term):
                term_list = deduplicate(term, term_list, uniques)
            elif isinstance(term, TermList):
                for term_ in term._terms:
                    term_list = deduplicate(term_, term_list, uniques)
            else:
                raise ValueError(
                    "terms must be instances of Term or TermList, "
                    f"but found term: {term}"
                )

        self._terms = self._terms + term_list
        self._exclude = [
            "feature",
            "dtype",
            "fit_linear",
            "fit_splines",
            "lam",
            "n_splines",
            "spline_order",
            "constraints",
            "penalties",
            "basis",
        ]
        self.verbose = any([term.verbose for term in self._terms]) or self.verbose

    def __sklearn_clone__(self):
        """
        Deepcopy this TermList under sklearn's clone protocol (#478, #340).

        sklearn's clone() treats any object exposing get_params as an
        estimator and would rebuild the TermList empty from get_params();
        this protocol hands clone() a faithful copy instead.
        """
        return deepcopy(self)

    def __eq__(self, other):
        if isinstance(other, TermList):
            return self.info == other.info
        return False

    def __repr__(self):
        return " + ".join(repr(term) for term in self)

    def __len__(self):
        return len(self._terms)

    def __getitem__(self, i):
        return self._terms[i]

    def __radd__(self, other):
        return TermList(other, self)

    def __add__(self, other):
        return TermList(self, other)

    def __mul__(self, other):
        raise NotImplementedError()

    def _validate_arguments(self):
        """Method to sanitize model parameters.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if self._has_terms():
            [term._validate_arguments() for term in self._terms]
        return self

    @property
    def info(self):
        """Get information about the terms in the term list.

        Returns
        -------
        dict
            the information to duplicate the term list
        """
        info = {"term_type": "term_list", "verbose": self.verbose}
        info.update({"terms": [term.info for term in self._terms]})
        return info

    @classmethod
    def build_from_info(cls, info):
        """Build a TermList instance from a dict.

        Parameters
        ----------
        cls : class

        info : dict
            contains all information needed to build the term

        Return
        ------
        TermList instance
        """
        info = deepcopy(info)
        terms = []
        for term_info in info["terms"]:
            terms.append(Term.build_from_info(term_info))
        return cls(*terms)

    def compile(self, X, verbose=False):
        """Method to validate and prepare data-dependent parameters.

        Parameters
        ----------
        X : array-like
            Input dataset

        verbose : bool
            whether to show warnings

        Returns
        -------
        None
        """
        # factor-by expansion (#305, #289, #238): one sub-term per
        # level, before any per-term compile; sub-terms carry by_level
        # so re-compiles never re-expand
        expanded = []
        for term in self._terms:
            if (
                getattr(term, "by_dtype", None) == "factor"
                and term.by is not None
                and term.by_level is None
            ):
                expanded.extend(term._expand_factor_by(X))
            else:
                expanded.append(term)
        self._terms = expanded

        for term in self._terms:
            term.compile(X, verbose=verbose)

        # now remove duplicate intercepts
        n_intercepts = 0
        for term in self._terms:
            if term.isintercept:
                n_intercepts += 1
        return self

    def pop(self, i=None):
        """Remove the ith term from the term list.

        Parameters
        ----------
        i : int, optional
            term to remove from term list

            by default the last term is popped.

        Returns
        -------
        term : Term
        """
        if i is None:
            i = len(self) - 1

        if i >= len(self._terms) or i < 0:
            raise ValueError(
                f"requested pop {i}th term, but found only {len(self._terms)} terms"
            )

        term = self._terms[i]
        self._terms = self._terms[:i] + self._terms[i + 1 :]
        return term

    @property
    def hasconstraint(self):
        """bool, whether the term has any constraints."""
        constrained = False
        for term in self._terms:
            constrained = constrained or term.hasconstraint
        return constrained

    @property
    def n_coefs(self):
        """Total number of coefficients contributed by the terms in the model."""
        return sum([term.n_coefs for term in self._terms])

    def get_coef_indices(self, i=-1):
        """Get the indices for the coefficients of a term in the term list.

        Parameters
        ----------
        i : int
            by default `int=-1`, meaning that coefficient indices are returned
            for all terms in the term list

        Returns
        -------
        list of integers
        """
        if i == -1:
            return list(range(self.n_coefs))

        if i >= len(self._terms):
            raise ValueError(
                f"requested {i}th term, but found only {len(self._terms)} terms"
            )

        start = 0
        for term in self._terms[:i]:
            start += term.n_coefs
        stop = start + self._terms[i].n_coefs
        return list(range(start, stop))

    def build_columns(self, X, term=-1, verbose=False):
        """Construct the model matrix columns for the term.

        Parameters
        ----------
        X : array-like
            Input dataset with n rows

        verbose : bool
            whether to show warnings

        Returns
        -------
        scipy sparse array with n rows
        """
        if term == -1:
            term = range(len(self._terms))
        term = list(np.atleast_1d(term))

        columns = []
        for term_id in term:
            columns.append(self._terms[term_id].build_columns(X, verbose=verbose))
        return sp.sparse.hstack(columns, format="csc")

    def build_penalties(self):
        """
        Builds the GAM block-diagonal penalty matrix in quadratic form
        out of penalty matrices specified for each feature.

        each feature penalty matrix is multiplied by a lambda for that feature.

        so for m features:
        P = block_diag[lam0 * P0, lam1 * P1, lam2 * P2, ... , lamm * Pm]

        Returns
        -------
        P : sparse CSC array containing the model penalties in quadratic form
        """
        P = []
        for term in self._terms:
            P.append(term.build_penalties())
        return sp.sparse.block_diag(P).tocsc()

    def build_constraints(self, coefs, constraint_lam, constraint_l2):
        """
        Builds the GAM block-diagonal constraint matrix in quadratic form
        out of constraint matrices specified for each feature.

        behaves like a penalty, but with a very large lambda value, ie 1e6.

        Parameters
        ----------
        coefs : array-like containing the coefficients of a term

        constraint_lam : float,
            penalty to impose on the constraint.

            typically this is a very large number.

        constraint_l2 : float,
            loading to improve the numerical conditioning of the constraint
            matrix.

            typically this is a very small number.

        Returns
        -------
        C : sparse CSC matrix containing the model constraints in quadratic form
        """
        C = []
        for i, term in enumerate(self._terms):
            idxs = self.get_coef_indices(i=i)
            C.append(term.build_constraints(coefs[idxs], constraint_lam, constraint_l2))
        return sp.sparse.block_diag(C)


# Minimal representations
def l(feature, lam=0.6, penalties="auto", verbose=False):  # noqa: E743
    """

    See Also
    --------
    LinearTerm : for developer details
    """
    return LinearTerm(feature=feature, lam=lam, penalties=penalties, verbose=verbose)


def s(
    feature,
    n_splines=20,
    spline_order=3,
    lam=0.6,
    lam_bounds=None,
    penalties="auto",
    constraints=None,
    dtype="numerical",
    basis="ps",
    by=None,
    by_dtype="numeric",
    edge_knots=None,
    verbose=False,
):
    """

    See Also
    --------
    SplineTerm : for developer details
    """
    return SplineTerm(
        feature=feature,
        n_splines=n_splines,
        spline_order=spline_order,
        lam=lam,
        lam_bounds=lam_bounds,
        penalties=penalties,
        constraints=constraints,
        dtype=dtype,
        basis=basis,
        by=by,
        by_dtype=by_dtype,
        edge_knots=edge_knots,
        verbose=verbose,
    )


def f(feature, lam=0.6, penalties="auto", coding="one-hot", verbose=False):
    """

    See Also
    --------
    FactorTerm : for developer details
    """
    return FactorTerm(
        feature=feature, lam=lam, penalties=penalties, coding=coding, verbose=verbose
    )


def te(*args, **kwargs):
    """

    See Also
    --------
    TensorTerm : for developer details
    """
    return TensorTerm(*args, **kwargs)


class TiTerm(TensorTerm):
    """Pure tensor-product interaction: the tensor of the marginal
    penalty RANGE spaces (mgcv's ``ti``).

    For use alongside explicit main effects::

        LinearGAM(s(0) + s(1) + ti(0, 1))

    The ti's column space is the tensor product of the marginal
    penalties' ranges: the main-effect directions (in particular the
    constant) are annihilated, so the interaction cannot compete with
    the main-effect terms for identifiability. The penalty is the te
    penalty conjugated into that subspace - positive definite there,
    so no sum-to-zero constraint is applied. The coefficient count is
    the rank product of the marginal penalties (e.g. (k-2)**2 for two
    default cubic k-spline marginals).

    Caveats: sign constraints are not supported (they act on the raw
    kron coefficients, which the range projection does not preserve);
    the projector is (prod k_i) x (prod r_i) - practical for a handful
    of marginals with modest k. Marginal penalties must have a
    non-trivial range (a zero penalty has nothing to project onto).

    See Also
    --------
    TensorTerm : for developer details
    """

    _name = "ti_term"
    _minimal_name = "ti"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # the base classes set _name as instance attributes in their
        # __init__ - re-assign after super() so archives dispatch ti
        # terms back to this class
        self._name = "ti_term"
        self._minimal_name = "ti"

    def compile(self, X, verbose=False):
        super().compile(X, verbose=verbose)
        if self.hasconstraint:
            # the sign masks act on the raw kron coefficients; the
            # range projection does not preserve them
            raise NotImplementedError(
                "constraints on ti() terms are not supported: the sign "
                "masks act on the raw kron coefficients, which the "
                "range projection does not preserve"
            )
        # the tensor-level sum-to-zero Z is sized for the raw kron
        # space: drop it or the projection conjugation mismatches (the
        # PD penalty needs no constraint anyway)
        if getattr(self, "_sum_to_zero_Z_", None) is not None:
            del self._sum_to_zero_Z_
        self._compute_range_q()

    def _compute_range_q(self):
        """Per-marginal orthonormal range bases from the penalties.

        Scale-invariant: the null space of (lam + floor) * S is the
        null space of S, so lam and lam_bounds on the marginals do not
        change the projection. The matrix is normalized before the
        eigendecomposition because the claim is only mathematical:
        within a degenerate eigenvalue cluster the eigenvector basis is
        arbitrary, and LAPACK returns a different one for lam*S than
        for S - the cached Q must not depend on which lambda ran first
        (the shared-gridsearch grid, ADR-010). The invariance is exact
        only while the penalty stays proportional to one fixed matrix:
        lam and the bounds floor scale the same base matrices, while a
        marginal mixing several of them under independently searched lam
        ratios re-introduces grid dependence.
        """
        self._range_Q_ = []
        for t in self._terms:
            S = np.asarray(t.build_penalties().todense())
            S = (S + S.T) / 2.0
            scale = np.abs(S).max()
            if scale > 0:
                S = S / scale
            evals, evecs = np.linalg.eigh(S)
            if evals.max() <= 0:
                raise NotImplementedError(
                    "ti() requires penalized marginals: a marginal "
                    "penalty with no positive eigenvalues has no range "
                    "to project onto"
                )
            tol = float(evals.max()) * 1e-12
            self._range_Q_.append(sp.sparse.csc_array(evecs[:, evals > tol]))

    def _ensure_range_q(self):
        if getattr(self, "_range_Q_", None) is None:
            self._compute_range_q()

    @property
    def n_coefs(self):
        """The projected coefficient count: the rank product of the
        marginal penalties.
        """
        self._ensure_range_q()
        return int(np.prod([Q.shape[1] for Q in self._range_Q_]))

    def _kron_range_Q(self):
        self._ensure_range_q()
        K = self._range_Q_[0]
        for Q in self._range_Q_[1:]:
            K = sp.sparse.kron(K, Q, format="csc")
        return K

    def _run_transform(self):
        F = _kron_all([_marginal_fold(t) for t in self._terms])
        return sp.sparse.csc_array(F @ self._kron_range_Q())

    def build_columns(self, X, verbose=False):
        splines = super().build_columns(X, verbose=verbose)
        return sp.sparse.csc_array(
            sp.sparse.csc_array(splines).dot(self._kron_range_Q())
        )

    def build_penalties(self):
        P = sp.sparse.csc_array(super().build_penalties())
        K = self._kron_range_Q()
        return sp.sparse.csc_array(K.T.dot(P).dot(K))


def ti(*args, **kwargs):
    """

    See Also
    --------
    TiTerm : for developer details
    """
    return TiTerm(*args, **kwargs)


intercept = Intercept()

# copy docs
for _minimal, _class in zip(
    [l, s, f, te, ti], [LinearTerm, SplineTerm, FactorTerm, TensorTerm, TiTerm]
):
    _minimal.__doc__ = _class.__doc__ + _minimal.__doc__

del _class
del _minimal


TERMS = {
    "term": Term,
    "intercept_term": Intercept,
    "linear_term": LinearTerm,
    "spline_term": SplineTerm,
    "factor_term": FactorTerm,
    "tensor_term": TensorTerm,
    "ti_term": TiTerm,
    "term_list": TermList,
}

__all__ = [
    "f",
    "l",
    "s",
    "te",
    "intercept",
    "Term",
    "FactorTerm",
    "Intercept",
    "LinearTerm",
    "SplineTerm",
    "TensorTerm",
    "TermList",
]

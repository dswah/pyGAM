"""The model matrix kept as short runs of non-zeros instead of a sparse matrix.

A row of a cubic spline has 4 consecutive non-zeros. The sum-to-zero
transform destroys that structure (it doubles the density of the design), so
the raw basis B is kept and the transform T is applied to the small products:

    X = B T        X'WX = T' (B'WB) T        X beta = B (T beta)

The heavy loops live in origam/_kernels.c; origam/_kernels_py.py is the
drop-in NumPy version.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy as sp

from origam import _kernels_py
from origam.utils import dense_col

try:
    if os.environ.get("ORIGAM_DISABLE_NATIVE"):
        raise ImportError("native kernels disabled by ORIGAM_DISABLE_NATIVE")
    from origam import _kernels
except ImportError:
    _kernels = None

KERNELS = _kernels if _kernels is not None else _kernels_py

EPS = np.finfo(np.float64).eps
ROWS = 16_384  # rows evaluated at once
# a pass over the rows is split into at most GROUPS groups of at least
# GROUP_ROWS rows, whose M x M accumulators hold in ACCUMULATORS bytes
GROUPS = 8
GROUP_ROWS = 10_000
ACCUMULATORS = 1 << 26


def n_threads():
    """ORIGAM_NUM_THREADS, else OMP_NUM_THREADS (set by joblib workers), else 1."""
    for name in ("ORIGAM_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "")
        if value.isascii() and value.isdigit() and int(value) > 0:
            return int(value)
    return 1


def spline_runs(x, edge_knots, n_splines, order, periodic):
    """(start, val) of one spline run; raw columns: see raw_columns()."""
    lo, hi = np.sort(np.asarray(edge_knots, dtype=float))[[0, -1]]
    x = np.ascontiguousarray(x, dtype=float)
    start = np.empty(len(x), dtype=np.int32)
    val = np.empty(len(x) * (order + 1))
    cells = n_splines if periodic else n_splines - order
    kernels = KERNELS if order <= KERNELS.MAX_ORDER else _kernels_py
    kernels.basis(x, lo, hi, cells, order, int(periodic), 0, start, val)
    return start, val.reshape(len(x), order + 1)


def raw_columns(n_splines, order, periodic):
    """Raw width of a spline: a periodic basis is stored unwrapped."""
    return n_splines + order * periodic


def fold(n_splines, order, periodic):
    """Maps the unwrapped periodic columns back onto n_splines columns."""
    if not (periodic and order):
        return sp.sparse.eye_array(n_splines, format="csc")
    raw = np.arange(n_splines + order, dtype=np.int32)
    return sp.sparse.csc_array(
        (np.ones(len(raw)), (raw, raw % n_splines)), shape=(len(raw), n_splines)
    )


def column_sums(x, edge_knots, n_splines, order, periodic):
    """B' 1 for one spline, evaluated by blocks: O(n), no matrix."""
    total = np.zeros(raw_columns(n_splines, order, periodic))
    length = np.array([order + 1], dtype=np.int32)
    kernels = KERNELS if order <= KERNELS.MAX_ORDER else _kernels_py
    for lo in range(0, len(x), ROWS):
        start, val = spline_runs(
            x[lo : lo + ROWS], edge_knots, n_splines, order, periodic
        )
        n = len(start)
        kernels.rmatvec(start[None], val, length, n, 0, n, np.ones(n), total)
    return fold(n_splines, order, periodic).T @ total


def sum_to_zero(c):
    """Sparse basis of the null space of c' (pivot absorption, #530).

    Column j is e_j - (c_j / c_p) e_p. The pivot is the first entry within
    1e-9 of max|c|: on symmetric data several entries tie up to rounding, and
    a bare argmax would let the kernel or the CPU choose the parametrization.
    """
    c = np.asarray(c, dtype=float).ravel()
    norm = np.linalg.norm(c)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(
            "degenerate sum-to-zero constraint direction: the basis columns sum to zero"
        )
    c = c / norm
    size = np.abs(c)
    p = int(np.argmax(size >= size.max() * (1 - 1e-9)))
    # int32 on purpose: int64 indices here would spread to the whole model matrix
    keep = np.delete(np.arange(len(c), dtype=np.int32), p)
    j = np.arange(len(c) - 1, dtype=np.int32)
    Z = sp.sparse.csc_array(
        (
            np.r_[np.ones(len(j)), -c[keep] / c[p]],
            (np.r_[keep, np.full(len(j), p, dtype=np.int32)], np.r_[j, j]),
        ),
        shape=(len(c), len(j)),
    )
    Z.eliminate_zeros()  # empty basis columns: keep Z' P Z sparse (#294)
    return Z


class Design:
    """X = B T with B stored (or re-evaluated on the fly) as runs.

    Parameters
    ----------
    terms : iterable of compiled terms
    X : validated input data, dense or scipy.sparse CSC
    store : keep B in memory (True) or re-evaluate it at every pass (False,
        the working set is then independent of n)
    rows : rows evaluated at once
    """

    def __init__(self, terms, X, store=True, rows=ROWS):
        self.groups = _group_factor_by(list(terms))
        # row slices of a CSC matrix cost O(nnz) each
        self.X = X.tocsr() if sp.sparse.issparse(X) else X
        self.n = X.shape[0]
        self.rows = int(rows)
        if self.rows < 1:
            raise ValueError(f"rows must be positive, got {rows}")
        widths, lens, transforms = [], [], []
        for group in self.groups:
            head = group[0]
            widths.append(head._raw_width() * len(group))
            lens += head._run_lengths()
            transforms += [t._run_transform() for t in group]
        self.offsets = np.r_[0, np.cumsum(widths)].astype(int)
        self.M = int(self.offsets[-1])
        self.lens = np.asarray(lens, dtype=np.int32)
        self.T = sp.sparse.block_diag(transforms, format="csc")
        self.m = self.T.shape[1]
        self.shape = (self.n, self.m)
        # last product of gram_cached: (w2, N, R or None)
        self._last = (None, None, None)
        self._start = self._val = None
        if store:
            start = np.empty((len(self.lens), self.n), dtype=np.int32)
            val = np.empty(self.n * int(self.lens.sum()))
            self._map(lambda a, b: self._fill(start, val, a, b))
            self._start, self._val = start, val

    @property
    def kernels(self):
        """The C kernels, or their twins when a spline order is beyond them.

        A property: a module kept as an attribute cannot be pickled.
        """
        return KERNELS if self.lens.max() <= KERNELS.MAX_ORDER + 1 else _kernels_py

    # -- evaluation ---------------------------------------------------------

    def _evaluate(self, a, b):
        """Runs of the rows a..b: start (R, b - a), list of (b - a, len) values."""
        X = self.X[a:b]
        starts, vals = [], []
        for group, offset in zip(self.groups, self.offsets):
            s, v = _group_runs(group, X)
            starts += [row + np.int32(offset) for row in s]
            vals += v
        start = np.stack(starts).astype(np.int32, copy=False)
        # the only guard of the C kernels against an out-of-bounds access;
        # the upper bound adds in int64: start + len near 2**31 would wrap
        # int32 and slip past the check (CWE-190)
        if b > a and (
            start.min() < 0
            or (start.max(axis=1).astype(np.int64) + self.lens.astype(np.int64)).max()
            > self.M
        ):
            raise IndexError("a row refers to a column outside of the basis")
        return start, vals

    def _fill(self, start, val, a, b):
        """Store the runs of the rows a..b, one block of values per run."""
        for lo in range(a, b, self.rows):
            hi = min(lo + self.rows, b)
            start[:, lo:hi], vals = self._evaluate(lo, hi)
            offset = 0
            for v in vals:
                length = v.shape[1]
                val[offset + lo * length : offset + hi * length] = v.ravel()
                offset += self.n * length

    def _check_vector(self, v, name):
        """Row-length guard: the re-evaluated path slices w[lo:hi], which
        would silently read the first n entries of an over-length vector
        (the stored path is caught by the kernels' own size checks).
        """
        v = np.asarray(v)
        if v.shape != (self.n,):
            raise ValueError(f"{name} must have length {self.n}, got shape {v.shape}")
        return v

    def _pieces(self, a, b):
        """Yield (kernel arguments, slice of the length-n vectors) over a..b."""
        if self._start is not None:
            yield (self._start, self._val, self.lens, self.n, a, b), slice(None)
            return
        for lo in range(a, b, self.rows):
            hi = min(lo + self.rows, b)
            start, vals = self._evaluate(lo, hi)
            val = np.concatenate([v.ravel() for v in vals])
            yield (start, val, self.lens, hi - lo, 0, hi - lo), slice(lo, hi)

    def _map(self, fn, groups=GROUPS):
        """[fn(a, b)] over fixed groups of rows.

        The groups depend on the data only, never on the number of threads:
        a sum over them is bit-identical with 1 or 8 threads.
        """
        groups = max(1, min(groups, self.n // GROUP_ROWS))
        edges = np.linspace(0, self.n, groups + 1).astype(int).tolist()
        workers = min(n_threads(), groups, 64)  # gram's group count grows as M shrinks
        if workers < 2:
            return [fn(a, b) for a, b in zip(edges[:-1], edges[1:])]
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(fn, edges[:-1], edges[1:]))

    # -- products -----------------------------------------------------------

    def dot(self, coef):
        """X @ coef."""
        beta = np.ascontiguousarray(self.T @ np.asarray(coef, dtype=float).ravel())
        out = np.empty(self.n)

        def job(a, b):
            for args, rows in self._pieces(a, b):
                self.kernels.matvec(*args, beta, out[rows])

        self._map(job)
        return out

    def rmatvec(self, x):
        """X' @ x."""
        x = np.ascontiguousarray(self._check_vector(x, "x"), dtype=float)

        def job(a, b):
            r = np.zeros(self.M)
            for args, rows in self._pieces(a, b):
                self.kernels.rmatvec(*args, x[rows], r)
            return r

        return self.T.T @ np.sum(self._map(job), axis=0)

    def gram(self, w2, wz=None):
        """X' diag(w2) X and X' wz (None when wz is None)."""
        w2 = self._check_vector(w2, "w2")
        rhs = None if wz is None else self._check_vector(wz, "wz")
        w2 = np.ascontiguousarray(w2, dtype=float)
        rhs = (
            np.zeros(self.n) if rhs is None else np.ascontiguousarray(rhs, dtype=float)
        )

        def job(a, b):
            N, r = np.zeros((self.M, self.M)), np.zeros(self.M)
            for args, rows in self._pieces(a, b):
                self.kernels.gram(*args, w2[rows], rhs[rows], N, r)
            return N, r

        (N, r), *others = self._map(job, ACCUMULATORS // (8 * self.M**2))
        for N_group, r_group in others:
            N += N_group
            r += r_group
        N = np.triu(N) + np.triu(N, 1).T
        # magnitude of every column before T cancels part of it
        size = (abs(self.T).T @ np.sqrt(np.diag(N))) ** 2
        N = self.T.T @ (self.T.T @ N).T
        N = (N + N.T) / 2.0
        # a column without data, or cancelled by T, must be exactly null:
        # rounding noise on the diagonal (of either sign) would be scaled up
        # to a real column
        empty = np.diag(N) <= self.m * EPS * size
        N[empty] = 0.0
        N[:, empty] = 0.0
        return N, None if wz is None else self.T.T @ r

    def gram_cached(self, w2, wz):
        """gram(), remembering the last product.

        With constant working weights the candidates of a gridsearch share
        N and R.
        """
        last = self._last  # one read: other threads may replace it
        if last[0] is not None and np.array_equal(w2, last[0]):
            return last[1], self.rmatvec(wz)
        N, rhs = self.gram(w2, wz)
        self._last = (w2, N, None)
        return N, rhs

    def r_factor_cached(self, w2, N):
        """r_factor(), shared like gram_cached().

        Keyed on the identity of N: the caller must pass the w2 that
        produced N - in _pirls the cached N is only ever paired with the
        weights it was built from (the loop recomputes N on every weight
        change), so a hit returns the R factored for exactly those
        weights.
        """
        last = self._last
        if last[1] is not N:
            return self.r_factor(w2, N)
        if last[2] is None:
            last = self._last = (last[0], N, self.r_factor(w2, N))
        return last[2]

    def r_factor(self, w2, N):
        """R with R'R = X' diag(w2) X, as accurate as a QR of the design.

        N is that product. Its Cholesky factor carries a relative error of
        eps * cond(N): enough while cond(N) < 1e6. Beyond, the coefficients
        are split into well (V1) and poorly (V0) determined directions, and
        the Gram matrix of X [V1 / sigma, V0] - condition number ~1 on its
        first block - is formed in a second pass over the rows and factored
        by blocks (CholeskyQR2 with a deflated block). V0 holds the exact
        confounds, e.g. a constrained term against the intercept.

        Returns None when a QR of the design is needed: more columns than
        rows, or poorly determined directions that Cholesky cannot rank
        (it may also return a valid R for m > n; None always means "take
        the QR path").
        """
        m = self.m
        # unit columns: cond(N) must not depend on the features' units
        d = np.sqrt(np.diag(N))
        empty = d == 0
        d[empty] = 1.0
        N = N / d / d[:, None]
        try:
            R = sp.linalg.cholesky(N, check_finite=False)
            rcond = sp.linalg.lapack.dpocon(R, np.abs(N).sum(axis=0).max())[0]
        except sp.linalg.LinAlgError:
            rcond = 0.0
        if rcond > 1e-6:
            return R * d

        try:
            lam, V = np.linalg.eigh(N)
        except sp.linalg.LinAlgError:
            return None
        good = lam > 1e-10 * lam[-1]
        V1, V0, sigma = V[:, good], V[:, ~good], np.sqrt(lam[good])
        r = len(sigma)
        right = self.T @ (np.hstack([V1 / sigma, V0]) / d[:, None])
        G = np.zeros((m, m))
        for Q in self.dense_blocks(np.sqrt(w2), right):
            G += Q.T @ Q
        if np.linalg.norm(G[:r, :r] - np.eye(r)) > 0.1:
            return None
        R11 = sp.linalg.cholesky(G[:r, :r], check_finite=False)
        R10 = sp.linalg.solve_triangular(R11, G[:r, r:], trans="T", check_finite=False)
        S = G[r:, r:] - R10.T @ R10  # what V0 adds to the span of X V1
        R00 = np.zeros_like(S)
        if np.trace(S) > (m * EPS) ** 2 * self.n:  # above the noise of the product
            try:
                R00 = sp.linalg.cholesky(S, check_finite=False)
            except sp.linalg.LinAlgError:
                return None
            if sp.linalg.lapack.dtrcon(R00)[0] < 1e-5:
                return None
        R = np.vstack([R11 @ (sigma[:, None] * V1.T) + R10 @ V0.T, R00 @ V0.T])
        R[:, empty] = 0.0  # exactly, see gram()
        return R * d

    def quadform(self, cov):
        """diag(X cov X').

        The conjugated covariance C = T cov T' is dense (M, M): memory
        scales with the square of the raw basis width (the kernel
        contract; fine for spline models, a follow-up chunks tensors).
        """
        C = np.ascontiguousarray(self.T @ (self.T @ cov).T)
        out = np.empty(self.n)

        def job(a, b):
            for args, rows in self._pieces(a, b):
                self.kernels.quadform(*args, C, self.M, out[rows])

        self._map(job)
        return out

    def dense_blocks(self, sw, right=None, rows=4096):
        """Yield dense row blocks of diag(sw) X (or of diag(sw) B right)."""
        sw = np.ascontiguousarray(self._check_vector(sw, "sw"), dtype=float)
        right = self.T if right is None else right
        if self._start is None:  # re-evaluated: never more than self.rows at once
            rows = min(rows, self.rows)
        for lo in range(0, self.n, rows):
            hi = min(lo + rows, self.n)
            D = np.empty((hi - lo, self.M))
            for args, part in self._pieces(lo, hi):
                self.kernels.scatter(*args, sw[part], self.M, D[_shift(part, lo)])
            yield D @ right


def _shift(part, lo):
    return part if part.start is None else slice(part.start - lo, part.stop - lo)


def _group_factor_by(terms):
    """Expanded factor-by levels share one basis: one group per by-term."""
    groups = []
    for term in terms:
        key = _by_key(term)
        if key is not None and groups and _by_key(groups[-1][0]) == key:
            groups[-1].append(term)
        else:
            groups.append([term])
    return groups


def _by_key(term):
    if getattr(term, "by_level", None) is None:
        return None
    return (
        term.feature,
        term.by,
        term.n_splines,
        term.spline_order,
        term.basis,
        tuple(np.ravel(term.edge_knots_)),
        tuple(term.by_levels),
    )


def _group_runs(group, X):
    head = group[0]
    if getattr(head, "by_level", None) is None:
        return head._runs(X)
    # one run for the whole factor: the row's level selects the column block
    codes = dense_col(X[:, head.by])
    if not np.all(np.isin(codes, head.by_levels)):
        unknown = np.setdiff1d(np.unique(codes), head.by_levels)
        raise ValueError(
            "factor by-variable contains level codes unseen at "
            f"fit time: {unknown.tolist()}"
        )
    start, val = head._basis_runs(X)
    first = min(head.by_levels)  # codes are contiguous, not small
    position = np.full(max(head.by_levels) - first + 1, -1)
    position[[t.by_level - first for t in group]] = np.arange(len(group))
    level = position[codes.astype(int) - first]
    if (level < 0).any():  # a single level of the factor (partial dependence)
        val = val * (level >= 0)[:, None]
        level = np.maximum(level, 0)
    return [start + (level * head._raw_width()).astype(np.int32)], [val]

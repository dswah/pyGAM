/* origam/_kernels.c - uniform B-spline kernels.
 *
 * Every term is stored as "runs": for run r and row i, len[r] consecutive
 * columns starting at start[r][i], with values val_r[i][0..len[r]-1].
 *   cubic spline  -> 1 run of 4        linear / factor / intercept -> 1 run of 1
 *   te(a, b)      -> (order_a + 1) runs of (order_b + 1)
 * Two runs never touch the same column in the same row.
 *
 * Contracts (enforced by the Python side, see origam/_design.py):
 *   - no allocation here: every output buffer belongs to the caller;
 *   - the GIL is released: concurrent callers may share an output buffer
 *     only with disjoint [a, b) row ranges;
 *   - 0 <= start and start + len <= M, checked once when the design is built;
 *   - masked rows carry w2 = 0 AND wz = 0 (0 * inf would be NaN).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define OG_MAX_ORDER 15 /* highest spline order handled in C */
#define OG_BLOCK 256    /* rows per cache block */

#if defined(_MSC_VER)
#define OG_RESTRICT __restrict
#else
#define OG_RESTRICT restrict
#endif

/* ------------------------------------------------------------------ basis */

/* The p + 1 non-zero B-splines of order p at offset u of a unit cell. */
static inline void local_deboor(double u, int p, double *N)
{
    N[0] = 1.0;
    for (int j = 1; j <= p; ++j) {
        double saved = 0.0;
        for (int r = 0; r < j; ++r) {
            const double t = N[r] / j;
            N[r] = saved + (r + 1 - u) * t;
            saved = (u + (j - r - 1)) * t;
        }
        N[j] = saved;
    }
}

static inline void basis_rows(const double *OG_RESTRICT x, ptrdiff_t n, double lo,
                              double hi, int cells, const int p, int periodic,
                              int32_t col0, int32_t *OG_RESTRICT start,
                              double *OG_RESTRICT val)
{
    const double scale = (hi > lo) ? hi - lo : 1.0;
    const double period = 1.0 + 1e-9; /* same wrap as utils.b_spline_basis */
    const double step = 1.0 / cells;
    for (ptrdiff_t i = 0; i < n; ++i) {
        double s = (x[i] - lo) / scale;
        if (periodic && !(s >= 0.0 && s < period)) {
            s = fmod(s, period);
            if (s < 0.0)
                s += period;
        }
        const double t = s * cells;
        double u, d = 0.0;
        int k;
        if (!(s >= 0.0)) { /* left of the domain, or NaN: never cast NaN to int */
            k = 0;
            u = 0.0;
            d = t;
        } else if (s > 1.0) {
            k = cells - 1;
            u = 1.0;
            d = t - cells;
        } else {
            k = (int)t;
            if (k >= cells)
                k = cells - 1;
            u = t - k;
        }
        double *w = val + i * (p + 1);
        if (p == 0) {
            /* indicator basis: same bins as the knot comparisons it replaces */
            if (k > 0 && s < k * step)
                --k;
            else if (k + 1 < cells && s >= (k + 1) * step)
                ++k;
            w[0] = (s >= 0.0 && s < 1.0 + 1e-9) ? 1.0 : 0.0;
        } else {
            local_deboor(u, p, w);
            if (d != 0.0) { /* linear extrapolation past the edge knots */
                double q[OG_MAX_ORDER + 1];
                local_deboor(u, p - 1, q);
                for (int l = 0; l <= p; ++l)
                    w[l] += d * ((l > 0 ? q[l - 1] : 0.0) - (l < p ? q[l] : 0.0));
            }
        }
        start[i] = col0 + k;
    }
}

static void basis(const double *x, ptrdiff_t n, double lo, double hi, int cells,
                  int p, int periodic, int32_t col0, int32_t *start, double *val)
{
    if (p == 3) /* constant propagation unrolls the cubic case */
        basis_rows(x, n, lo, hi, cells, 3, periodic, col0, start, val);
    else
        basis_rows(x, n, lo, hi, cells, p, periodic, col0, start, val);
}

/* ------------------------------------------------- B' diag(w2) B and B' wz */

static inline void gram_pair(const int la, const int lb, const int32_t *OG_RESTRICT sa,
                             const int32_t *OG_RESTRICT sb, const double *OG_RESTRICT wa,
                             const double *OG_RESTRICT vb, ptrdiff_t cnt, ptrdiff_t M,
                             double *OG_RESTRICT N)
{
    for (ptrdiff_t i = 0; i < cnt; ++i) {
        double *row = N + (ptrdiff_t)sa[i] * M + sb[i];
        const double *a = wa + i * la, *b = vb + i * lb;
        for (int c = 0; c < la; ++c, row += M)
            for (int e = 0; e < lb; ++e)
                row[e] += a[c] * b[e];
    }
}

/* Accumulates the upper block triangle of N (M x M, row-major) and r (M). */
static void gram(const int32_t *start, const double *val, const int32_t *len,
                 ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                 const double *w2, const double *wz, ptrdiff_t M, double *N, double *r)
{
    double wv[OG_BLOCK * (OG_MAX_ORDER + 1)];
    for (ptrdiff_t lo = a; lo < b; lo += OG_BLOCK) {
        const ptrdiff_t cnt = (b - lo < OG_BLOCK) ? b - lo : OG_BLOCK;
        const double *va = val;
        for (ptrdiff_t p = 0; p < R; ++p) {
            const int la = len[p];
            const int32_t *sa = start + p * n + lo;
            const double *xa = va + lo * la;
            for (ptrdiff_t i = 0; i < cnt; ++i)
                for (int c = 0; c < la; ++c) {
                    wv[i * la + c] = w2[lo + i] * xa[i * la + c];
                    r[sa[i] + c] += wz[lo + i] * xa[i * la + c];
                }
            const double *vb = va;
            for (ptrdiff_t q = p; q < R; ++q) {
                const int lb = len[q];
                const int32_t *sb = start + q * n + lo;
                const double *xb = vb + lo * lb;
                if (la == 4 && lb == 4)
                    gram_pair(4, 4, sa, sb, wv, xb, cnt, M, N);
                else if (la == 4 && lb == 1)
                    gram_pair(4, 1, sa, sb, wv, xb, cnt, M, N);
                else if (la == 1 && lb == 4)
                    gram_pair(1, 4, sa, sb, wv, xb, cnt, M, N);
                else
                    gram_pair(la, lb, sa, sb, wv, xb, cnt, M, N);
                vb += n * lb;
            }
            va += n * la;
        }
    }
}

/* ------------------------------------------------------- products by vectors */

static void matvec(const int32_t *start, const double *val, const int32_t *len,
                   ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                   const double *beta, double *out)
{
    for (ptrdiff_t i = a; i < b; ++i)
        out[i] = 0.0;
    for (ptrdiff_t lo = a; lo < b; lo += 4 * OG_BLOCK) {
        const ptrdiff_t hi = (b - lo < 4 * OG_BLOCK) ? b : lo + 4 * OG_BLOCK;
        const double *v = val;
        for (ptrdiff_t p = 0; p < R; ++p) {
            const int l = len[p];
            const int32_t *s = start + p * n;
            if (l == 4)
                for (ptrdiff_t i = lo; i < hi; ++i) {
                    const double *c = beta + s[i], *w = v + 4 * i;
                    out[i] += c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + c[3] * w[3];
                }
            else
                for (ptrdiff_t i = lo; i < hi; ++i)
                    for (int e = 0; e < l; ++e)
                        out[i] += beta[s[i] + e] * v[i * l + e];
            v += n * l;
        }
    }
}

static void rmatvec(const int32_t *start, const double *val, const int32_t *len,
                    ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                    const double *x, double *r)
{
    for (ptrdiff_t p = 0; p < R; ++p) {
        const int l = len[p];
        const int32_t *s = start + p * n;
        for (ptrdiff_t i = a; i < b; ++i)
            for (int e = 0; e < l; ++e)
                r[s[i] + e] += x[i] * val[i * l + e];
        val += n * l;
    }
}

/* -------------------------------------------------------- diag(B C B') */

static inline void quad_pair(const int la, const int lb, const double scale,
                             const int32_t *OG_RESTRICT sa, const int32_t *OG_RESTRICT sb,
                             const double *OG_RESTRICT va, const double *OG_RESTRICT vb,
                             ptrdiff_t cnt, ptrdiff_t M, const double *OG_RESTRICT C,
                             double *OG_RESTRICT out)
{
    for (ptrdiff_t i = 0; i < cnt; ++i) {
        const double *row = C + (ptrdiff_t)sa[i] * M + sb[i];
        const double *a = va + i * la, *b = vb + i * lb;
        double acc = 0.0;
        for (int c = 0; c < la; ++c, row += M) {
            double t = 0.0;
            for (int e = 0; e < lb; ++e)
                t += row[e] * b[e];
            acc += a[c] * t;
        }
        out[i] += scale * acc;
    }
}

static void quadform(const int32_t *start, const double *val, const int32_t *len,
                     ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b, ptrdiff_t M,
                     const double *C, double *out)
{
    for (ptrdiff_t i = a; i < b; ++i)
        out[i] = 0.0;
    for (ptrdiff_t lo = a; lo < b; lo += OG_BLOCK) {
        const ptrdiff_t cnt = (b - lo < OG_BLOCK) ? b - lo : OG_BLOCK;
        const double *va = val;
        for (ptrdiff_t p = 0; p < R; ++p) {
            const int la = len[p];
            const int32_t *sa = start + p * n + lo;
            const double *vb = va;
            for (ptrdiff_t q = p; q < R; ++q) {
                const int lb = len[q];
                const int32_t *sb = start + q * n + lo;
                const double f = (p == q) ? 1.0 : 2.0;
                if (la == 4 && lb == 4)
                    quad_pair(4, 4, f, sa, sb, va + lo * 4, vb + lo * 4, cnt, M, C, out + lo);
                else
                    quad_pair(la, lb, f, sa, sb, va + lo * la, vb + lo * lb, cnt, M, C, out + lo);
                vb += n * lb;
            }
            va += n * la;
        }
    }
}

/* ------------------------------------------- dense rows sqrt(w) * B (rows x M) */

static void scatter(const int32_t *start, const double *val, const int32_t *len,
                    ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                    const double *sw, ptrdiff_t M, double *D)
{
    memset(D, 0, (size_t)(b - a) * (size_t)M * sizeof(double));
    for (ptrdiff_t p = 0; p < R; ++p) {
        const int l = len[p];
        const int32_t *s = start + p * n;
        for (ptrdiff_t i = a; i < b; ++i)
            for (int e = 0; e < l; ++e)
                D[(i - a) * M + s[i] + e] = sw[i] * val[i * l + e];
        val += n * l;
    }
}

/* ================================================== Python binding (abi3) */

enum { RO = 0, RW = 1 };

static int get_buf(PyObject *o, Py_buffer *v, char kind, int rw, const char *name)
{
    if (PyObject_GetBuffer(o, v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (rw ? PyBUF_WRITABLE : 0)))
        return -1;
    const char *f = v->format ? v->format : "B";
    if (*f == '@' || *f == '=')
        ++f;
    const int ok = (kind == 'd') ? (*f == 'd' && v->itemsize == 8)
                                 : ((*f == 'i' || *f == 'l') && v->itemsize == 4);
    if (!ok || f[1] != '\0') {
        PyErr_Format(PyExc_TypeError, "%s: expected a C-contiguous %s array", name,
                     kind == 'd' ? "float64" : "int32");
        PyBuffer_Release(v);
        return -1;
    }
    return 0;
}

typedef struct {
    Py_buffer v[8];
    int n;
} Bufs;

static void release(Bufs *b)
{
    while (b->n > 0)
        PyBuffer_Release(&b->v[--b->n]);
}

/* returns the element count, or -1 with an exception set (buffers released) */
static ptrdiff_t take(Bufs *b, PyObject *o, char kind, int rw, const char *name)
{
    if (b->n >= 8) { /* every caller must stay within Bufs.v's 8 slots */
        PyErr_SetString(PyExc_RuntimeError, "too many buffers");
        return -1;
    }
    if (get_buf(o, &b->v[b->n], kind, rw, name)) {
        release(b);
        return -1;
    }
    const Py_buffer *v = &b->v[b->n++];
    return v->len / v->itemsize;
}

#define PTR(b, i, T) ((T *)(b).v[i].buf)

/* start (R x n), val (n * sum(len)), len (R): shared by every design kernel */
typedef struct {
    const int32_t *start, *len;
    const double *val;
    ptrdiff_t R, n;
} Runs;

static int take_runs(Bufs *b, PyObject *start, PyObject *val, PyObject *len, Py_ssize_t n,
                     Py_ssize_t a, Py_ssize_t e, Runs *r)
{
    const ptrdiff_t cs = take(b, start, 'i', RO, "start");
    if (cs < 0)
        return -1;
    const ptrdiff_t cv = take(b, val, 'd', RO, "val");
    if (cv < 0)
        return -1;
    const ptrdiff_t R = take(b, len, 'i', RO, "len");
    if (R < 0)
        return -1;
    const int32_t *l = PTR(*b, 2, int32_t);
    ptrdiff_t K = 0;
    for (ptrdiff_t p = 0; p < R; ++p) {
        if (l[p] < 1 || l[p] > OG_MAX_ORDER + 1) {
            PyErr_SetString(PyExc_ValueError, "inconsistent run buffers");
            release(b);
            return -1;
        }
        K += l[p];
    }
    /* every size product is checked division-first so a crafted huge n or K
     * cannot overflow ptrdiff_t before the comparison rejects it (CWE-190) */
    if (n < 0 || a < 0 || a > e || e > n
        || (R > 0 && (n > cs / R || cs != R * n)) || (R == 0 && cs != 0)
        || (K == 0 && cv != 0) || (K > 0 && n > cv / K) || cv != n * K) {
        PyErr_SetString(PyExc_ValueError, "inconsistent run buffers");
        release(b);
        return -1;
    }
    r->start = PTR(*b, 0, int32_t);
    r->val = PTR(*b, 1, double);
    r->len = l;
    r->R = R;
    r->n = n;
    return 0;
}

static PyObject *bad_size(Bufs *b, const char *what)
{
    PyErr_Format(PyExc_ValueError, "wrong size for %s", what);
    release(b);
    return NULL;
}

static PyObject *py_basis(PyObject *self, PyObject *args)
{
    PyObject *ox, *os, *ov;
    double lo, hi;
    int cells, p, periodic, col0;
    Bufs b = {.n = 0};
    (void)self;
    if (!PyArg_ParseTuple(args, "OddiiiiOO", &ox, &lo, &hi, &cells, &p, &periodic, &col0, &os, &ov))
        return NULL;
    if (p < 0 || p > OG_MAX_ORDER || cells < 1 || col0 < 0
        || col0 > INT32_MAX - cells)
        return PyErr_Format(PyExc_ValueError, "unsupported basis: order %d, %d cells", p, cells);
    const ptrdiff_t n = take(&b, ox, 'd', RO, "x");
    if (n < 0)
        return NULL;
    const ptrdiff_t cs = take(&b, os, 'i', RW, "start");
    if (cs < 0)
        return NULL;
    const ptrdiff_t cv = take(&b, ov, 'd', RW, "val");
    if (cv < 0)
        return NULL;
    if (cs != n || cv != n * (p + 1))
        return bad_size(&b, "start/val");
    Py_BEGIN_ALLOW_THREADS
    basis(PTR(b, 0, double), n, lo, hi, cells, p, periodic, col0, PTR(b, 1, int32_t),
          PTR(b, 2, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyObject *py_gram(PyObject *self, PyObject *args)
{
    PyObject *os, *ov, *ol, *ow, *oz, *oN, *orr;
    Py_ssize_t n, a, e;
    Bufs b = {.n = 0};
    Runs r;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOnnnOOOO", &os, &ov, &ol, &n, &a, &e, &ow, &oz, &oN, &orr))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t cw = take(&b, ow, 'd', RO, "w2");
    if (cw < 0)
        return NULL;
    const ptrdiff_t cz = take(&b, oz, 'd', RO, "wz");
    if (cz < 0)
        return NULL;
    const ptrdiff_t cN = take(&b, oN, 'd', RW, "N");
    if (cN < 0)
        return NULL;
    const ptrdiff_t M = take(&b, orr, 'd', RW, "r");
    if (M < 0)
        return NULL;
    if (M < 1 || M > ((ptrdiff_t)1 << 31) || cw != n || cz != n || cN != M * M)
        return bad_size(&b, "w2/wz/N/r");
    Py_BEGIN_ALLOW_THREADS
    gram(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), PTR(b, 4, double), M,
         PTR(b, 5, double), PTR(b, 6, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

/* matvec(start, val, len, n, a, b, beta, out) / rmatvec(start, val, len, n, a, b, x, r) */
static PyObject *py_product(PyObject *args, int transpose)
{
    PyObject *os, *ov, *ol, *oi, *oo;
    Py_ssize_t n, a, e;
    Bufs b = {.n = 0};
    Runs r;
    if (!PyArg_ParseTuple(args, "OOOnnnOO", &os, &ov, &ol, &n, &a, &e, &oi, &oo))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t ci = take(&b, oi, 'd', RO, "input vector");
    if (ci < 0)
        return NULL;
    const ptrdiff_t co = take(&b, oo, 'd', RW, "output vector");
    if (co < 0)
        return NULL;
    if ((transpose ? ci : co) != n)
        return bad_size(&b, "the length-n vector");
    Py_BEGIN_ALLOW_THREADS
    if (transpose)
        rmatvec(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), PTR(b, 4, double));
    else
        matvec(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), PTR(b, 4, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyObject *py_matvec(PyObject *self, PyObject *args)
{
    (void)self;
    return py_product(args, 0);
}

static PyObject *py_rmatvec(PyObject *self, PyObject *args)
{
    (void)self;
    return py_product(args, 1);
}

/* quadform(start, val, len, n, a, b, C, out) / scatter(start, val, len, n, a, b, sw, D) */
static PyObject *py_quadform(PyObject *self, PyObject *args)
{
    PyObject *os, *ov, *ol, *oC, *oo;
    Py_ssize_t n, a, e, M;
    Bufs b = {.n = 0};
    Runs r;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOnnnOnO", &os, &ov, &ol, &n, &a, &e, &oC, &M, &oo))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t cC = take(&b, oC, 'd', RO, "C");
    if (cC < 0)
        return NULL;
    const ptrdiff_t co = take(&b, oo, 'd', RW, "out");
    if (co < 0)
        return NULL;
    if (M < 1 || M > ((ptrdiff_t)1 << 31) || cC != M * M || co != n)
        return bad_size(&b, "C/out");
    Py_BEGIN_ALLOW_THREADS
    quadform(r.start, r.val, r.len, r.R, n, a, e, M, PTR(b, 3, double), PTR(b, 4, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyObject *py_scatter(PyObject *self, PyObject *args)
{
    PyObject *os, *ov, *ol, *ow, *oD;
    Py_ssize_t n, a, e, M;
    Bufs b = {.n = 0};
    Runs r;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOnnnOnO", &os, &ov, &ol, &n, &a, &e, &ow, &M, &oD))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t cw = take(&b, ow, 'd', RO, "sw");
    if (cw < 0)
        return NULL;
    const ptrdiff_t cD = take(&b, oD, 'd', RW, "D");
    if (cD < 0)
        return NULL;
    if (M < 1 || M > ((ptrdiff_t)1 << 31) || cw != n || e - a > cD / M
        || cD != (e - a) * M)
        return bad_size(&b, "sw/D");
    Py_BEGIN_ALLOW_THREADS
    scatter(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), M, PTR(b, 4, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"basis", py_basis, METH_VARARGS, "basis(x, lo, hi, cells, order, periodic, col0, start, val)"},
    {"gram", py_gram, METH_VARARGS, "gram(start, val, len, n, a, b, w2, wz, N, r)"},
    {"matvec", py_matvec, METH_VARARGS, "matvec(start, val, len, n, a, b, beta, out)"},
    {"rmatvec", py_rmatvec, METH_VARARGS, "rmatvec(start, val, len, n, a, b, x, r)"},
    {"quadform", py_quadform, METH_VARARGS, "quadform(start, val, len, n, a, b, C, M, out)"},
    {"scatter", py_scatter, METH_VARARGS, "scatter(start, val, len, n, a, b, sw, M, D)"},
    {NULL, NULL, 0, NULL}};

static int exec_module(PyObject *m)
{
    return PyModule_AddIntConstant(m, "MAX_ORDER", OG_MAX_ORDER);
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, (void *)exec_module},
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_kernels",
                                    "Uniform B-spline kernels for origam.", 0,
                                    methods, slots, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__kernels(void)
{
    return PyModuleDef_Init(&module);
}

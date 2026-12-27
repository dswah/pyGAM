# origam

<a href="https://github.com/DataExMachina/origam"><img src="docs/assets/logo.svg" width="250" align="right" /></a>

Generalized Additive Models in Python.

**origam is a fork of [pyGAM](https://github.com/dswah/pyGAM)**, carrying the
upstream library forward with a reworked solver, statistics, and API.
Version **1.0.0** — see the [changelog](CHANGELOG.md) for what this fork
changes and fixes.

|  | **[Documentation](https://dataexmachina.github.io/origam/)** · **[Contributing](CONTRIBUTING.md)** · **[Changelog](CHANGELOG.md)** |
|---|---|
| **Open Source** | [![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE) |
| **CI** | [![github-actions](https://img.shields.io/github/actions/workflow/status/DataExMachina/origam/ci.yml?logo=github)](https://github.com/DataExMachina/origam/actions/workflows/ci.yml) |

## Quick start

```python
import numpy as np
from origam import LinearGAM, s

rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100).reshape(-1, 1)
y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=100)

gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

y_pred = gam.predict(np.linspace(0, 5, 200).reshape(-1, 1))
```

The full walk-through lives in
[`examples/basic_gam_regression.py`](examples/basic_gam_regression.py).

## Examples

Three worked examples live in [`examples/`](examples/) — each writes its
figure with matplotlib (regenerate with `python examples/<name>.py`):

**Wage regression** — ISLR's `Wage` survey (2003–2009): `year` and `age`
as smooth terms, `education` as a factor term.

![Wage partial dependence](docs/figures/wage_pdep.png)

**Credit default** — `LogisticGAM` with the fork's `probability=True`
partial dependence in probability units.

![Default probability partial dependence](docs/figures/default_pdep.png)

**Chicago pollution and mortality** — `PoissonGAM` on the classic NMMAPS
data (daily deaths ~ time, temperature, PM10, ozone).

![Chicago partial dependence](docs/figures/chicago_pdep.png)

The rendered versions live in
[the documentation](https://dataexmachina.github.io/origam/).

## Installation

origam is not published to PyPI: install from the repository.

```
pip install git+https://github.com/DataExMachina/origam.git
```

The package installs and imports as `origam`.

## Documentation

- The documentation site: <https://dataexmachina.github.io/origam/>
  (usage, examples, the quick-start notebook, the full API reference).
- A minimal end-to-end regression script lives in
  [`examples/basic_gam_regression.py`](examples/basic_gam_regression.py).

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for the
development setup, the test workflow, and the conventions: one branch per
change, tests first, `--no-ff` merges after independent review.

<details>
<summary><b>pyGAM heritage — comparison, benchmarks, background, citing &amp; references</b></summary>

### origam vs pyGAM

origam 1.0.0 is a ground-up rework of pyGAM 0.12.0. What the fork changes:

| | pyGAM 0.12.0 | origam 1.0.0 |
|---|---|---|
| Statistics pass (macOS/Accelerate) | blocked-QR accumulation segfaults under repeated fits — the upstream test suite hard-crashed at ~36% | no QR of the full design in an ordinary fit, only as a fallback — the crash class removed |
| Fit statistics | REML silently wrong outside Gaussian + identity; GCV/UBRE and the pseudo-R² null ignore offsets | REML gated to the valid case; statistics are offset-aware; McFadden is the actual McFadden definition |
| Tensor interactions | `te()` only | `te()` plus `ti()`, a pure tensor interaction, with by-term rendering and sum-to-zero identifiability |
| sklearn contract | `clone()` reverts distribution parameters to defaults | `clone` and `GridSearchCV` round-trip the full configuration, distribution parameters included |
| Offsets | not supported | the standard GLM offset on `fit`/`predict`, with offset-aware statistics |
| Save/load | pickle-based | `npz` archives with a metadata block stamping the producing version |

**Performance** (measured 2026-12-25, after the M9 acceleration series —
the plan's ADR-002..009; macOS, Python 3.13.7, numpy 2.5.5, scipy 1.16.3;
8 features × 20 splines; best-of-3 wall time, tracemalloc peak; reproduce
the origam column with `benchmarks/bench.py`, and the pyGAM column with a
copy of it that imports from `pygam` instead of `origam`, in a separate
venv with `pygam==0.12.0`, both with `OPENBLAS_NUM_THREADS=1`):

| Scenario | pyGAM 0.12.0 | origam 1.0.0 | ratio |
|---|---|---|---|
| fit, n=10⁴ | 0.097 s / 100 MB | 0.018 s / 7 MB | 5.4× faster, 14× less memory |
| gridsearch, n=10⁴ | 0.70 s / 103 MB | 0.12 s / 8 MB | 5.8× faster |
| confidence intervals, n=10⁴ | 0.036 s / 30 MB | 0.003 s / 6 MB | 12× faster |
| fit, n=10⁵ | 1.14 s / 988 MB | 0.049 s / 49 MB | 23× faster, 20× less memory |
| gridsearch, n=10⁵ | 7.58 s / 992 MB | 0.31 s / 51 MB | 24× faster |
| confidence intervals, n=10⁵ | 0.57 s / 298 MB | 0.023 s / 17 MB | 25× faster |
| predict, n=10⁵ | 0.23 s / 140 MB | 0.008 s / 16 MB | 29× faster |
| fit Poisson, n=10⁵ | 3.95 s / 989 MB | 0.18 s / 52 MB | 22× faster |
| gridsearch Poisson, n=10⁵ | 11.28 s / 995 MB | 0.58 s / 55 MB | 19× faster |
| fit logistic, n=10⁵ | 2.68 s / 988 MB | 0.15 s / 54 MB | 18× faster |
| gridsearch logistic, n=10⁵ | 11.06 s / 992 MB | 0.68 s / 56 MB | 16× faster |

The numbers above include the M9 acceleration series: the B-spline
basis evaluated as runs (order + 1 non-zeros per row, C kernels with a
NumPy fallback — ADR-002/003/006), the `Design` gateway that evaluates
the model matrix as runs and feeds the C gram kernel directly into
PIRLS (ADR-007/008), and the statistics taken from an R factor built
from that Gram instead of a QR of the n-row design (ADR-009). Fits and
gridsearches are now 16–24× faster than pyGAM at n=10⁵ with a ~20×
smaller memory peak; before the series (2026-12-20 measurement) the
same fork was 2–2.4× slower than pyGAM. Every step is pinned by
equivalence tests and a differential oracle against the pre-series
outputs: the predictions are the same, only faster. Some p-values,
standard errors and REML scores of confounded models did change, because
they were wrong (see the changelog). No fit of the table reaches the QR
fallback of the statistics pass.

### Benchmark tracking (CI)

Every merge to `main` measures the same scenarios against
`pygam==0.12.0` on the ubuntu runners and appends one row per scenario
and operation to [docs/benchmarks.csv](docs/benchmarks.csv) (best of 3,
`OPENBLAS_NUM_THREADS=1`). Runner ratios compare merges with each
other, not with the macOS/Accelerate table above.

<!-- benchmarks:start -->
Mean pyGAM/origam ratio per operation, measured on the ubuntu
runners at every merge to `main` (`docs/benchmarks.csv`, best of
3, `OPENBLAS_NUM_THREADS=1`): runner ratios compare merges with
each other, not with the macOS/Accelerate table above.

| merge | fit | gridsearch | predict | confidence_intervals |
|---|---|---|---|---|
<!-- benchmarks:end -->

**Why the rework was done at all.** Speed was not the original goal:
the statistics pass (macOS/Accelerate) blocked-QR accumulation segfaults
in upstream under repeated fits — the upstream test suite hard-crashed
at ~36% — and REML was silently wrong outside Gaussian + identity. The
rewrite fixed the correctness and stability problems first (2026-12-20
measurement: 2–2.4× slower than pyGAM), then the M9 acceleration series
recovered the speed without giving any of it back. The statistics-pass
row in the heritage table above is still the reason for the rework.

### What is a GAM?

Generalized Additive Models (GAMs) are smooth semi-parametric models of the form:

$$g\left(\mathbb{E}[y|X]\right)=\beta_0+f_1(X_1)+f_2(X_2)+\dots+f_p(X_p)$$

where $X = [X_1, X_2, ..., X_p]$ are independent variables, $y$ is the dependent variable, and $g$ is a link function that relates our predictor variables to the expected value of the dependent variable.

The feature functions $f_i$ are built using **penalized B-splines**, which allow us to **automatically model non-linear relationships** without having to manually try out many different transformations on each variable.

GAMs extend generalized linear models by allowing non-linear functions of features while maintaining additivity.

Since GAMs are additive, it is easy to examine the effect of each $X_i$ on $y$ individually while holding all other predictors constant.

As a result, GAMs are a class of very flexible and interpretable models, which also makes it easy to incorporate prior knowledge and control overfitting.

### The upstream library

- **[pyGAM](https://github.com/dswah/pyGAM)** — the upstream repository;
  the [release notes](https://github.com/dswah/pyGAM/releases) cover the
  shared lineage.
- **[Upstream documentation](https://pygam.readthedocs.io/en/latest/?badge=latest)**
  documents the API surface origam inherited; the
  [changelog](CHANGELOG.md) records where this fork diverges.

### Citing pyGAM

origam builds on pyGAM — please consider citing pyGAM if it has helped
you in your research or work:

Daniel Servén, & Charlie Brummitt. (2018, March 27). pyGAM: Generalized Additive Models in Python. Zenodo. [DOI: 10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723)

BibTex:
```
@misc{daniel\_serven\_2018_1208723,
  author       = {Daniel Servén and
                  Charlie Brummitt},
  title        = {pyGAM: Generalized Additive Models in Python},
  month        = mar,
  year         = 2018,
  doi          = {10.5281/zenodo.1208723},
  url          = {https://doi.org/10.5281/zenodo.1208723}
}
```

### References

1. pyGAM — the upstream library this fork builds on:
   Daniel Servén and Charlie Brummitt, 2018,
   pyGAM: Generalized Additive Models in Python
   https://github.com/dswah/pyGAM (DOI: 10.5281/zenodo.1208723)

2. Simon N. Wood, 2006
Generalized Additive Models: an introduction with R

3. Hastie, Tibshirani, Friedman
The Elements of Statistical Learning
https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf

4. James, Witten, Hastie, Tibshirani, and Taylor
An Introduction to Statistical Learning with Applications in Python
https://hastie.su.domains/ISLP/ISLP_website.pdf.download.html

5. Paul Eilers & Brian Marx, 1996
Flexible Smoothing with B-splines and Penalties
https://sites.stat.washington.edu/courses/stat527/s14/readings/EilersMarx_StatSci_1996.pdf

6. Kim Larsen, 2015
GAM: The Predictive Modeling Silver Bullet
http://multithreaded.stitchfix.com/assets/files/gam.pdf

7. Paul Eilers, Brian Marx, and Maria Durbán, 2015
Twenty years of P-splines
https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content

8. Keiding, Niels, 1991
Age-specific incidence and prevalence: a statistical perspective
https://academic.oup.com/jrsssa/article-abstract/154/3/371/7106499

9. Simon N. Wood & Matteo Fasiolo, 2017
A generalized Fellner-Schall method for smoothing parameter optimization
with application to Tweedie location, scale and shape models
Biometrics 73 — the smoothing-parameter update `fit_fs` implements

10. Giampiero Marra & Simon N. Wood, 2011
Practical variable selection for generalized additive models
Computational Statistics & Data Analysis 55 — the variable-selection
method `select_terms` implements

11. Leo Breiman, 1995
Better subset regression using the nonnegative garrote
Technometrics 37 — the original garrote `select_terms` follows

12. Simon N. Wood, 2011
Fast stable restricted maximum likelihood and marginal likelihood
estimation of semiparametric generalized linear models
Journal of the Royal Statistical Society, Series B 73(1), 3–36 — the
REML criterion behind origam's statistics (DOI: 10.1111/j.1467-9868.2010.00749.x)

</details>

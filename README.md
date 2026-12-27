# origam

<a href="https://github.com/DataExMachina/origam"><img src="docs/assets/logo.svg" width="250" align="right" /></a>

**Generalized Additive Models in Python.**

origam is a Python library for building flexible, interpretable statistical
models using Generalized Additive Models (GAMs).

It combines the flexibility of non-linear modeling with the interpretability
of additive models, providing an efficient implementation for regression,
classification, and statistical analysis.

origam is a fork of [pyGAM](https://github.com/dswah/pyGAM), carrying the
upstream library forward with a reworked solver, statistics, and API.
Version **1.0.0** — see the [changelog](CHANGELOG.md) for what this fork
changes and fixes.

[Documentation](https://dataexmachina.github.io/origam/) ·
[Examples](examples/) · [Contributing](CONTRIBUTING.md)

[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE) [![github-actions](https://img.shields.io/github/actions/workflow/status/DataExMachina/origam/ci.yml?logo=github)](https://github.com/DataExMachina/origam/actions/workflows/ci.yml)

---

## What is a Generalized Additive Model?

A Generalized Additive Model (GAM) is a statistical model that captures
potentially non-linear relationships between input features and an outcome,
while remaining interpretable.

Unlike traditional linear models, GAMs don't assume that each feature has a
linear effect. Instead, they learn smooth functions for individual features:

$$g(\mathbb{E}[Y \mid X]) = \beta_0 + f_1(X_1) + f_2(X_2) + \dots + f_p(X_p)$$

Where:

- $Y$ is the target variable.
- $X_1, \dots, X_p$ are the input features.
- $g$ is a link function relating the expected outcome to the predictors.
- $f_i$ are smooth functions describing the effect of each feature.

These functions are typically represented using penalized splines, allowing
the model to automatically capture non-linear relationships without
requiring manual feature transformations.

### How does it work?

Each feature contributes independently to the model through a learned
smooth function. Their contributions are added together and transformed
through a link function to produce the final prediction.

```mermaid
flowchart TD
    A["Input features"] --> B["Smooth function f₁(x₁)"]
    A --> C["Smooth function f₂(x₂)"]
    A --> D["Smooth function f₃(x₃)"]
    B --> E["Additive predictor"]
    C --> E
    D --> E
    E --> F["Link function"]
    F --> G["Prediction"]
```

### Why use GAMs?

- **Model non-linearity:** capture complex relationships without manually
  engineering transformations.
- **Stay interpretable:** understand how individual features influence
  predictions through their estimated effects.
- **Control complexity:** smoothing penalties help prevent overfitting.
- **Statistical flexibility:** support different response distributions and
  link functions.
- **Balance performance and transparency:** offer a practical middle ground
  between simple linear models and complex black-box models.

GAMs are particularly useful when predictive performance matters, but
understanding why a model makes a prediction is equally important.

## Why origam?

Key capabilities include:

- **Multiple model families:** Gaussian, logistic and Poisson models.
- **Smooth terms:** model non-linear relationships using penalized
  B-splines.
- **Factor terms:** handle categorical predictors.
- **Tensor interactions:** model interactions between multiple features
  with `te()` and `ti()`.
- **Offsets:** support standard GLM offset terms.
- **Statistical inference:** model statistics, confidence intervals and
  smoothing parameter estimation.
- **Scikit-learn compatibility:** integrate with `clone()`, `GridSearchCV`
  and sklearn workflows.
- **Efficient computation:** optimized numerical routines for fitting,
  prediction and statistical calculations.

## Quick start

Install origam from the repository (it is not published to PyPI):

```bash
pip install git+https://github.com/DataExMachina/origam.git
```

Fit your first GAM:

```python
import numpy as np
from origam import LinearGAM, s

# Generate sample data
rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100).reshape(-1, 1)
y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=100)

# Fit a Generalized Additive Model
gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

# Make predictions
X_new = np.linspace(0, 5, 200).reshape(-1, 1)
y_pred = gam.predict(X_new)
```

The model automatically learns a smooth non-linear relationship between the
input feature and the target. See
[`examples/basic_gam_regression.py`](examples/basic_gam_regression.py) for a
complete example.

## Examples

### Wage regression

Model the relationship between age, year and wages using smooth terms and
categorical predictors — ISLR's `Wage` survey (2003–2009), with `year` and
`age` as smooth terms and `education` as a factor term
([`examples/wage_gam.py`](examples/wage_gam.py)).

![Wage partial dependence](docs/figures/wage_pdep.png)

### Credit default prediction

Use a `LogisticGAM` to model default probabilities and understand the
contribution of individual features, with partial dependence in probability
units ([`examples/default_gam.py`](examples/default_gam.py)).

![Default probability partial dependence](docs/figures/default_pdep.png)

### Chicago pollution and mortality

Use a `PoissonGAM` to model daily mortality as a function of time,
temperature, PM10 and ozone concentrations — the classic NMMAPS data
([`examples/chicago_gam.py`](examples/chicago_gam.py)).

![Chicago partial dependence](docs/figures/chicago_pdep.png)

All examples are available in [`examples/`](examples/) and can be
regenerated with:

```bash
python examples/<name>.py
```

See the [documentation](https://dataexmachina.github.io/origam/) for
rendered examples and additional explanations.

## Performance

origam includes a redesigned numerical implementation, with a focus on both
statistical correctness and computational efficiency.

Benchmarks against pyGAM 0.12.0, measured 2026-12-25 (Python 3.13.7, NumPy
2.5.5, SciPy 1.16.3), show substantial improvements on the tested workloads.

| Scenario            |   pyGAM |  origam | Improvement |
| ------------------- | ------: | ------: | ----------: |
| Fit, n=10⁴          | 0.097 s | 0.018 s | 5.4× faster |
| Fit, n=10⁵          |  1.14 s | 0.049 s |  23× faster |
| GridSearch, n=10⁵   |  7.58 s |  0.31 s |  24× faster |
| Prediction, n=10⁵   |  0.23 s | 0.008 s |  29× faster |
| Fit Poisson, n=10⁵  |  3.95 s |  0.18 s |  22× faster |
| Fit Logistic, n=10⁵ |  2.68 s |  0.15 s |  18× faster |

Memory usage is also substantially reduced, with approximately 20× lower
peak memory on large fitting workloads.

Results depend on dataset size, model configuration, hardware and numerical
libraries. These figures should therefore be interpreted as measurements of
specific workloads, not universal performance guarantees.

Detailed methodology and additional measurements are in the benchmarks
section at the bottom of this page.

## Documentation

The [documentation site](https://dataexmachina.github.io/origam/) includes:

- Getting started guide
- Model and term reference
- Tutorials and examples
- API reference

## Contributing

Contributions are welcome!

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, testing
instructions and contribution guidelines.

---

<details>
<summary><strong>Project history, comparison with pyGAM, benchmarks and references</strong></summary>

## Project history

origam builds upon the work originally started by
[pyGAM](https://github.com/dswah/pyGAM).

The project evolved from the pyGAM codebase with a substantial redesign of
its numerical solver, statistical methods and API.

The goal was to address correctness and stability issues while providing a
more efficient implementation.

## origam vs pyGAM

origam 1.0.0 introduces several changes compared with pyGAM 0.12.0:

| Area                    | Improvements                                                                  |
| ----------------------- | ----------------------------------------------------------------------------- |
| Numerical stability     | Reworked QR accumulation to avoid repeated-fit crashes on macOS/Accelerate.   |
| Statistical correctness | Corrected REML applicability, offset-aware statistics and McFadden pseudo-R². |
| Tensor interactions     | Added `ti()` alongside `te()`, with identifiability constraints.              |
| Scikit-learn            | Fixed configuration preservation with `clone()` and `GridSearchCV`.           |
| Offsets                 | Added standard GLM offset support for fitting and prediction.                 |
| Serialization           | Introduced version-stamped NPZ archives instead of pickle-based persistence.  |

### Detailed benchmarks

Benchmarks measured on macOS on 2026-12-25, Python 3.13.7, NumPy 2.5.5 and
SciPy 1.16.3, using 8 features and 20 splines per feature (best-of-3 wall
time, tracemalloc peak):

| Scenario                    | pyGAM 0.12.0 | origam 1.0.0 | Speedup |
| --------------------------- | -----------: | -----------: | ------: |
| Fit, n=10⁴                  |      0.097 s |      0.018 s |    5.4× |
| GridSearch, n=10⁴           |       0.70 s |       0.12 s |    5.8× |
| Confidence intervals, n=10⁴ |      0.036 s |      0.003 s |     12× |
| Fit, n=10⁵                  |       1.14 s |      0.049 s |     23× |
| GridSearch, n=10⁵           |       7.58 s |       0.31 s |     24× |
| Confidence intervals, n=10⁵ |       0.57 s |      0.023 s |     25× |
| Predict, n=10⁵              |       0.23 s |      0.008 s |     29× |
| Fit Poisson, n=10⁵          |       3.95 s |       0.18 s |     22× |
| GridSearch Poisson, n=10⁵   |      11.28 s |       0.58 s |     19× |
| Fit Logistic, n=10⁵         |       2.68 s |       0.15 s |     18× |
| GridSearch Logistic, n=10⁵  |      11.06 s |       0.68 s |     16× |

Peak memory on the n=10⁵ fits: 49–56 MB for origam versus 988–995 MB for
pyGAM.

Reproduce the origam benchmarks with `benchmarks/bench.py`. The pyGAM
comparison uses the equivalent scenarios in a separate environment with
`pygam==0.12.0` and `OPENBLAS_NUM_THREADS=1`.

The implementation uses optimized B-spline evaluation, a dedicated design
matrix representation and more efficient statistical calculations. Results
are validated against equivalence tests and differential comparisons.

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

## Acknowledgments

origam builds on the original work of Daniel Servén and Charlie Brummitt.

If you use origam in research or scientific work, please consider citing
the original pyGAM publication:

Daniel Servén & Charlie Brummitt (2018). *pyGAM: Generalized Additive
Models in Python*. Zenodo.

[DOI: 10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723)

```bibtex
@misc{daniel_serven_2018_1208723,
  author = {Daniel Servén and Charlie Brummitt},
  title = {pyGAM: Generalized Additive Models in Python},
  year = {2018},
  doi = {10.5281/zenodo.1208723}
}
```

## References

1. Simon N. Wood (2006). *Generalized Additive Models: An Introduction with
   R*.
2. Hastie, Tibshirani & Friedman. *The Elements of Statistical Learning*.
3. James, Witten, Hastie, Tibshirani & Taylor. *An Introduction to
   Statistical Learning with Applications in Python*.
4. Eilers & Marx (1996). *Flexible Smoothing with B-splines and Penalties*.
5. Larsen (2015). *GAM: The Predictive Modeling Silver Bullet*.
6. Eilers, Marx & Durbán (2015). *Twenty Years of P-splines*.
7. Wood & Fasiolo (2017). *A Generalized Fellner-Schall Method for
   Smoothing Parameter Optimization* — the smoothing-parameter update
   `fit_fs` implements.
8. Marra & Wood (2011). *Practical Variable Selection for Generalized
   Additive Models* — the variable-selection method `select_terms`
   implements.
9. Wood (2011). *Fast Stable Restricted Maximum Likelihood and Marginal
   Likelihood Estimation of Semiparametric Generalized Linear Models* —
   the REML criterion behind origam's statistics.

</details>

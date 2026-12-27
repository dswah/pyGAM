# Changelog

All notable changes in this fork relative to upstream pyGAM 0.12.0.
Released as **1.0.0**: the codebase has been reworked end-to-end
(solver, statistics, API), verified by regression tests and oracle
fixtures.

## [Unreleased]

### Fixed

- **p-values** of a term are now right when two other terms are confounded
  with each other (`s(0) + l(0) + s(1)`): a pseudo-inverse let rounding
  decide the rank. 6 of 289 random test models were wrong by more than 0.01,
  the worst with 1e-16 instead of 0.93.
- **`ti()` terms** keep one basis for a given dataset, whatever `lam` is.
  `gridsearch` fitted the coefficients on one basis and predicted with
  another as soon as LAPACK changed the sign of an eigenvector (seen on
  macOS Accelerate), and `sample` read its bootstrap refits the same way.
  `save` now stores the basis, so a model loads the same on another machine.
- **`gridsearch(constraints=[...])`** no longer drops the constrained
  candidates without a warning, and a refit after
  `set_params(constraints=...)` no longer raises `ValueError`.
- The minimum versions are now **SciPy 1.15** and NumPy 1.23.5. SciPy 1.11
  was accepted but could not fit any model, and 1.12 to 1.14 failed on some.
- **Standard errors** are now `0.0` instead of `NaN` when an exactly
  confounded coefficient's variance rounds to a negative value (about one
  fit in two of `s(0) + l(0)` at λ ≥ 10 on the reference host).
- **REML** returns `inf` systematically for singular or near-singular
  penalized information (condition number above 1e13), where it previously
  returned a finite but row-order-dependent number; and it no longer
  depends on the order of the rows.

### Added

- `summary(format="markdown")` and `summary(format="html")` return the
  summary as a document; `"text"` stays the default.

### Changed

- `gridsearch` computes the full statistics of the winner only, and
  `fit_fs`, `TGAM`, `ZeroInflatedPoissonGAM` and `fit_quantile` evaluate the
  basis once for all their refits. With `n_jobs`, every candidate now starts
  from the coefficients of the first one.
- **Breaking**: fit-time callbacks no longer receive the dense model
  matrix in `vars()`: the names `mm`, `N_sparse` and `A` are gone from
  the normal path — the fit evaluates the model matrix as runs through
  the `Design` gateway and never materializes it (the error-path fallback
  rung still builds a dense `mm` locally). A callback reading them must
  switch to `design.gram(...)` / `design.dot(...)` (the model matrix is
  still available via `lpmatrix` for prediction-side needs).
- The documentation build is now **warning-budget-gated**: the numpydoc
  corrections across `terms`, `origam`, `distributions` and `callbacks`
  (the empty/`None` parameter sections, the stale `**kwargs` name in
  `gridsearch`, the 2-space continuations, the mis-documented parameter
  lists) took the content warnings to zero; the remaining 147 are
  nbconvert-template divs emitted while converting the quick-start
  notebook (an upstream artifact), and the CI fails on any new warning.
- **Breaking**: the distribution and the import name are now
  **`origam`** (they were `pygam` — upstream's own name, so installing
  the fork shadowed upstream's PyPI distribution). `import origam`
  replaces `import pygam`; no `pygam` alias is kept. References to the
  upstream pyGAM project are unchanged.
- The documentation stack is now **mkdocs-material** (replacing
  Sphinx): a fresh home, a usage guide, an examples page, and the API
  reference rendered from the numpydoc docstrings by mkdocstrings; the
  quick-start notebook renders via mkdocs-jupyter; the site deploys to
  GitHub Pages on push to `main`. The examples are rebuilt from the bundled
  datasets (wage, credit default, Chicago pollution-mortality)
  with matplotlib graphs; all previous-package images, the gen_imgs
  generator and its tests are removed. The tour notebook is retired:
  its maths and references moved to the home page, its
  term/constraint/custom-model recipes to the usage guide, and its
  family walk-throughs are superseded by the worked examples.
- The dataset docstrings now state the verified column codings (the
  `default` label coding was documented backwards: 1 = defaulted).
- The supported Python range is now `>=3.11,<3.16` (Python 3.10
  reached EOL in October 2026). 3.15 is supported on scipy
  `>=1.17,<1.19` via a python-version marker split; 3.11–3.14 stay on
  the tested scipy 1.16.x.
- The README gained an origam-vs-pyGAM comparison: a feature table
  (solver, statistics, terms, the sklearn contract, offsets, save/load)
  and a measured performance table (upstream 0.12.0 vs origam 1.0.0 on
  identical workloads — after the M9 acceleration series, fits and
  gridsearches run 16–24× faster with a ~20× smaller peak memory, after
  launching 2–2.4× slower at the rewrite's first release; crash-free
  statistics throughout); pyGAM moved to
  reference 1. The README gained a quick start; the changelog's issue
  references now link to the
  upstream repository (`[dswah/pyGAM#NNN](https://github.com/dswah/pyGAM/issues/NNN)`); a GitHub Pages workflow
  builds and deploys the documentation site on push to `main`; the
  documentation index states the fork and the repository install.
- The README now documents the fork: the origam logo, installation from
  the repository (the package still installs and imports as `origam`),
  the upstream pyGAM attribution and links, and the stale upstream-only
  content removed; the documentation site uses the new logo; two unreferenced
  images removed.

### Fixed

- **Fit statistics were offset-blind**: with `fit(..., offset=...)`,
  GCV/UBRE scored the offset-free linear predictor, and the pseudo-R²
  null model ignored the offset, crediting its explanatory power to
  the smooths. GCV/UBRE now use the
  offset-inclusive linear predictor, the null model is the
  intercept-only fit *with* the offset, `McFadden` is now the actual
  McFadden definition (`1 - full/null`; it previously reported
  `full/null`), and the offset is no longer silently cast to float32
  at the fit boundary. Refs [dswah/pyGAM#351](https://github.com/dswah/pyGAM/issues/351).
- **`clone()` silently reverted the distribution parameter of the
  parametric GAMs**: `TGAM.df`, `TweedieGAM.power`,
  `QuantileGAM.quantile` and `NegativeBinomialGAM.alpha` were consumed
  into the distribution object at construction and excluded from
  `get_params`, so `sklearn.base.clone` — and `cross_val_score`, which
  clones per fold — rebuilt the model with the default. The parameter
  is now a live `get_params`/`set_params` view over the distribution:
  clone round-trips it (configured or tampered), the top-level
  `set_params(df=…)` spelling routes into the distribution with the
  same semantics as the nested `distribution__df=…` route, and
  existing archives keep loading. Refs [dswah/pyGAM#478](https://github.com/dswah/pyGAM/issues/478),
  [dswah/pyGAM#340](https://github.com/dswah/pyGAM/issues/340).

## [1.0.0]

### Fixed

- **macOS/Accelerate crash in the statistics pass**: the blocked-QR
  accumulation triggered a layout-sensitive heap corruption under
  repeated fits (gridsearch); one QR per fit removes it
  deterministically. The test suite went from a hard crash at ~36% to
  fully green.
- **REML statistic** was a silently wrong number outside the Gaussian
  + identity-link case; it is now gated to `None` there (and the
  gate is exact — `NormalDist` only, by class).
- **By-terms rendered as flat zero on generated grids**:
  `generate_X_grid` / `partial_dependence` now set the by column to
  its unit-rendering value (1.0 for a numeric by, the sub-term's own
  level code for a factor-by sub-term) — `te(..., by=...)` and
  factor-by terms were blind on generated grids.
- gridsearch applied the exposure twice ([dswah/pyGAM#600](https://github.com/dswah/pyGAM/issues/600)).
- UBRE score bitwise-not drift ([dswah/pyGAM#592](https://github.com/dswah/pyGAM/issues/592)); overflow-safe LogitLink
  ([dswah/pyGAM#534](https://github.com/dswah/pyGAM/issues/534), [dswah/pyGAM#367](https://github.com/dswah/pyGAM/issues/367)).
- `NormalDist.log_pdf` weights scaling ([dswah/pyGAM#457](https://github.com/dswah/pyGAM/issues/457)); InvGauss log_pdf
  parameter mapping ([dswah/pyGAM#536](https://github.com/dswah/pyGAM/issues/536)) and `sample` with `scale=None` ([dswah/pyGAM#505](https://github.com/dswah/pyGAM/issues/505)).
- Per-family response-domain validation for zero-valued responses
  ([dswah/pyGAM#597](https://github.com/dswah/pyGAM/issues/597)); read-only array inputs no longer mutated ([dswah/pyGAM#337](https://github.com/dswah/pyGAM/issues/337)).
- `get_params`/`set_params` contracts: no state mutation, no live
  dicts returned, nested parameters honored ([dswah/pyGAM#521](https://github.com/dswah/pyGAM/issues/521), [dswah/pyGAM#522](https://github.com/dswah/pyGAM/issues/522), [dswah/pyGAM#496](https://github.com/dswah/pyGAM/issues/496), [dswah/pyGAM#580](https://github.com/dswah/pyGAM/issues/580)).
- Callback validation flags ([dswah/pyGAM#596](https://github.com/dswah/pyGAM/issues/596), [dswah/pyGAM#573](https://github.com/dswah/pyGAM/issues/573)); EDoF display for
  overparameterized models ([dswah/pyGAM#545](https://github.com/dswah/pyGAM/issues/545), [dswah/pyGAM#535](https://github.com/dswah/pyGAM/issues/535), [dswah/pyGAM#303](https://github.com/dswah/pyGAM/issues/303), [dswah/pyGAM#298](https://github.com/dswah/pyGAM/issues/298)).
- `LogisticGAM.sample` output shape ([dswah/pyGAM#257](https://github.com/dswah/pyGAM/issues/257)); `partial_dependence` with
  categorical label sets not containing 0 ([dswah/pyGAM#285](https://github.com/dswah/pyGAM/issues/285), [dswah/pyGAM#301](https://github.com/dswah/pyGAM/issues/301)).
- `eval()` removed from parameter validation — replaced with explicit
  type/consistency checks (security hardening).
- Datasets included in built artifacts ([dswah/pyGAM#423](https://github.com/dswah/pyGAM/issues/423)).
- `terms='auto'` value comparison with non-interned strings ([dswah/pyGAM#290](https://github.com/dswah/pyGAM/issues/290),
  regression-gated).

### Added

- **Pickle-free persistence**: `save()`/`load()` as `npz` archives with
  a plain-JSON metadata block (the producing version, class, params,
  terms, statistics); loads with `np.load(..., allow_pickle=False)`
  ([dswah/pyGAM#491](https://github.com/dswah/pyGAM/issues/491), [dswah/pyGAM#344](https://github.com/dswah/pyGAM/issues/344)).
- **scikit-learn compatibility**: `clone()`, sklearn tags,
  `predict_proba` shape contract, `TransformedTargetRegressor`
  support, persistence round-trips ([dswah/pyGAM#482](https://github.com/dswah/pyGAM/issues/482), [dswah/pyGAM#477](https://github.com/dswah/pyGAM/issues/477), [dswah/pyGAM#478](https://github.com/dswah/pyGAM/issues/478), [dswah/pyGAM#479](https://github.com/dswah/pyGAM/issues/479), [dswah/pyGAM#481](https://github.com/dswah/pyGAM/issues/481),
  [dswah/pyGAM#491](https://github.com/dswah/pyGAM/issues/491)).
- **scipy.sparse X support** end-to-end (fit, predict, gridsearch;
  [dswah/pyGAM#279](https://github.com/dswah/pyGAM/issues/279)).
- **Sparse normal-equations PIRLS core** with a solve ladder and
  equivalence gates against the legacy QR path — the fit's working
  set drops from O(n·m) dense to sparse for the supported patterns;
  the post-fit statistics run one QR on the (densified) weighted
  design, with the memory trade-off documented.
- **Statistical features** (each validated against the paper it
  implements, with mgcv used strictly as a black-box oracle):
  - per-term p-values on the estimable subspace, with a null
    calibration harness ([dswah/pyGAM#589](https://github.com/dswah/pyGAM/issues/589), [dswah/pyGAM#553](https://github.com/dswah/pyGAM/issues/553), [dswah/pyGAM#163](https://github.com/dswah/pyGAM/issues/163));
  - sum-to-zero identifiability constraints by construction ([dswah/pyGAM#530](https://github.com/dswah/pyGAM/issues/530));
  - automatic per-term smoothing via the generalized
    Fellner-Schall update (`fit_fs`, Wood & Fasiolo 2017) and the
    Wood 2011 REML criterion;
  - factor `by=` variables and by-term handling ([dswah/pyGAM#305](https://github.com/dswah/pyGAM/issues/305), [dswah/pyGAM#289](https://github.com/dswah/pyGAM/issues/289));
  - `lpmatrix(X)` for building design matrices outside the model;
  - prediction intervals alongside confidence intervals;
  - NegativeBinomial, Student-t, Tweedie ([dswah/pyGAM#314](https://github.com/dswah/pyGAM/issues/314)) and zero-inflated
    Poisson families;
  - random-effect terms (`f()` ≡ mgcv `bs='re'`);
  - a bam-style chunk-accumulated fit for n ≫ m ([dswah/pyGAM#304](https://github.com/dswah/pyGAM/issues/304), [dswah/pyGAM#187](https://github.com/dswah/pyGAM/issues/187));
  - quantile regression (`QuantileGAM`, asymmetric-Laplace IWLS);
  - term selection via the non-negative garrote
    (`select_terms`, Marra & Wood 2011);
  - `ti(...)` — the pure tensor-product interaction (mgcv's `ti`):
    the tensor of the marginal penalty range spaces with the
    main-effect directions excluded, so
    `s(x1) + s(x2) + ti(x1, x2)` identifies its components
    separately ([dswah/pyGAM#307](https://github.com/dswah/pyGAM/issues/307));
  - the GLM offset on `fit`/`predict` ([dswah/pyGAM#351](https://github.com/dswah/pyGAM/issues/351)), value-sign constraints
    `positive_only`/`negative_only` ([dswah/pyGAM#368](https://github.com/dswah/pyGAM/issues/368)), partial-dependence
    `exposure`/`probability` options ([dswah/pyGAM#493](https://github.com/dswah/pyGAM/issues/493), [dswah/pyGAM#323](https://github.com/dswah/pyGAM/issues/323), [dswah/pyGAM#426](https://github.com/dswah/pyGAM/issues/426)).
- **Small API**: `sample(random_state=...)` for reproducible posterior
  draws with the global RNG state restored ([dswah/pyGAM#255](https://github.com/dswah/pyGAM/issues/255)); a filterable
  `UserWarning` for non-convergence instead of a bare print ([dswah/pyGAM#270](https://github.com/dswah/pyGAM/issues/270));
  `summary(file=..., return_dict=...)` for table export and
  machine-readable statistics ([dswah/pyGAM#316](https://github.com/dswah/pyGAM/issues/316), [dswah/pyGAM#315](https://github.com/dswah/pyGAM/issues/315)).
- **Docs & DX**: corrected references and formulas, new-tab source
  links in the built docs, a cleaned Quick Start notebook, an
  end-to-end example (`examples/basic_gam_regression.py`),
  `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md` ([dswah/pyGAM#262](https://github.com/dswah/pyGAM/issues/262), [dswah/pyGAM#212](https://github.com/dswah/pyGAM/issues/212), [dswah/pyGAM#551](https://github.com/dswah/pyGAM/issues/551),
  [dswah/pyGAM#552](https://github.com/dswah/pyGAM/issues/552), [dswah/pyGAM#541](https://github.com/dswah/pyGAM/issues/541), [dswah/pyGAM#240](https://github.com/dswah/pyGAM/issues/240), [dswah/pyGAM#434](https://github.com/dswah/pyGAM/issues/434)), and a pinned dependency lockfile
  (`uv.lock`).

### Testing

- The suite stands at 446 passed / 1 skipped, split into a fast
  subset and memory-heavy files run individually; a golden-file
  harness pins solver behavior; statistical features carry
  property/oracle gates (null calibration, mgcv fixtures, review
  reproductions).

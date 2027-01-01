# Contributing to pyGAM

Thanks for your interest in contributing to pyGAM.

The latest project documentation is available at https://pygam.readthedocs.io/en/latest/?badge=latest. There are many ways to contribute, including improving code, documentation, tests, examples, and triaging or reporting issues. If you find a typo or have an idea for an improvement, please open an issue or submit a pull request.

## Quick links

- [Documentation](https://pygam.readthedocs.io/en/latest/?badge=latest)
- [Issue tracker](https://github.com/dswah/pyGAM/issues)
- [Source code](https://github.com/dswah/pyGAM)
- [Contributing code and documentation](#development-setup)

## Ways to contribute

You can help pyGAM in many ways, including:

- Working on a [known bug](https://github.com/dswah/pyGAM/labels/bug)
- Trying out pyGAM and reporting bugs or what was difficult
- Improving the documentation or examples
- Adding new [distributions](https://github.com/dswah/pyGAM/blob/main/pygam/distributions.py) or [link functions](https://github.com/dswah/pyGAM/blob/main/pygam/links.py)
- Picking up ideas from the [issue tracker](https://github.com/dswah/pyGAM/issues)

## Development setup

1. Fork the repository on GitHub and clone your fork.
2. Create a new branch for your changes.
3. Install pyGAM in editable mode with development dependencies (in a dedicated Python environment):

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

## Testing and checks

Run the test suite from the repository root:

```bash
pytest -s
```

You can also run tests with coverage (as CI does):

```bash
pytest --cov=pygam
```

This repository uses pre-commit hooks for formatting/linting/basic checks. To run them locally:

```bash
pre-commit install
pre-commit run --all-files
```

If your change affects the example notebooks, you can run the notebook script used in CI:

```bash
bash build_tools/run_examples.sh
```

## Submitting a pull request

- Keep changes focused and small when possible.
- Add or update tests and documentation when relevant.
- Make sure tests and checks pass locally.
- Open a pull request against the `main` branch of [dswah/pyGAM](https://github.com/dswah/pyGAM).

## Reporting issues

To report a bug or request a feature, please use the [GitHub issue tracker](https://github.com/dswah/pyGAM/issues).

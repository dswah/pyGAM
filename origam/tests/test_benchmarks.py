"""Benchmark harness contract tests (M3-00, #99, #471).

The harness is dev tooling under benchmarks/; these tests pin its
structure so later M3 tasks can rely on its output shape.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

import bench  # noqa: E402
import differential  # noqa: E402


def test_quick_run_returns_required_structure():
    results = bench.run(quick=True)
    assert set(results) == set(bench.SCENARIOS)
    for scenario in results.values():
        assert set(scenario) == set(bench.OPS)
        for measurement in scenario.values():
            assert isinstance(measurement["time_s"], float)
            assert measurement["time_s"] > 0
            assert isinstance(measurement["peak_mem_mb"], float)
            assert measurement["peak_mem_mb"] > 0


def _npz(path, reml):
    np.savez(
        path,
        **{
            "1/family": np.array("linear"),
            "1/terms": np.array("s(0)"),
            "1/REML": np.asarray(reml, dtype=float),
        },
    )


def test_compare_does_not_bless_outputs_because_the_reference_has_nans(tmp_path):
    """A drift in the jointly-finite entries must fail even when the
    reference also carries NaNs there (the REML None sentinel makes
    reference NaNs common): 'the reference had NaN' fixes the filled
    positions, never the rest of the output."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.nan, 1.0])
    _npz(new, [5.0, 2.0])  # position 0 filled, position 1 drifted past 1e-6
    assert differential.compare(str(ref), str(new)) is True


def test_compare_fails_when_the_new_code_fills_a_nan(tmp_path, capsys):
    """NaN -> finite is a change like another: a wanted one goes with a new
    reference, an unwanted one must not end in exit code 0."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.nan, 1.0])
    _npz(new, [5.0, 1.0])
    assert differential.compare(str(ref), str(new)) is True
    assert "1 NaN->finite" in capsys.readouterr().out


def test_compare_fails_when_an_infinity_is_cleared(tmp_path, capsys):
    """inf -> finite is what a REML without its singularity check looks like:
    it was listed as fixed, with exit code 0."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.inf, 1.0])
    _npz(new, [5.0, 1.0])
    assert differential.compare(str(ref), str(new)) is True
    assert "1 inf->finite" in capsys.readouterr().out


def test_compare_accepts_the_same_non_finite_values(tmp_path):
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.nan, np.inf, 1.0])
    _npz(new, [np.nan, np.inf, 1.0])
    assert differential.compare(str(ref), str(new)) is False


def test_compare_reports_an_unknown_output_without_raising(tmp_path, capsys):
    """An output with no tolerance entry is reported as a failure with
    its name - never a TypeError from judging against a None
    tolerance."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    np.savez(ref, **{"1/mystery": np.asarray([1.0])})
    np.savez(new, **{"1/mystery": np.asarray([2.0])})
    assert differential.compare(str(ref), str(new)) is True
    assert "1/mystery" in capsys.readouterr().out


def test_compare_fails_on_inf_to_nan_and_sign_flips(tmp_path, capsys):
    """The remaining non-finite state changes: inf -> NaN and an inf sign
    flip."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.inf, -np.inf])
    _npz(new, [np.nan, np.inf])
    assert differential.compare(str(ref), str(new)) is True
    out = capsys.readouterr().out
    assert "1 inf->NaN" in out
    assert "1 inf->inf sign flip" in out

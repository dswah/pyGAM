"""Benchmark harness contract tests (M3-00, #99, #471).

The harness is dev tooling under benchmarks/; these tests pin its
structure so later M3 tasks can rely on its output shape.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_bench_exposes_the_shared_measurement_constants():
    """The pyGAM mirror reads these: one source for the methodology
    numbers, so the two harnesses cannot drift apart."""
    import bench

    assert bench.QUICK_N == 600
    assert bench.LAM_GRID.shape == (7,)
    assert bench.LAM_GRID_QUICK.shape == (2,)


def test_bench_pygam_mirrors_the_origam_scenarios():
    """The pyGAM mirror derives its scenario table from bench.py: same
    names, same sizes, one kind per model class - the two harnesses
    cannot drift apart, and pygam is not needed to pin that."""
    import bench
    import bench_pygam

    assert bench_pygam.OPS is bench.OPS
    assert list(bench_pygam.SCENARIOS) == list(bench.SCENARIOS)
    from compare_pygam import OPS as tracking_ops

    assert tracking_ops == tuple(bench.OPS)  # the README columns follow bench
    for name, cfg in bench.SCENARIOS.items():
        mine = bench_pygam.SCENARIOS[name]
        assert mine["n"] == cfg["n"]
        model = cfg.get("model")
        kind = (
            "poisson"
            if model is bench.PoissonGAM
            else "logistic"
            if model is bench.LogisticGAM
            else "linear"
        )
        assert mine["kind"] == kind
        assert "model" not in mine


def test_benchmark_tracking_csv(tmp_path):
    """One row per scenario x op per merge: date, commit, both sides and
    the ratios pygam/origam - appended at every merge to
    docs/benchmarks.csv."""
    from compare_pygam import write_csv

    pygam = {
        "linear_8x20_n1e4": {
            "fit": {"time_s": 2.0, "peak_mem_mb": 120.0},
            "predict": {"time_s": 0.4, "peak_mem_mb": 10.0},
        },
        "poisson_8x20_n1e5": {
            "fit": {"time_s": 3.0, "peak_mem_mb": 200.0},
            "predict": {"time_s": 0.6, "peak_mem_mb": 20.0},
        },
    }
    origam = {
        "linear_8x20_n1e4": {
            "fit": {"time_s": 0.5, "peak_mem_mb": 40.0},
            "predict": {"time_s": 0.2, "peak_mem_mb": 8.0},
        },
        "poisson_8x20_n1e5": {
            "fit": {"time_s": 1.5, "peak_mem_mb": 80.0},
            "predict": {"time_s": 0.1, "peak_mem_mb": 6.0},
        },
    }
    out = tmp_path / "benchmarks.csv"
    write_csv(out, "2026-12-27", "9306469", pygam, origam)
    assert out.read_text() == (
        "date,commit,scenario,op,pygam_time_s,origam_time_s,ratio_time,"
        "pygam_mem_mb,origam_mem_mb,ratio_mem\n"
        "2026-12-27,9306469,linear_8x20_n1e4,fit,2.0,0.5,4,120.0,40.0,3\n"
        "2026-12-27,9306469,linear_8x20_n1e4,predict,0.4,0.2,2,10.0,8.0,1.25\n"
        "2026-12-27,9306469,poisson_8x20_n1e5,fit,3.0,1.5,2,200.0,80.0,2.5\n"
        "2026-12-27,9306469,poisson_8x20_n1e5,predict,0.6,0.1,6,20.0,6.0,"
        "3.333\n"
    )


def test_benchmark_tracking_csv_rejects_mismatched_sides(tmp_path):
    """A scenario measured on one side only would silently bias every
    ratio - refused."""
    from compare_pygam import write_csv

    one = {"linear_8x20_n1e4": {"fit": {"time_s": 1.0, "peak_mem_mb": 1.0}}}
    other = {"poisson_8x20_n1e5": {"fit": {"time_s": 1.0, "peak_mem_mb": 1.0}}}
    with pytest.raises(ValueError, match="scenario"):
        write_csv(tmp_path / "benchmarks.csv", "2026-12-27", "9306469", one, other)


def test_benchmark_csv_appends_one_group_per_merge(tmp_path):
    """The tracking CSV keeps every merge's rows: the second merge is
    appended below the first, header written once."""
    from compare_pygam import append_csv, write_csv

    one = {"linear_8x20_n1e4": {"fit": {"time_s": 2.0, "peak_mem_mb": 120.0}}}
    two = {"linear_8x20_n1e4": {"fit": {"time_s": 1.9, "peak_mem_mb": 118.0}}}
    origam = {"linear_8x20_n1e4": {"fit": {"time_s": 0.5, "peak_mem_mb": 40.0}}}
    out = tmp_path / "benchmarks.csv"
    write_csv(out, "2026-12-27", "9306469", one, origam)
    append_csv(out, "2026-12-28", "486740e", two, origam)
    assert out.read_text() == (
        "date,commit,scenario,op,pygam_time_s,origam_time_s,ratio_time,"
        "pygam_mem_mb,origam_mem_mb,ratio_mem\n"
        "2026-12-27,9306469,linear_8x20_n1e4,fit,2.0,0.5,4,120.0,40.0,3\n"
        "2026-12-28,486740e,linear_8x20_n1e4,fit,1.9,0.5,3.8,118.0,40.0,2.95\n"
    )


def test_benchmark_readme_block():
    """The README exposes the last merges as mean ratios per operation,
    inside a delimited block the bot owns and regenerates."""
    from compare_pygam import readme_block

    block = readme_block(
        [
            (
                "2026-12-27 9306469",
                {
                    "fit": 14.2,
                    "gridsearch": 9.8,
                    "predict": 3.1,
                    "confidence_intervals": 2.9,
                },
            ),
            (
                "2026-12-26 874765f",
                {
                    "fit": 13.9,
                    "gridsearch": 10.1,
                    "predict": 3.0,
                    "confidence_intervals": 3.0,
                },
            ),
        ]
    )
    assert block.startswith("<!-- benchmarks:start -->\n")
    assert block.endswith("<!-- benchmarks:end -->")
    assert "| merge | fit | gridsearch | predict | confidence_intervals |" in block
    assert "| 2026-12-27 9306469 | 14.2 | 9.8 | 3.1 | 2.9 |" in block
    assert "ubuntu" in block  # the caveat: runner ratios, not the macOS table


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

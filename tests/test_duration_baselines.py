"""Duration-only baselines (Section 2.6.1)."""

import numpy as np
import pytest

from lasana_osat.duration_baselines import fit_ols, fit_spline, run_task


def test_ols_recovers_exact_line():
    x = np.array([100.0, 200.0, 300.0, 400.0])
    y = 2.0 - 0.01 * x
    predict, info = fit_ols(x, y, x[:2], y[:2])
    assert info["intercept"] == pytest.approx(2.0)
    assert info["slope_per_second"] == pytest.approx(-0.01)
    assert predict(np.array([500.0]))[0] == pytest.approx(-3.0)


def test_spline_fits_on_train_and_selects_on_validation():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(60, 600, 80))
    y = np.sin(x / 100.0) + rng.normal(0, 0.05, x.size)
    xv = rng.uniform(60, 600, 20)
    yv = np.sin(xv / 100.0)
    _, info = fit_spline(x, y, xv, yv)
    candidates = info["validation_candidates"]
    assert len(candidates) == 6
    assert sum(c["selected"] for c in candidates) == 1
    best = max(c["val_ccc"] for c in candidates)
    chosen = next(c for c in candidates if c["selected"])
    assert chosen["val_ccc"] == best
    assert info["refit_train_plus_validation"] is False


def test_spline_tie_keeps_fewer_knots_then_smaller_alpha():
    # A perfectly linear relation: every candidate reaches the same validation
    # CCC within rounding, so the first (3 knots, alpha 0.1) should win ties.
    x = np.linspace(60, 600, 50)
    y = 0.01 * x
    _, info = fit_spline(x, y, x[::5], y[::5])
    first = info["validation_candidates"][0]
    assert (first["n_knots"], first["alpha"]) == (3, 0.1)


@pytest.mark.lasana
@pytest.mark.parametrize(
    "method,task,test_ccc",
    [
        ("ols", "BalloonResection", 0.3755),   # paper: 0.37 for OLS
        ("ols", "SutureAndKnot", 0.9517),
        ("spline", "PegTransfer", 0.7951),
    ],
)
def test_real_lasana_results_reproduce(lasana_root, tmp_path, method, task, test_ccc):
    summary = run_task(method, lasana_root, task, tmp_path)
    assert summary["test_ccc"] == pytest.approx(test_ccc, abs=1e-4)

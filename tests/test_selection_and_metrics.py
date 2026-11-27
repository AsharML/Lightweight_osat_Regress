"""Checkpoint-selection rule (Section 2.7) and evaluation metrics."""

import numpy as np
import pytest

from lasana_osat.core import compute_metrics, lin_ccc
from lasana_osat.trainer import smoothed_selection_value


def test_first_value_initializes_tracking():
    assert smoothed_selection_value(None, 0.42, 0.5) == 0.42


def test_half_smoothing_averages_previous_and_current():
    assert smoothed_selection_value(0.2, 0.6, 0.5) == pytest.approx(0.4)


def test_zero_smoothing_is_unsmoothed():
    assert smoothed_selection_value(0.9, 0.1, 0.0) == 0.1


def test_selection_sequence_matches_log():
    # Values from the Balloon Resection fixed-count Direct log (seed 139):
    # val CCC 0.173, 0.667, 0.704 -> tracked 0.173, 0.420, 0.562.
    tracked = None
    out = []
    for value in (0.173, 0.667, 0.704):
        tracked = smoothed_selection_value(tracked, value, 0.5)
        out.append(round(tracked, 3))
    assert out == [0.173, 0.42, 0.562]


def test_ccc_perfect_and_shifted():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert lin_ccc(y, y) == pytest.approx(1.0)
    # A constant offset keeps Pearson at 1 but lowers CCC.
    assert lin_ccc(y, y + 1.0) < 1.0
    metrics = compute_metrics(y, y + 1.0)
    assert metrics["pearson"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(1.0)


def test_ccc_known_value():
    y = np.array([0.0, 1.0, 2.0])
    p = np.array([0.0, 2.0, 4.0])
    # cov = 4/3, var_y = 2/3, var_p = 8/3, mean diff = 1 -> 2*(4/3)/(2/3+8/3+1)
    assert lin_ccc(y, p) == pytest.approx((8 / 3) / (13 / 3))

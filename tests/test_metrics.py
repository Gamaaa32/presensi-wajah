"""FAR / FRR / EER on synthetic scores small enough to check by hand."""

import math

import numpy as np
import pytest

from app.metrics import (
    classification,
    confusion_matrix,
    equal_error_rate,
    lowest_far_index,
    rates_at,
    sweep,
    threshold_grid,
)

INF = float("inf")

# 5 known probes (the one at 0.25 is nearest to the WRONG member) and 4 unknown probes
KNOWN = [0.10, 0.20, 0.25, 0.40, 0.60]
CORRECT = [True, True, False, True, True]
UNKNOWN = [0.30, 0.50, 0.70, 0.90]


# ---- threshold grid ---------------------------------------------------------------------------

def test_grid_is_0_to_1_in_steps_of_0_01():
    grid = threshold_grid()
    assert len(grid) == 101 and grid[0] == 0.0 and grid[-1] == 1.0
    assert grid[30] == 0.30 and grid[29] == 0.29 and grid[57] == 0.57  # exact, no 0.30000000000000004


# ---- rates at one threshold -------------------------------------------------------------------

def test_rates_by_hand():
    r = rates_at(0.45, KNOWN, CORRECT, UNKNOWN)
    # known below 0.45: 0.10 0.20 0.40 (right) and 0.25 (wrong); rejected: 0.60. unknown below: 0.30
    assert (r.correct, r.wrong_id, r.fr, r.fa) == (3, 1, 1, 1)
    assert r.frr == 1 / 5 and r.far == 1 / 4  # each divided by its own number of probes


def test_every_known_probe_is_counted_exactly_once():
    for t in threshold_grid():
        r = rates_at(t, KNOWN, CORRECT, UNKNOWN)
        assert r.correct + r.wrong_id + r.fr == len(KNOWN)


def test_distance_equal_to_threshold_is_rejected():
    r = rates_at(0.40, [0.40], [True], [0.40])
    assert (r.fr, r.fa) == (1, 0)
    r = rates_at(np.nextafter(0.40, 1), [0.40], [True], [0.40])
    assert (r.fr, r.fa) == (0, 1)


def test_wrong_identity_is_not_a_false_rejection():
    r = rates_at(0.50, [0.10, 0.20], [False, False], [0.90])
    assert (r.frr, r.wrong_id, r.correct) == (0.0, 2, 0)


def test_wrong_member_that_is_rejected_counts_as_rejection_only():
    r = rates_at(0.05, [0.10], [False], [0.90])
    assert (r.fr, r.wrong_id) == (1, 0)


def test_probe_without_face_is_rejected_at_every_threshold():
    for t in (0.0, 0.5, 1.0):
        r = rates_at(t, [INF, 0.0], [False, True], [INF, INF])
        assert r.far == 0.0 and r.wrong_id == 0
    assert rates_at(1.0, [INF, 0.0], [False, True], [INF]).frr == 0.5


def test_empty_or_invalid_input_raises():
    for args in (([], [], [0.1]), ([0.1], [True], []), ([0.1], [True, False], [0.1]), ([float("nan")], [True], [0.1]),
                 ([0.1], [True], [float("nan")])):
        with pytest.raises(ValueError):
            rates_at(0.3, *args)


def test_far_never_falls_and_frr_never_rises_with_the_threshold():
    rng = np.random.default_rng(0)
    rates = sweep(threshold_grid(), rng.random(50), rng.random(50) > 0.1, rng.random(70))
    assert (np.diff([r.far for r in rates]) >= 0).all() and (np.diff([r.frr for r in rates]) <= 0).all()
    assert rates[0].far == 0.0 and rates[0].frr == 1.0  # threshold 0 accepts nobody


# ---- equal error rate -------------------------------------------------------------------------

def test_eer_interpolates_linearly():
    # between 0.2 and 0.3: FAR 0.1 -> 0.3, FRR 0.4 -> 0.2. They meet 3/4 of the way: 0.275 and 0.25
    result = equal_error_rate([0.1, 0.2, 0.3, 0.4], [0.0, 0.1, 0.3, 0.6], [0.8, 0.4, 0.2, 0.0])
    assert result.threshold == pytest.approx(0.275) and result.eer == pytest.approx(0.25)


def test_eer_exactly_on_one_threshold():
    result = equal_error_rate([0.1, 0.2, 0.3], [0.0, 0.2, 0.5], [0.6, 0.2, 0.1])
    assert result == (0.2, 0.2)


def test_eer_uses_the_middle_of_an_equal_range():
    # perfectly separated data: both are 0 from 0.3 to 0.6
    t = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    result = equal_error_rate(t, [0, 0, 0, 0, 0, 0.5], [0.5, 0, 0, 0, 0, 0])
    assert result.threshold == pytest.approx(0.45) and result.eer == 0.0


def test_eer_equal_range_away_from_zero():
    result = equal_error_rate([0.1, 0.2, 0.3, 0.4], [0.0, 0.25, 0.25, 0.5], [0.5, 0.25, 0.25, 0.0])
    assert result.threshold == pytest.approx(0.25) and result.eer == 0.25


def test_eer_without_crossing_is_nan_not_a_guess():
    result = equal_error_rate([0.0, 0.5, 1.0], [0.0, 0.1, 0.2], [1.0, 0.5, 0.4])
    assert math.isnan(result.threshold) and math.isnan(result.eer)
    result = equal_error_rate([0.5, 1.0], [0.6, 0.9], [0.1, 0.0])  # crossing lies before the sweep
    assert math.isnan(result.threshold)


def test_eer_of_the_example_scores():
    grid = threshold_grid()
    rates = sweep(grid, KNOWN, CORRECT, UNKNOWN)
    result = equal_error_rate(grid, [r.far for r in rates], [r.frr for r in rates])
    # 0.40: FAR 1/4, FRR 2/5 (0.40 itself still rejected).  0.41: FAR 1/4, FRR 1/5.
    # difference -0.15 -> +0.05, so 3/4 of the step: threshold 0.4075, EER 0.25
    assert result.threshold == pytest.approx(0.4075) and result.eer == pytest.approx(0.25)


# ---- lowest FAR -------------------------------------------------------------------------------

def test_lowest_far_prefers_the_lowest_frr_among_ties():
    t, far, frr = [0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 0.1], [0.9, 0.6, 0.4, 0.1]
    assert lowest_far_index(t, far, frr) == 2


def test_lowest_far_prefers_the_smallest_threshold_among_full_ties():
    t, far, frr = [0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 0.1], [0.9, 0.4, 0.4, 0.1]
    assert lowest_far_index(t, far, frr) == 1


def test_lowest_far_on_the_example_scores():
    grid = threshold_grid()
    rates = sweep(grid, KNOWN, CORRECT, UNKNOWN)
    i = lowest_far_index(grid, [r.far for r in rates], [r.frr for r in rates])
    # FAR is 0 up to 0.30; FRR is 2/5 from 0.26 on -> smallest such threshold is 0.26
    assert grid[i] == 0.26 and rates[i].far == 0.0 and rates[i].frr == 2 / 5


# ---- confusion matrix -------------------------------------------------------------------------

def test_confusion_matrix_by_hand():
    matrix = confusion_matrix(
        ["A", "A", "B", "unknown", "unknown"], ["A", "B", "ditolak", "ditolak", "A"],
        rows=["A", "B", "unknown"], columns=["A", "B", "ditolak"],
    )
    assert matrix.tolist() == [[1, 1, 0], [0, 0, 1], [1, 0, 1]]


def test_confusion_matrix_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        confusion_matrix(["A"], [], rows=["A"], columns=["A"])


# ---- accuracy, precision, recall, F1 ----------------------------------------------------------

def test_classification_by_hand():
    # at 0.35: correct 0.10 + 0.20, wrong_id 0.25, rejected 0.40 + 0.60; unknown 0.30 accepted, 3 rejected
    c = classification(rates_at(0.35, KNOWN, CORRECT, UNKNOWN), len(KNOWN), len(UNKNOWN))
    assert c.accuracy == pytest.approx(5 / 9)  # (2 correct + 3 rejected unknown) / 9
    assert c.precision == pytest.approx(2 / 4)  # wrong_id and the accepted stranger are both false positives
    assert c.recall == pytest.approx(2 / 5)
    assert c.f1 == pytest.approx(2 * 0.5 * 0.4 / 0.9)


def test_classification_when_nothing_is_accepted():
    c = classification(rates_at(0.0, KNOWN, CORRECT, UNKNOWN), len(KNOWN), len(UNKNOWN))
    assert math.isnan(c.precision) and math.isnan(c.f1)  # 0/0 is undefined, not 0 or 1
    assert c.recall == 0.0 and c.accuracy == pytest.approx(4 / 9)  # only the 4 rejected unknown are right

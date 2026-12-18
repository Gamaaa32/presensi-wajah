"""Open-set metrics: FAR, FRR, EER and friends (pure numpy functions, PRD section 7 F5).

Inputs, one value per probe photo:
    known_distances    distance to the nearest member for a probe of a registered member
    known_correct      whether that nearest member is the right one
    unknown_distances  distance to the nearest member for a probe of somebody else

A probe is accepted only if distance < threshold (equal means rejected), exactly like the running
system. A probe without a detected face has distance infinity, so it is rejected at every threshold.

    FAR = accepted unknown probes / all unknown probes
    FRR = rejected known probes / all known probes
    A known probe accepted as the wrong member is counted as wrong_id: neither correct nor a rejection.
"""

import math
from typing import NamedTuple

import numpy as np


class Rates(NamedTuple):
    far: float
    frr: float
    fa: int  # unknown probes accepted
    fr: int  # known probes rejected
    wrong_id: int  # known probes accepted as another member
    correct: int  # known probes accepted as the right member


class EqualErrorRate(NamedTuple):
    threshold: float
    eer: float


def threshold_grid() -> np.ndarray:
    """0.00, 0.01, ... 1.00 (rounded, so 0.30 is exactly the 0.30 a user would type)."""
    return np.round(np.arange(101) / 100, 2)


def _check(known_distances, known_correct, unknown_distances):
    known = np.asarray(known_distances, dtype=np.float64)
    correct = np.asarray(known_correct, dtype=bool)
    unknown = np.asarray(unknown_distances, dtype=np.float64)
    if known.size == 0 or unknown.size == 0:
        raise ValueError("FAR and FRR need at least one known and one unknown probe")
    if known.shape != correct.shape or known.ndim != 1 or unknown.ndim != 1:
        raise ValueError("known_distances and known_correct must be 1-D and of equal length")
    if np.isnan(known).any() or np.isnan(unknown).any():
        raise ValueError("distances must not be NaN (use infinity for a probe without a face)")
    return known, correct, unknown


def rates_at(threshold: float, known_distances, known_correct, unknown_distances) -> Rates:
    known, correct, unknown = _check(known_distances, known_correct, unknown_distances)
    accepted = known < threshold
    fa = int((unknown < threshold).sum())
    fr = int((~accepted).sum())
    return Rates(
        far=fa / unknown.size,
        frr=fr / known.size,
        fa=fa,
        fr=fr,
        wrong_id=int((accepted & ~correct).sum()),
        correct=int((accepted & correct).sum()),
    )


def sweep(thresholds, known_distances, known_correct, unknown_distances) -> list[Rates]:
    return [rates_at(t, known_distances, known_correct, unknown_distances) for t in thresholds]


class Classification(NamedTuple):
    accuracy: float
    precision: float
    recall: float
    f1: float


def classification(rates: Rates, n_known: int, n_unknown: int) -> Classification:
    """Accuracy, precision, recall and F1 for open-set recognition at one threshold.

    Only "accepted as the right member" (rates.correct) is a true positive. Everything else the
    system accepts is a false positive: a member taken for another member (rates.wrong_id) and an
    unknown person let in (rates.fa). An unknown probe that is rejected is a true negative.

        accuracy  = (correct + rejected unknown) / all probes
        precision = correct / everything accepted
        recall    = correct / all known probes
        f1        = harmonic mean of precision and recall

    A value that would divide by zero is math.nan (like an undefined EER), never a made-up 0 or 1.
    """
    accepted = rates.correct + rates.wrong_id + rates.fa
    accuracy = (rates.correct + n_unknown - rates.fa) / (n_known + n_unknown)
    precision = rates.correct / accepted if accepted else math.nan
    recall = rates.correct / n_known
    if math.isnan(precision) or precision + recall == 0:
        f1 = math.nan
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return Classification(accuracy, precision, recall, f1)


def classification_sweep(rates: list[Rates], n_known: int, n_unknown: int) -> list[Classification]:
    return [classification(r, n_known, n_unknown) for r in rates]


def equal_error_rate(thresholds, far, frr) -> EqualErrorRate:
    """Where FAR = FRR, with linear interpolation between neighbouring thresholds.

    If they are equal on several consecutive thresholds (e.g. perfectly separated data), the middle
    of that range is used. If they never cross, both values are NaN: no number is made up.
    """
    t = np.asarray(thresholds, dtype=np.float64)
    far = np.asarray(far, dtype=np.float64)
    frr = np.asarray(frr, dtype=np.float64)
    diff = far - frr  # starts negative (everything rejected) and never decreases
    reached = np.flatnonzero(diff >= 0)
    if reached.size == 0:
        return EqualErrorRate(float("nan"), float("nan"))
    i = int(reached[0])
    if diff[i] == 0:
        j = i
        while j + 1 < diff.size and diff[j + 1] == 0:
            j += 1
        return EqualErrorRate(float((t[i] + t[j]) / 2), float(far[i]))
    if i == 0:  # already past the crossing at the first threshold: it lies outside the sweep
        return EqualErrorRate(float("nan"), float("nan"))
    alpha = -diff[i - 1] / (diff[i] - diff[i - 1])
    return EqualErrorRate(
        float(t[i - 1] + alpha * (t[i] - t[i - 1])),
        float(frr[i - 1] + alpha * (frr[i] - frr[i - 1])),
    )


def lowest_far_index(thresholds, far, frr) -> int:
    """Index of the lowest FAR; ties go to the lowest FRR, then to the smallest (strictest) threshold."""
    # lexsort sorts by the last key first
    return int(np.lexsort((np.asarray(thresholds), np.asarray(frr), np.asarray(far)))[0])


def confusion_matrix(actual: list[str], predicted: list[str], rows: list[str], columns: list[str]) -> np.ndarray:
    """Counts, one row per actual label and one column per predicted label."""
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    matrix = np.zeros((len(rows), len(columns)), dtype=int)
    for a, p in zip(actual, predicted):
        matrix[rows.index(a), columns.index(p)] += 1
    return matrix

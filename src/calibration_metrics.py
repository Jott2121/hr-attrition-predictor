"""Measuring whether predicted probabilities mean what they say.

ROC-AUC answers "did we rank people correctly?" It is rank-invariant: multiply
every prediction by two and ROC-AUC does not move. So a model can score 0.80
ROC-AUC while claiming a 36% attrition rate in a workforce that loses 16%.

These functions measure the other thing -- whether a stated probability of 0.30
corresponds to 30 people in 100 actually leaving.
"""
from __future__ import annotations

import numpy as np


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Average gap between predicted probability and observed rate.

    Employees are bucketed by predicted probability. Within each bucket we
    compare the mean prediction to the fraction who actually left, then average
    those gaps weighted by bucket size. 0.0 is perfect; the miscalibrated
    baseline on this dataset scores about 0.20.

    Uses equal-width bins over [0, 1] rather than equal-count quantile bins, so
    the score is comparable across models with different score distributions.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y_true.size == 0:
        raise ValueError("cannot compute calibration error on an empty array")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize puts p == 1.0 into an overflow bin; fold it back into the last.
    bin_ids = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, n_bins - 1)

    total = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(y_prob[mask].mean() - y_true[mask].mean())
        total += (count / y_true.size) * gap
    return float(total)


def calibration_ratio(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean predicted probability divided by the observed base rate.

    1.0 means the model's average claim matches reality. The pre-fix model on
    this dataset scored 2.21 -- it predicted attrition at more than twice the
    rate the workforce actually experienced. This is the single number to put in
    front of someone who does not want a lecture on calibration.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    base = y_true.mean()
    if base == 0:
        raise ValueError("no positive cases; calibration ratio is undefined")
    return float(y_prob.mean() / base)

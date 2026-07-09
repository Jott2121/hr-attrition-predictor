"""The quality gate that stands between the model and the dashboard.

These tests exist because a chart cannot tell you it is lying. The original
export shipped probabilities that overstated attrition by 2.2x and scored 80% of
its rows in-sample; every metric the repo tracked (ROC-AUC) was blind to both
defects, and every test passed.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calibration_metrics import calibration_ratio, expected_calibration_error

CSV = Path(__file__).resolve().parents[1] / "tableau" / "attrition_scored.csv"

# Tolerances. A perfectly calibrated model scores ratio 1.00 and ECE 0.00, but
# finite samples wobble. These bounds are wide enough to survive a reseed and
# tight enough to have failed the pre-fix model (ratio 2.21, ECE ~0.20).
MAX_ECE = 0.05
CALIBRATION_RATIO_BOUNDS = (0.85, 1.15)


# --- unit tests on the metrics themselves ----------------------------------


def test_ece_is_zero_for_a_perfectly_calibrated_predictor():
    # Ten bins; in each, the predicted probability equals the observed rate.
    y_prob = np.repeat([0.05, 0.95], 100)
    y_true = np.concatenate([np.repeat([1, 0], [5, 95]), np.repeat([1, 0], [95, 5])])
    assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.0, abs=1e-9)


def test_ece_catches_a_uniformly_inflated_predictor():
    """The exact defect: right ordering, doubled magnitudes."""
    y_true = np.repeat([1, 0], [20, 80])
    honest = np.where(y_true == 1, 0.2, 0.2)
    inflated = honest * 2
    assert expected_calibration_error(y_true, honest) < expected_calibration_error(
        y_true, inflated
    )


def test_ece_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([1, 0]), np.array([0.5]))


def test_ece_handles_probability_of_exactly_one():
    """np.digitize would otherwise push p == 1.0 into a nonexistent overflow bin."""
    ece = expected_calibration_error(np.array([1, 1]), np.array([1.0, 1.0]))
    assert ece == pytest.approx(0.0)
    assert not math.isnan(ece)


def test_calibration_ratio_reports_the_overstatement_factor():
    y_true = np.repeat([1, 0], [10, 90])  # base rate 0.10
    y_prob = np.full(100, 0.20)  # claims 0.20
    assert calibration_ratio(y_true, y_prob) == pytest.approx(2.0)


def test_calibration_ratio_undefined_without_positives():
    with pytest.raises(ValueError):
        calibration_ratio(np.zeros(10), np.full(10, 0.5))


# --- the gate on the artifact the dashboard actually consumes ---------------


@pytest.fixture(scope="module")
def scored() -> pd.DataFrame:
    if not CSV.exists():
        pytest.skip("run `python -m src.export_tableau` first")
    return pd.read_csv(CSV)


def test_exported_probabilities_are_calibrated(scored):
    ratio = calibration_ratio(
        scored["actual_attrition"].to_numpy(),
        scored["predicted_attrition_probability"].to_numpy(),
    )
    lo, hi = CALIBRATION_RATIO_BOUNDS
    assert lo <= ratio <= hi, (
        f"mean predicted probability is {ratio:.2f}x the observed base rate. "
        "This column is a score, not a probability -- do not put it on a dashboard."
    )


def test_exported_probabilities_have_low_calibration_error(scored):
    ece = expected_calibration_error(
        scored["actual_attrition"].to_numpy(),
        scored["predicted_attrition_probability"].to_numpy(),
    )
    assert ece <= MAX_ECE, f"ECE {ece:.3f} exceeds {MAX_ECE}"


def test_no_nulls_reach_the_dashboard(scored):
    assert scored.isna().sum().sum() == 0


def test_every_action_band_is_populated(scored):
    """A band nobody lands in is a filter that silently does nothing."""
    counts = scored["action_band"].value_counts()
    for band in ("Monitor", "Watch", "Act"):
        assert counts.get(band, 0) > 0, f"'{band}' band is empty"


def test_action_bands_are_monotonic_in_observed_attrition(scored):
    """Act must actually contain riskier people than Watch, which must beat Monitor.

    This is the claim the dashboard makes to an HRBP. If it fails, the bands are
    decoration.
    """
    rate = scored.groupby("action_band", observed=True)["actual_attrition"].mean()
    assert rate["Monitor"] < rate["Watch"] < rate["Act"]


def test_risk_deciles_are_monotonic_in_observed_attrition(scored):
    """Discrimination check: the riskiest decile must out-leave the safest."""
    rate = scored.groupby("risk_decile")["actual_attrition"].mean()
    assert rate.loc[10] > rate.loc[1]
    assert rate.loc[10] > 3 * rate.loc[1]


def test_scores_are_out_of_fold_not_in_sample(scored):
    """Guard against the leakage this file was written to catch.

    A model scoring its own training rows memorizes them, inflating apparent
    accuracy. Out-of-fold scores cannot exceed what the model achieves on data it
    has never seen by more than sampling noise. The leaky export scored 0.861
    here against a true held-out 0.802.
    """
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(
        scored["actual_attrition"], scored["predicted_attrition_probability"]
    )
    assert auc < 0.85, (
        f"ROC-AUC {auc:.3f} is suspiciously high for out-of-fold predictions. "
        "Is export_tableau scoring rows the model trained on?"
    )
    assert auc > 0.70, f"ROC-AUC {auc:.3f} -- the model stopped discriminating"

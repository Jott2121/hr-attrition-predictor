"""Train, calibrate, and evaluate attrition prediction models.

Run as a script:
    python -m src.train

This trains three models (Logistic Regression, Random Forest, XGBoost), wraps
each in probability calibration, prints side-by-side metrics, and saves the best
one to `models/best_model.joblib`.

Why calibration, and why we no longer select on ROC-AUC
-------------------------------------------------------
Every candidate below corrects for class imbalance (`class_weight="balanced"`,
`scale_pos_weight`). That trade buys recall on a 16%-positive target and pays for
it in calibration: the model learns to speak as if leavers were far more common
than they are. Left alone it predicted a mean attrition probability of 0.356
against an observed base rate of 0.161 -- a 2.2x overstatement that would reach a
dashboard as fact.

ROC-AUC cannot detect this. It is rank-invariant, so it scores an inflated model
exactly as it scores a truthful one. Selecting on it once chose the candidate
with the *worst* Brier score of the three.

So: each candidate is wrapped in `CalibratedClassifierCV`, and selection happens
on cross-validated Brier score -- a proper scoring rule, which rewards getting
the ordering *and* the magnitude right. ROC-AUC is still reported, because
discrimination still matters. It just no longer decides.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.calibration_metrics import calibration_ratio, expected_calibration_error
from src.data import build_preprocessor, load_and_prepare

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# Platt scaling (`sigmoid`) rather than isotonic regression: isotonic is
# non-parametric and wants thousands of samples to avoid overfitting the
# calibration curve itself. This training split has ~1,176 rows and only ~190
# positives, which is squarely isotonic's danger zone.
CALIBRATION_METHOD = "sigmoid"

# Folds used both for the internal calibration fit and for model selection.
N_FOLDS = 5


@dataclass
class ModelResult:
    """Holds evaluation metrics for a calibrated model on the held-out test set."""

    name: str
    pipeline: Pipeline
    roc_auc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    brier: float
    ece: float
    calib_ratio: float
    cv_brier_mean: float
    cv_brier_std: float
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    confusion: np.ndarray = field(repr=False)
    classification_report_str: str = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "f1": self.f1,
            "precision": self.precision,
            "recall": self.recall,
            "brier": self.brier,
            "ece": self.ece,
            "calibration_ratio": self.calib_ratio,
            "cv_brier_mean": self.cv_brier_mean,
            "cv_brier_std": self.cv_brier_std,
            "cv_roc_auc_mean": self.cv_roc_auc_mean,
            "cv_roc_auc_std": self.cv_roc_auc_std,
            "confusion": self.confusion.tolist(),
        }


def _candidates() -> dict[str, Any]:
    """Return the estimators we benchmark.

    - Logistic Regression: interpretable baseline. class_weight='balanced'
      is critical because the positive class (attrition) is only ~16%.
    - Random Forest: non-linear, robust to feature types, low-maintenance.
    - XGBoost: typically strongest on tabular data of this size.
      scale_pos_weight handles imbalance.
    """
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            # ~ (stayed / left) ≈ 5.2 -- penalize false negatives more.
            scale_pos_weight=5.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        ),
    }


def build_calibrated(estimator: Any, X_ref: pd.DataFrame) -> CalibratedClassifierCV:
    """Wrap preprocess + estimator in a calibrator.

    The calibrator sits *outside* the pipeline, so every internal fold refits the
    preprocessor on training data only. Calibrating the raw estimator instead
    would leak test-fold statistics through the scaler.

    `X_ref` is used only to infer column types for the preprocessor.
    """
    pipe = Pipeline(
        steps=[("preprocess", build_preprocessor(X_ref)), ("model", estimator)]
    )
    return CalibratedClassifierCV(
        estimator=pipe,
        method=CALIBRATION_METHOD,
        cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
    )


def evaluate(
    name: str,
    pipe: CalibratedClassifierCV,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> ModelResult:
    """Fit, score on the held-out test set, and cross-validate on train.

    Selection metrics (`cv_brier_*`) come from cross-validation on the training
    split. Test-set numbers are reported, never selected on -- picking the winner
    by its test score is how a held-out set quietly becomes a training set.
    """
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(pipe, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1)
    cv_brier = -cross_val_score(
        pipe, X_train, y_train, scoring="neg_brier_score", cv=cv, n_jobs=-1
    )

    result = ModelResult(
        name=name,
        pipeline=pipe,
        roc_auc=roc_auc_score(y_test, proba),
        pr_auc=average_precision_score(y_test, proba),
        f1=f1_score(y_test, pred),
        precision=precision_score(y_test, pred, zero_division=0),
        recall=recall_score(y_test, pred),
        brier=brier_score_loss(y_test, proba),
        ece=expected_calibration_error(y_test.to_numpy(), proba),
        calib_ratio=calibration_ratio(y_test.to_numpy(), proba),
        cv_brier_mean=float(cv_brier.mean()),
        cv_brier_std=float(cv_brier.std()),
        cv_roc_auc_mean=float(cv_auc.mean()),
        cv_roc_auc_std=float(cv_auc.std()),
        confusion=confusion_matrix(y_test, pred),
        classification_report_str=classification_report(y_test, pred, digits=3),
    )
    return result


def run() -> dict[str, ModelResult]:
    """Full training run. Returns dict of name -> ModelResult."""
    X, y, _ = load_and_prepare()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"Train: {len(X_train)} rows ({y_train.mean():.1%} positive) | "
        f"Test: {len(X_test)} rows ({y_test.mean():.1%} positive)"
    )

    results: dict[str, ModelResult] = {}
    for name, estimator in _candidates().items():
        pipe = build_calibrated(estimator, X_train)
        print(f"\n=== {name} (calibrated: {CALIBRATION_METHOD}) ===")
        result = evaluate(name, pipe, X_train, X_test, y_train, y_test)
        print(
            f"  ROC-AUC: {result.roc_auc:.3f}  PR-AUC: {result.pr_auc:.3f}  "
            f"F1: {result.f1:.3f}  Recall: {result.recall:.3f}  "
            f"Brier: {result.brier:.3f}"
        )
        print(
            f"  ECE: {result.ece:.3f}  "
            f"mean_pred/base_rate: {result.calib_ratio:.2f}x  (1.00x is honest)"
        )
        print(
            f"  CV Brier (selection metric): "
            f"{result.cv_brier_mean:.4f} ± {result.cv_brier_std:.4f}   "
            f"CV ROC-AUC: {result.cv_roc_auc_mean:.3f} ± {result.cv_roc_auc_std:.3f}"
        )
        results[name] = result

    # Select on cross-validated Brier score -- a proper scoring rule that sees
    # both discrimination and calibration. ROC-AUC is blind to the latter, and
    # selecting on it once picked the worst-calibrated of these three models.
    best_name = min(results, key=lambda n: results[n].cv_brier_mean)
    best = results[best_name]
    print(
        f"\nBest model: {best_name} "
        f"(CV Brier = {best.cv_brier_mean:.4f}, ROC-AUC = {best.roc_auc:.3f}, "
        f"calibration = {best.calib_ratio:.2f}x)"
    )

    # Refit the winner on all available data before persisting. The saved model
    # exists to score *future* employees, and there is no reason to withhold 20%
    # of the history from it. Note what this means: `best_model.joblib` has now
    # seen every row in the dataset, so scoring the training data with it yields
    # in-sample predictions. `src.export_tableau` deliberately does not use it.
    final = build_calibrated(_candidates()[best_name], X)
    final.fit(X, y)
    joblib.dump(final, MODELS_DIR / "best_model.joblib")
    joblib.dump(best_name, MODELS_DIR / "best_model_name.joblib")
    with (REPORTS_DIR / "metrics.json").open("w") as fh:
        json.dump(
            {name: r.to_dict() for name, r in results.items()},
            fh,
            indent=2,
        )
    print(f"\nSaved model → {MODELS_DIR / 'best_model.joblib'}")
    print(f"Saved metrics → {REPORTS_DIR / 'metrics.json'}")
    return results


if __name__ == "__main__":
    run()

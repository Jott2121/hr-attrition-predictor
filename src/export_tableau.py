"""Export a Tableau-ready CSV: one row per employee with an honest attrition
probability, the economics of acting on it, and all original features.

Run:
    python -m src.export_tableau

Writes:
    tableau/attrition_scored.csv  — flat, wide table ready for drag-and-drop
                                    into Tableau / Power BI / Looker.

Why a denormalized CSV rather than a Tableau workbook?
    Tableau workbooks (.twb / .twbx) are XML that binds to a specific data
    source path on the reviewer's machine — they break the moment someone
    clones the repo to a different directory. A clean, self-describing CSV
    is both more portable and more honest about what the underlying data
    actually looks like.

Why out-of-fold predictions?
    An earlier version of this file loaded all 1,470 employees and scored them
    with a model fit on 1,176 of them. Most "predictions" were the model
    reciting rows it had memorized, and the CSV's apparent accuracy (ROC-AUC
    0.877) was 0.075 higher than the model's real out-of-sample accuracy
    (0.802). Any dashboard built on it would overstate how well the model works.

    `cross_val_predict` fixes this. Each employee is scored by a model trained on
    folds that exclude them, so every number in this file is a prediction the
    model made about someone it had never seen. That is the only kind of number
    worth putting in front of an HRBP.

Why risk bands come from money, not from round numbers?
    The old bands cut at 0.30 and 0.60. Those thresholds were arbitrary, and
    once the probabilities are calibrated toward the true 16% base rate they
    would sort almost the entire workforce into "Low". Bands here are derived
    from a break-even calculation instead — see `src.economics`. An employee is
    worth acting on when the expected saving from retaining them exceeds what
    the intervention costs, which depends on their salary and role.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import economics
from src.calibration_metrics import calibration_ratio, expected_calibration_error
from src.data import TARGET_COL, basic_clean, load_raw, split_features_target
from src.train import N_FOLDS, RANDOM_STATE, _candidates, build_calibrated

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
TABLEAU_DIR = ROOT / "tableau"
TABLEAU_DIR.mkdir(exist_ok=True)


def out_of_fold_probabilities(X: pd.DataFrame, y: pd.Series, model_name: str):
    """Score every employee with a model that was never trained on them."""
    estimator = build_calibrated(_candidates()[model_name], X)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=-1)
    return proba[:, 1]


def export() -> Path:
    # joblib.load unpickles, which executes code. Safe here: the only thing read
    # is a model artifact this repo wrote itself via `python -m src.train`.
    # Never point this at a .joblib you did not produce.
    import joblib

    model_name = joblib.load(MODELS_DIR / "best_model_name.joblib")
    df = basic_clean(load_raw())
    X, y = split_features_target(df)

    df["predicted_attrition_probability"] = out_of_fold_probabilities(X, y, model_name)
    df["actual_attrition"] = (df[TARGET_COL] == "Yes").astype(int)

    # The economics of intervening, per employee.
    df["annual_salary"] = economics.annual_salary(df["MonthlyIncome"])
    df["replacement_cost"] = economics.replacement_cost(
        df["MonthlyIncome"], df["JobRole"]
    )
    df["breakeven_probability"] = economics.breakeven_probability(
        df["replacement_cost"]
    )
    df["intervention_ev"] = economics.intervention_ev(
        df["predicted_attrition_probability"], df["replacement_cost"]
    )
    df["risk_vs_breakeven"] = (
        df["predicted_attrition_probability"] / df["breakeven_probability"]
    )
    df["action_band"] = economics.action_band(
        df["predicted_attrition_probability"], df["breakeven_probability"]
    )

    # Derived dimensions Tableau users want pre-bucketed.
    df["tenure_bucket"] = pd.cut(
        df["YearsAtCompany"],
        bins=[-0.1, 1, 3, 5, 10, 50],
        labels=["<1 yr", "1-3 yrs", "3-5 yrs", "5-10 yrs", "10+ yrs"],
    )
    df["comp_bucket"] = pd.qcut(
        df["MonthlyIncome"], q=5, labels=["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"]
    )
    # Risk decile is the safe way to talk about relative risk without leaning on
    # the absolute probability. 10 = riskiest tenth of the workforce.
    df["risk_decile"] = (
        pd.qcut(df["predicted_attrition_probability"], q=10, labels=False) + 1
    )

    out = TABLEAU_DIR / "attrition_scored.csv"
    df.to_csv(out, index=False)

    ratio = calibration_ratio(
        df["actual_attrition"].to_numpy(),
        df["predicted_attrition_probability"].to_numpy(),
    )
    ece = expected_calibration_error(
        df["actual_attrition"].to_numpy(),
        df["predicted_attrition_probability"].to_numpy(),
    )
    acting = (df["action_band"] == "Act").sum()
    print(f"Wrote {len(df):,} rows to {out}")
    print(f"  model:            {model_name} (out-of-fold, {N_FOLDS}-fold)")
    print(f"  base rate:        {df['actual_attrition'].mean():.3f}")
    print(f"  mean predicted:   {df['predicted_attrition_probability'].mean():.3f}")
    print(f"  calibration:      {ratio:.2f}x   (1.00x is honest)")
    print(f"  ECE:              {ece:.3f}")
    print(f"  flagged 'Act':    {acting} of {len(df)} ({acting / len(df):.1%})")
    return out


if __name__ == "__main__":
    export()

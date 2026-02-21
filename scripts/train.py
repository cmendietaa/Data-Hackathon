#!/usr/bin/env python3
"""Train and evaluate heart disease risk models for the datathon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance

from heart_risk.metrics import compute_binary_metrics, find_best_threshold
from heart_risk.preprocessing import load_and_prepare


def infer_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols = X.select_dtypes(include=["number", "Int64"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str], scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


def evaluate_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test):
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    threshold = find_best_threshold(y_val, val_prob, min_recall=0.70)

    test_prob = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_binary_metrics(y_test, test_prob, threshold=threshold)
    val_metrics = compute_binary_metrics(y_val, val_prob, threshold=threshold)

    return {
        "name": name,
        "threshold": threshold,
        "val": val_metrics,
        "test": test_metrics,
        "model": model,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to heart disease CSV")
    parser.add_argument("--outdir", default="outputs", help="Output directory")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    (outdir / "models").mkdir(parents=True, exist_ok=True)
    (outdir / "metrics").mkdir(parents=True, exist_ok=True)
    (outdir / "explainability").mkdir(parents=True, exist_ok=True)

    X, y, summary = load_and_prepare(args.data)

    # 70/15/15 split via two-stage stratified split.
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp
    )

    numeric_cols, categorical_cols = infer_column_types(X_train)

    imbalance_report = {
        "n_total": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int((1 - y).sum()),
        "positive_rate": float(y.mean()),
        "warning": "Moderate or severe imbalance" if y.mean() < 0.40 else "Low imbalance",
    }

    # Model 1: regularized logistic regression for interpretability.
    logistic_pipe = Pipeline(
        steps=[
            ("pre", build_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    # Model 2: random forest as stronger nonlinear benchmark.
    rf_pipe = Pipeline(
        steps=[
            ("pre", build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=6,
                    min_samples_leaf=8,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Optional model 3: calibrated gradient boosting with constrained complexity.
    gb_base = Pipeline(
        steps=[
            ("pre", build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_depth=5,
                    min_samples_leaf=20,
                    random_state=42,
                ),
            ),
        ]
    )
    gb_calibrated = CalibratedClassifierCV(gb_base, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), method="sigmoid")

    results = []
    for name, model in [
        ("logistic_regression", logistic_pipe),
        ("random_forest", rf_pipe),
        ("hist_gb_calibrated", gb_calibrated),
    ]:
        result = evaluate_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test)
        results.append(result)

    best = sorted(results, key=lambda r: (r["test"]["roc_auc"], r["test"]["f1"]), reverse=True)[0]

    # Save metrics summary.
    metrics_payload = {
        "data_summary": {
            "rows": summary.rows,
            "cols": summary.cols,
            "positive_rate": summary.positive_rate,
            "missing_by_column": summary.missing_by_column,
            "duplicates_removed": summary.duplicates_removed,
        },
        "imbalance_report": imbalance_report,
        "models": [
            {
                "name": r["name"],
                "threshold": r["threshold"],
                "val": r["val"],
                "test": r["test"],
            }
            for r in results
        ],
        "selected_model": best["name"],
    }

    metrics_path = outdir / "metrics" / "metrics_summary.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    # Persist best model.
    model_path = outdir / "models" / "best_model.joblib"
    joblib.dump(best["model"], model_path)

    # Permutation importance for top drivers.
    perm = permutation_importance(
        best["model"],
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        n_jobs=1,
        scoring="roc_auc",
    )

    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    importance_path = outdir / "explainability" / "permutation_importance.csv"
    importance_df.to_csv(importance_path, index=False)

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved model: {model_path}")
    print(f"Saved explainability: {importance_path}")
    print(f"Selected model: {best['name']}")


if __name__ == "__main__":
    main()

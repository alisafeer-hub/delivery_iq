"""
DeliveryIQ - File 2 of 4: train.py
==================================
Run from project folder:
  python train.py

Splits data cleanly (60/20/20 stratified, random_state=42) BEFORE any fitting,
compares Dummy baseline vs candidate models (plus GridSearchCV tuning) on the exact
same validation split, prints confusion matrix + error analysis + subgroup checks,
and saves the winning Pipeline to `artifacts/deliveryiq_v1.joblib` and metrics to
`artifacts/metrics_summary.json`.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import REJECTED_COLUMNS, SAFE_FEATURES, TARGET_COL, add_domain_features, build_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics_summary.json"
DEFAULT_THRESHOLD = 0.35


def _predict_with_threshold(pipe, X: pd.DataFrame, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted probabilities and binary labels using the given cutoff."""
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(X)[:, 1]
    else:
        probs = pipe.predict(X).astype(float)
    preds = (probs >= threshold).astype(int)
    return probs, preds


def _eval_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
    }


def train_and_save(threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Compare baseline + candidate pipelines on validation and save the best model."""
    raw_orders = pd.read_csv(DATA_PATH)
    orders = add_domain_features(raw_orders)

    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]

    # Stratified 60 / 20 / 20 split BEFORE fitting any imputer, encoder, or scaler.
    # Test indices stay sealed until model and threshold decisions are locked.
    idx = orders.index
    idx_pool, idx_test = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)
    idx_train, idx_val = train_test_split(idx_pool, test_size=0.25, random_state=42, stratify=y.loc[idx_pool])

    X_train, y_train = X.loc[idx_train], y.loc[idx_train]
    X_val, y_val = X.loc[idx_val], y.loc[idx_val]
    X_test, y_test = X.loc[idx_test], y.loc[idx_test]

    # Stretch: GridSearchCV tuning on training fold only (5-fold stratified CV).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        build_pipeline(LogisticRegression(max_iter=1000, random_state=42)),
        param_grid={
            "model__C": [0.1, 0.5, 1.0, 2.0, 5.0],
            "model__class_weight": [None, "balanced"],
        },
        scoring="f1",
        cv=cv,
    )
    grid.fit(X_train, y_train)

    candidates = [
        ("DummyClassifier", build_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)),
        ("LogisticRegression", build_pipeline(LogisticRegression(max_iter=1000, random_state=42)).fit(X_train, y_train)),
        ("DecisionTree(depth=3)", build_pipeline(DecisionTreeClassifier(max_depth=3, random_state=42)).fit(X_train, y_train)),
        ("RandomForest(100)", build_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train, y_train)),
        ("LogReg(GridSearchCV)", grid.best_estimator_),
    ]

    rows = []
    best_name = ""
    best_f1 = -1.0
    best_pipe = None
    best_val_probs = None
    best_val_preds = None

    for name, pipe in candidates:
        # Compare all models on the exact same validation split at the operational cutoff.
        val_probs, val_preds = _predict_with_threshold(pipe, X_val, threshold)
        default_preds = pipe.predict(X_val)
        m_thr = _eval_metrics(y_val, val_preds)
        m_def = _eval_metrics(y_val, default_preds)
        rows.append({
            "Model": name,
            "Val P (0.50)": m_def["precision"],
            "Val R (0.50)": m_def["recall"],
            "Val F1 (0.50)": m_def["f1"],
            f"Val P ({threshold:.2f})": m_thr["precision"],
            f"Val R ({threshold:.2f})": m_thr["recall"],
            f"Val F1 ({threshold:.2f})": m_thr["f1"],
        })
        # Tie-breaker: prefer simpler model (earlier in list) with strictly higher F1.
        if name != "DummyClassifier" and m_thr["f1"] > best_f1:
            best_f1 = m_thr["f1"]
            best_name = name
            best_pipe = pipe
            best_val_probs = val_probs
            best_val_preds = val_preds

    assert best_pipe is not None
    assert best_val_probs is not None and best_val_preds is not None

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)

    # Threshold trade-off table on validation for the winning model.
    threshold_rows = []
    for t in [0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
        preds_t = (best_val_probs >= t).astype(int)
        threshold_rows.append({"threshold": t, **_eval_metrics(y_val, preds_t)})

    # Confusion matrix + post-hoc error analysis on validation.
    val_cm = _eval_metrics(y_val, best_val_preds)
    val_detail = orders.loc[idx_val].copy()
    val_detail["prob_late"] = np.round(best_val_probs, 3)
    val_detail["pred_late"] = best_val_preds

    fp_rows = val_detail[(val_detail[TARGET_COL] == 0) & (val_detail["pred_late"] == 1)][
        ["order_id", "distance_km", "item_count", "estimated_prep_mins", "is_rainy", "is_peak_hour", "actual_prep_mins", "delivery_mins", "prob_late"]
    ].to_dict(orient="records")
    fn_rows = val_detail[(val_detail[TARGET_COL] == 1) & (val_detail["pred_late"] == 0)][
        ["order_id", "distance_km", "item_count", "estimated_prep_mins", "is_rainy", "is_peak_hour", "actual_prep_mins", "delivery_mins", "prob_late"]
    ].to_dict(orient="records")

    # Subgroup checks on validation for fairness / limitations review.
    subgroups = []
    for col in ["is_rainy", "is_peak_hour"]:
        for val in [0, 1]:
            sub = val_detail[val_detail[col] == val]
            sub_m = _eval_metrics(sub[TARGET_COL], sub["pred_late"].to_numpy())
            subgroups.append({
                "group": f"{col}={val}",
                "n": int(len(sub)),
                "actual_late": int(sub[TARGET_COL].sum()),
                "flagged": int(sub["pred_late"].sum()),
                **sub_m,
            })

    # One-time evaluation on sealed test set after locking model and threshold.
    _, test_preds = _predict_with_threshold(best_pipe, X_test, threshold)
    test_metrics = _eval_metrics(y_test, test_preds)

    summary = {
        "winning_model": best_name,
        "threshold": threshold,
        "gridsearch_best_params": {k: v for k, v in grid.best_params_.items()},
        "gridsearch_cv_f1": round(float(grid.best_score_), 3),
        "rejected_columns": REJECTED_COLUMNS,
        "splits": {
            "train_rows": int(len(X_train)),
            "train_late": int(y_train.sum()),
            "val_rows": int(len(X_val)),
            "val_late": int(y_val.sum()),
            "test_rows": int(len(X_test)),
            "test_late": int(y_test.sum()),
        },
        "scoreboard": rows,
        "val_confusion_matrix": val_cm,
        "threshold_table": threshold_rows,
        "error_examples": {"false_positives": fp_rows, "false_negatives": fn_rows},
        "subgroups_val": subgroups,
        "sealed_test_metrics": test_metrics,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    scoreboard = pd.DataFrame(rows)
    print("=== DeliveryIQ Validation Scoreboard ===")
    print(scoreboard.to_string(index=False))
    print(f"\nGridSearchCV best params: {grid.best_params_} (5-fold CV F1={grid.best_score_:.3f})")
    print(
        f"\nWinner: {best_name} | Cutoff={threshold:.2f} | "
        f"Val CM: TN={val_cm['tn']} FP={val_cm['fp']} FN={val_cm['fn']} TP={val_cm['tp']} | "
        f"P={val_cm['precision']:.3f} R={val_cm['recall']:.3f} F1={val_cm['f1']:.3f}"
    )
    print(
        f"Sealed Test Set: TN={test_metrics['tn']} FP={test_metrics['fp']} FN={test_metrics['fn']} TP={test_metrics['tp']} | "
        f"P={test_metrics['precision']:.3f} R={test_metrics['recall']:.3f} F1={test_metrics['f1']:.3f}"
    )
    print(f"\nValidation False Positives ({len(fp_rows)}): {fp_rows[:2]}")
    print(f"Validation False Negatives ({len(fn_rows)}): {fn_rows[:2]}")
    print(f"\nSaved pipeline -> {ARTIFACT_PATH}")
    print(f"Saved metrics  -> {METRICS_PATH}")
    return scoreboard


if __name__ == "__main__":
    train_and_save()

"""
intensity_model.py — Part 2: Intensity Prediction (1–5 scale)
=============================================================
Compares regression vs classification approaches for predicting
the emotional intensity on a 1–5 scale.
"""

import numpy as np
import pandas as pd
import warnings
import os
import joblib
from typing import Tuple, Dict, Optional, Any

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, classification_report
)
import xgboost as xgb

from src.utils import get_logger, print_section

logger = get_logger("intensity_model")
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
CV_FOLDS = 5


def _build_classifier() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )


def _build_regressor() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )


def _regressor_accuracy(y_true: np.ndarray, y_pred_raw: np.ndarray) -> float:
    """Accuracy after clipping + rounding regression predictions."""
    y_pred = np.clip(np.round(y_pred_raw), 1, 5).astype(int)
    return float(accuracy_score(y_true, y_pred))


def _regressor_f1(y_true: np.ndarray, y_pred_raw: np.ndarray) -> float:
    y_pred = np.clip(np.round(y_pred_raw), 1, 5).astype(int)
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def compare_approaches(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[str, Dict]:
    """
    Train BOTH classification and regression approaches, evaluate each,
    and decide which is better.

    Decision criterion:
        If classification Accuracy is higher or within 1% of regression accuracy,
        use classification — it naturally gives probability distributions
        needed for uncertainty estimation.
        Otherwise, use regression (rare in practice for 1-5 ordinal targets).

    Returns:
        chosen_approach ("classification" or "regression"), metrics_dict
    """
    print_section("INTENSITY MODEL COMPARISON (Part 2)")

    # ── Classification ─────────────────────────────────────────────
    clf = _build_classifier()

    # adjust y to start from 0 for XGB
    y_train_shifted = y_train - 1
    y_val_shifted   = y_val   - 1

    clf.fit(X_train, y_train_shifted)
    y_pred_clf = clf.predict(X_val) + 1  # shift back to 1-5

    clf_acc  = accuracy_score(y_val, y_pred_clf)
    clf_f1   = f1_score(y_val, y_pred_clf, average="weighted", zero_division=0)
    clf_mae  = mean_absolute_error(y_val, y_pred_clf)

    print(f"\n  [Classification]")
    print(f"    Accuracy : {clf_acc:.4f}")
    print(f"    F1 (wtd) : {clf_f1:.4f}")
    print(f"    MAE      : {clf_mae:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_val, y_pred_clf, zero_division=0))

    # ── Regression ─────────────────────────────────────────────────
    reg = _build_regressor()
    reg.fit(X_train, y_train.astype(float))
    y_pred_reg_raw = reg.predict(X_val)

    reg_acc  = _regressor_accuracy(y_val, y_pred_reg_raw)
    reg_f1   = _regressor_f1(y_val, y_pred_reg_raw)
    reg_mae  = mean_absolute_error(y_val, y_pred_reg_raw)
    reg_rmse = float(np.sqrt(mean_squared_error(y_val, y_pred_reg_raw)))

    print(f"\n  [Regression — clipped + rounded to 1-5]")
    print(f"    Accuracy : {reg_acc:.4f}")
    print(f"    F1 (wtd) : {reg_f1:.4f}")
    print(f"    MAE      : {reg_mae:.4f}")
    print(f"    RMSE     : {reg_rmse:.4f}")

    # ── Decision ───────────────────────────────────────────────────
    print("\n  ── Decision ────────────────────────────────────────────")
    if clf_acc >= reg_acc - 0.01:
        chosen = "classification"
        reason = (
            "Classification accuracy is comparable to or better than regression. "
            "Classification also provides class probability distributions needed "
            "for uncertainty estimation, which makes it the preferred choice for "
            "this ordinal 1-5 scale."
        )
        best_model  = clf
        y_pred_best = y_pred_clf
    else:
        chosen = "regression"
        reason = (
            "Regression outperforms classification by more than 1%. "
            "Predictions are clipped to [1,5] and rounded to nearest integer."
        )
        best_model  = reg
        y_pred_best = np.clip(np.round(y_pred_reg_raw), 1, 5).astype(int)

    print(f"  We chose [{chosen}] because:\n  {reason}")

    metrics = {
        "chosen_approach": chosen,
        "clf_accuracy": clf_acc, "clf_f1": clf_f1, "clf_mae": clf_mae,
        "reg_accuracy": reg_acc, "reg_f1": reg_f1,
        "reg_mae": reg_mae, "reg_rmse": reg_rmse,
        "final_accuracy": accuracy_score(y_val, y_pred_best),
        "final_f1": f1_score(y_val, y_pred_best, average="weighted",
                             zero_division=0),
    }

    return chosen, best_model, metrics


def train_intensity_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_dir: Optional[str] = None,
) -> Tuple[Any, str, Dict]:
    """
    Full training pipeline for intensity prediction.

    Returns:
        best_model, approach_name, metrics_dict
    """
    print_section("TRAINING — Intensity Model (Part 2)")

    approach, model, metrics = compare_approaches(X_train, y_train, X_val, y_val)

    if models_dir:
        os.makedirs(models_dir, exist_ok=True)
        path = os.path.join(models_dir, "intensity_model.joblib")
        joblib.dump({"model": model, "approach": approach}, path)
        logger.info(f"Intensity model saved → {path}")

    return model, approach, metrics


def predict_intensity(
    model: Any,
    approach: str,
    X: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Generate intensity predictions and prediction probabilities.

    Returns:
        y_pred (1-5 integers), probas (class probabilities or None)
    """
    if approach == "classification":
        y_shifted = model.predict(X)
        y_pred = (y_shifted + 1).astype(int)
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(X)
        else:
            probas = None
    else:
        y_raw  = model.predict(X)
        y_pred = np.clip(np.round(y_raw), 1, 5).astype(int)
        probas = None

    return y_pred, probas

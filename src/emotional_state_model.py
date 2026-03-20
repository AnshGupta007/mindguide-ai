"""
emotional_state_model.py — Part 1: Emotional State Classification
=================================================================
Trains and evaluates XGBoost, Random Forest, and Logistic Regression
models for predicting emotional_state. Selects best model via CV.
"""

import numpy as np
import pandas as pd
import warnings
import os
import joblib
from typing import Tuple, Dict, Optional, Any

from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import get_logger, print_section

logger = get_logger("emotional_state_model")
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
CV_FOLDS = 5


def get_models() -> Dict[str, Any]:
    """Return candidate models for emotional state classification."""
    return {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def cross_validate_models(
    X: np.ndarray,
    y: np.ndarray
) -> Dict[str, float]:
    """
    Run 5-fold stratified cross-validation on all candidate models.
    Returns dict of model_name → mean weighted F1 score.
    """
    print_section("CROSS-VALIDATION — Emotional State Models")
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = {}

    for name, model in get_models().items():
        cv_scores = cross_val_score(
            model, X, y,
            cv=skf,
            scoring="f1_weighted",
            n_jobs=-1,
        )
        scores[name] = cv_scores.mean()
        print(f"  {name:25s} | CV F1 (weighted): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return scores


def tune_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBClassifier:
    """
    Fine-tune XGBoost hyperparameters via GridSearchCV.
    A focused grid to keep runtime manageable.
    """
    print_section("HYPERPARAMETER TUNING — XGBoost")
    param_grid = {
        "n_estimators":    [200, 300],
        "max_depth":       [4, 6],
        "learning_rate":   [0.05, 0.1],
        "subsample":       [0.8, 1.0],
        "colsample_bytree":[0.7, 0.9],
    }
    base = xgb.XGBClassifier(
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        base, param_grid,
        scoring="f1_weighted",
        cv=skf,
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    print(f"  Best params : {grid.best_params_}")
    print(f"  Best CV F1  : {grid.best_score_:.4f}")
    return grid.best_estimator_


def evaluate(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    label_names: Optional[list] = None,
    vis_dir: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate a fitted classifier on validation data.
    Prints classification report; optionally saves confusion matrix.
    """
    print_section("EVALUATION — Emotional State")
    y_pred = model.predict(X_val)

    acc    = accuracy_score(y_val, y_pred)
    f1_w   = f1_score(y_val, y_pred, average="weighted", zero_division=0)
    f1_mac = f1_score(y_val, y_pred, average="macro", zero_division=0)

    print(f"  Accuracy         : {acc:.4f}")
    print(f"  Weighted F1      : {f1_w:.4f}")
    print(f"  Macro F1         : {f1_mac:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_val, y_pred, target_names=label_names,
                                zero_division=0))

    if vis_dir:
        _save_confusion_matrix(y_val, y_pred, label_names, vis_dir)

    return {"accuracy": acc, "f1_weighted": f1_w, "f1_macro": f1_mac}


def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[list],
    vis_dir: str,
) -> None:
    """Save a heatmap confusion matrix to visualizations/."""
    os.makedirs(vis_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels or "auto",
        yticklabels=labels or "auto",
        ax=ax,
    )
    ax.set_title("Confusion Matrix — Emotional State Prediction", fontsize=14, pad=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    plt.tight_layout()
    out = os.path.join(vis_dir, "confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved → {out}")


# ─── Main training function ───────────────────────────────────────────────────
def train_emotional_state_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    label_names: Optional[list] = None,
    vis_dir: Optional[str] = None,
    models_dir: Optional[str] = None,
) -> Tuple[Any, Dict]:
    """
    Full training pipeline for emotional state classification.

    Steps:
      1. Cross-validate all candidate models.
      2. Tune the best-performing XGBoost model.
      3. Evaluate on holdout validation set.
      4. Save model to disk.

    Returns:
        best_model, metrics_dict
    """
    print_section("TRAINING — Emotional State Model (Part 1)")

    # Step 1: Cross-validate
    cv_scores = cross_validate_models(X_train, y_train)
    best_name  = max(cv_scores, key=cv_scores.get)
    print(f"\n  Best candidate by CV: {best_name} (F1={cv_scores[best_name]:.4f})")

    # Step 2: Tune XGBoost (primary model regardless of CV ranking,
    #         because it handles noisy tabular + text well)
    best_model = tune_xgboost(X_train, y_train)

    # Step 3: Final fit on full training split
    best_model.fit(X_train, y_train)

    # Step 4: Evaluate
    metrics = evaluate(best_model, X_val, y_val, label_names, vis_dir)

    # Step 5: Persist
    if models_dir:
        os.makedirs(models_dir, exist_ok=True)
        path = os.path.join(models_dir, "emotional_state_model.joblib")
        joblib.dump(best_model, path)
        logger.info(f"Model saved → {path}")

    return best_model, metrics

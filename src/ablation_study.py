"""
ablation_study.py — Part 6: Text-Only vs Text+Metadata Comparison
==================================================================
Trains two versions of the model and compares their performance
to quantify the contribution of metadata features.
"""

import numpy as np
import pandas as pd
import os
import warnings
from typing import Optional, Tuple, Dict

import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import get_logger, print_section

logger = get_logger("ablation_study")
warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def _build_xgb(n_classes: int) -> xgb.XGBClassifier:
    """Shared XGBoost config kept identical between both models."""
    return xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )


def run_ablation_study(
    X_train_full: np.ndarray,     # Text + Metadata features
    X_val_full:   np.ndarray,
    X_train_text: np.ndarray,     # Text-only features
    X_val_text:   np.ndarray,
    y_train: np.ndarray,
    y_val:   np.ndarray,
    label_names: Optional[list] = None,
    vis_dir: Optional[str] = None,
) -> Dict:
    """
    Train both model variants and measure the impact of metadata.

    Arguments
    ---------
    X_train_full / X_val_full : feature matrices with ALL features
    X_train_text / X_val_text : feature matrices with ONLY text features
    y_train / y_val           : target arrays

    Returns
    -------
    dict with performance metrics for both variants
    """
    print_section("ABLATION STUDY (Part 6) — Text-Only vs Text+Metadata")

    n_classes = len(np.unique(y_train))

    # ── Model A: Text only ────────────────────────────────────────
    model_a = _build_xgb(n_classes)
    model_a.fit(X_train_text, y_train)
    y_pred_a = model_a.predict(X_val_text)

    acc_a = accuracy_score(y_val, y_pred_a)
    f1_a  = f1_score(y_val, y_pred_a, average="weighted", zero_division=0)

    print(f"\n  Model A — Text-only features")
    print(f"    Feature shape : {X_train_text.shape[1]} features")
    print(f"    Accuracy      : {acc_a:.4f}")
    print(f"    Weighted F1   : {f1_a:.4f}")
    print(f"\n    Classification Report (Text-only):")
    print(classification_report(y_val, y_pred_a, target_names=label_names,
                                zero_division=0))

    # ── Model B: Text + Metadata ───────────────────────────────────
    model_b = _build_xgb(n_classes)
    model_b.fit(X_train_full, y_train)
    y_pred_b = model_b.predict(X_val_full)

    acc_b = accuracy_score(y_val, y_pred_b)
    f1_b  = f1_score(y_val, y_pred_b, average="weighted", zero_division=0)

    print(f"\n  Model B — Text + Metadata features")
    print(f"    Feature shape : {X_train_full.shape[1]} features")
    print(f"    Accuracy      : {acc_b:.4f}")
    print(f"    Weighted F1   : {f1_b:.4f}")
    print(f"\n    Classification Report (Text+Metadata):")
    print(classification_report(y_val, y_pred_b, target_names=label_names,
                                zero_division=0))

    # ── Summary ───────────────────────────────────────────────────
    delta_acc = acc_b - acc_a
    delta_f1  = f1_b  - f1_a
    direction = "improved" if delta_f1 > 0 else "decreased"

    print(f"\n  ── Comparison Summary ──────────────────────────────────────")
    print(f"  Accuracy change  : {'+'if delta_acc>=0 else ''}{delta_acc:.4f}")
    print(f"  Weighted F1 change: {'+'if delta_f1>=0 else ''}{delta_f1:.4f}")
    print(f"\n  Adding metadata {direction} Weighted F1 by {abs(delta_f1)*100:.2f}%")

    if delta_f1 > 0:
        print("  → Metadata features provide genuine additional signal beyond text.")
    else:
        print("  → Text features are sufficient; metadata adds marginal value here.")

    # Per-class comparison
    if label_names:
        per_class_a = f1_score(y_val, y_pred_a, average=None, zero_division=0)
        per_class_b = f1_score(y_val, y_pred_b, average=None, zero_division=0)
        print(f"\n  Per-class F1 comparison:")
        for i, cls in enumerate(label_names):
            if i < len(per_class_a) and i < len(per_class_b):
                d = per_class_b[i] - per_class_a[i]
                print(f"    {cls:20s} A={per_class_a[i]:.3f}  B={per_class_b[i]:.3f}  delta={d:+.3f}")

    if vis_dir:
        _save_ablation_chart(
            label_names or [str(i) for i in np.unique(y_val)],
            y_val, y_pred_a, y_pred_b,
            acc_a, acc_b, f1_a, f1_b,
            vis_dir,
        )

    return {
        "text_only_accuracy": acc_a,
        "text_only_f1": f1_a,
        "full_accuracy": acc_b,
        "full_f1": f1_b,
        "accuracy_gain": delta_acc,
        "f1_gain": delta_f1,
    }


def _save_ablation_chart(
    labels: list,
    y_val: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    acc_a: float, acc_b: float,
    f1_a:  float, f1_b:  float,
    vis_dir: str,
) -> None:
    """Grouped bar chart comparing text-only vs full model."""
    os.makedirs(vis_dir, exist_ok=True)

    per_class_a = f1_score(y_val, y_pred_a, average=None, zero_division=0,
                           labels=sorted(set(y_val)))
    per_class_b = f1_score(y_val, y_pred_b, average=None, zero_division=0,
                           labels=sorted(set(y_val)))

    n = len(per_class_a)
    clipped_labels = labels[:n]

    x = np.arange(n + 2)  # +2 for Accuracy and Weighted F1 overall
    width = 0.35

    metric_a = list(per_class_a) + [acc_a, f1_a]
    metric_b = list(per_class_b) + [acc_b, f1_b]
    x_labels = clipped_labels + ["OVERALL\nAccuracy", "OVERALL\nWeighted F1"]

    fig, ax = plt.subplots(figsize=(max(14, n * 1.5 + 3), 7))
    rects1 = ax.bar(x - width/2, metric_a, width, label="Model A: Text-only",
                    color="#1976D2", alpha=0.85, edgecolor="white")
    rects2 = ax.bar(x + width/2, metric_b, width, label="Model B: Text+Metadata",
                    color="#FF7043", alpha=0.85, edgecolor="white")

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Ablation Study — Text-Only vs Text+Metadata (XGBoost)", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    def _label_bars(rects):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}",
                        xy=(rect.get_x() + rect.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7)

    _label_bars(rects1)
    _label_bars(rects2)

    plt.tight_layout()
    out = os.path.join(vis_dir, "ablation_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Ablation comparison chart saved → {out}")

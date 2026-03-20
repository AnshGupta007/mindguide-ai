"""
uncertainty.py — Part 4: Confidence Scores & Uncertain Flags
=============================================================
Computes per-prediction confidence scores using:
  - Max predicted probability
  - Normalised Shannon entropy across class probabilities
  - Flag rules (short text, conflict, close-call probabilities)
"""

import numpy as np
import pandas as pd
import os
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import get_logger, confidence_score, normalised_entropy

logger = get_logger("uncertainty")

UNCERTAIN_THRESHOLD = 0.45   # below this → flag as uncertain


def compute_state_confidence(probas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute confidence scores for emotional state predictions.

    Returns:
        confidences  : array of shape (n,) in [0,1]
        entropies    : array of shape (n,) in [0,1]
    """
    confidences = np.array([confidence_score(p) for p in probas])
    entropies   = np.array([normalised_entropy(p) for p in probas])
    return confidences, entropies


def compute_intensity_confidence(probas: Optional[np.ndarray],
                                 y_pred: np.ndarray) -> np.ndarray:
    """
    Compute confidence for intensity predictions.
    Falls back to a simple heuristic when probas are not available
    (e.g., regression approach).
    """
    if probas is not None and probas.shape[1] > 1:
        return np.array([confidence_score(p) for p in probas])
    # Regression fallback: confidence inversely proportional to
    # distance from the nearest integer (0 = exactly on integer → high conf)
    frac = np.abs(y_pred - np.round(y_pred))
    return np.clip(1.0 - 2 * frac, 0.3, 1.0)


def compute_combined_confidence(
    state_conf: np.ndarray,
    intensity_conf: np.ndarray,
    mode: str = "mean",
) -> np.ndarray:
    """
    Combine state and intensity confidence scores.

    mode options:
      "mean" — arithmetic mean (balances both)
      "min"  — conservative lower bound (safer for flagging)
    """
    if mode == "min":
        return np.minimum(state_conf, intensity_conf)
    return (state_conf + intensity_conf) / 2.0


def compute_uncertain_flag(
    combined_conf: np.ndarray,
    is_short_text: np.ndarray,
    contradictory: np.ndarray,
    state_probas: Optional[np.ndarray],
    threshold: float = UNCERTAIN_THRESHOLD,
) -> np.ndarray:
    """
    Mark a prediction as uncertain (1) if ANY of the following is true:
      1. Combined confidence < threshold
      2. Text is too short to be informative
      3. Input has contradictory signals
      4. Top-2 class probabilities are very close (< 0.10 difference)

    The top-2 closeness check catches cases where the model is genuinely
    confused between two plausible states — even if the max prob is OK.
    """
    n = len(combined_conf)
    flags = np.zeros(n, dtype=int)

    # Rule 1: Low confidence
    flags[combined_conf < threshold] = 1

    # Rule 2: Short/uninformative text
    flags[is_short_text.astype(bool)] = 1

    # Rule 3: Contradictory input signals
    flags[contradictory.astype(bool)] = 1

    # Rule 4: Top-2 probabilities very close (genuine ambiguity)
    if state_probas is not None and state_probas.shape[1] >= 2:
        top2 = np.sort(state_probas, axis=1)[:, -2:]
        close = (top2[:, 1] - top2[:, 0]) < 0.10
        flags[close] = 1

    return flags


def full_uncertainty_pipeline(
    state_probas: np.ndarray,
    intensity_probas: Optional[np.ndarray],
    intensity_pred: np.ndarray,
    is_short_text: np.ndarray,
    contradictory: np.ndarray,
    vis_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run the complete uncertainty estimation:
      1. Compute per-model confidences.
      2. Combine them.
      3. Compute uncertain flags.
      4. Print stats.
      5. Save confidence distribution plot.

    Returns:
        combined_confidence (array), uncertain_flag (array)
    """
    logger.info("Computing uncertainty scores...")

    # 1. State model confidence
    state_conf, state_entropy = compute_state_confidence(state_probas)

    # 2. Intensity confidence
    int_conf = compute_intensity_confidence(intensity_probas, intensity_pred)

    # 3. Combined
    combined = compute_combined_confidence(state_conf, int_conf, mode="mean")

    # 4. Flags
    flags = compute_uncertain_flag(
        combined, is_short_text, contradictory, state_probas
    )

    # 5. Statistics
    n_uncertain = int(flags.sum())
    print(f"\n  Uncertainty Statistics:")
    print(f"    Total predictions      : {len(combined)}")
    print(f"    Uncertain predictions  : {n_uncertain} ({100*n_uncertain/len(combined):.1f}%)")
    print(f"    Mean confidence        : {combined.mean():.4f}")
    print(f"    Min  confidence        : {combined.min():.4f}")
    print(f"    Max  confidence        : {combined.max():.4f}")
    print(f"    Std  confidence        : {combined.std():.4f}")

    if vis_dir:
        _save_confidence_distribution(combined, flags, vis_dir)

    return np.round(combined, 4), flags


def _save_confidence_distribution(
    confidence: np.ndarray,
    flags: np.ndarray,
    vis_dir: str,
) -> None:
    """Save histogram of confidence scores, coloured by uncertain flag."""
    os.makedirs(vis_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: histogram
    ax = axes[0]
    ax.hist(confidence[flags == 0], bins=25, color="#4CAF50", alpha=0.75,
            label="Certain (flag=0)", edgecolor="white")
    ax.hist(confidence[flags == 1], bins=25, color="#F44336", alpha=0.75,
            label="Uncertain (flag=1)", edgecolor="white")
    ax.axvline(UNCERTAIN_THRESHOLD, color="#212121", linestyle="--",
               linewidth=1.5, label=f"Threshold ({UNCERTAIN_THRESHOLD})")
    ax.set_title("Confidence Score Distribution", fontsize=13)
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Count")
    ax.legend()

    # Right: pie chart of certainty
    ax2 = axes[1]
    n_certain   = int((flags == 0).sum())
    n_uncertain = int((flags == 1).sum())
    ax2.pie([n_certain, n_uncertain],
            labels=[f"Certain\n(n={n_certain})", f"Uncertain\n(n={n_uncertain})"],
            colors=["#4CAF50", "#F44336"],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=2))
    ax2.set_title("Certain vs Uncertain Predictions", fontsize=13)

    plt.suptitle("MindGuide AI — Uncertainty Analysis", fontsize=15, y=1.02)
    plt.tight_layout()

    out = os.path.join(vis_dir, "confidence_distribution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confidence distribution chart saved → {out}")

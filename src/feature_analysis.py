"""
feature_analysis.py — Part 5: Feature Importance Analysis
==========================================================
Extracts and visualises feature importance from the trained XGBoost
model. Separates text-feature vs metadata-feature contributions.
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.utils import get_logger, print_section

logger = get_logger("feature_analysis")


def _get_importance_df(model, feature_names: List[str]) -> pd.DataFrame:
    """Extract feature importances from an XGBoost model into a DataFame."""
    try:
        importances = model.feature_importances_
    except AttributeError:
        logger.warning("Model has no feature_importances_. Skipping.")
        return pd.DataFrame(columns=["feature", "importance", "category"])

    if len(importances) != len(feature_names):
        # Truncate/pad to match
        min_len = min(len(importances), len(feature_names))
        importances   = importances[:min_len]
        feature_names = feature_names[:min_len]

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)

    # Tag each feature as text or metadata
    def _tag(name: str) -> str:
        if name.startswith("tfidf_"):
            return "tfidf"
        if name in ["char_count", "word_count", "avg_word_length",
                    "sentiment_polarity", "positive_word_count",
                    "negative_word_count", "exclamation_count",
                    "question_count", "has_negation"]:
            return "text_derived"
        return "metadata"

    df["category"] = df["feature"].apply(_tag)
    return df


def analyse_feature_importance(
    model,
    feature_names: List[str],
    vis_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Analyse feature importance of the trained model.
    Prints top-20 features and text/metadata contribution split.
    Saves bar chart and pie chart visualisations.
    """
    print_section("FEATURE IMPORTANCE ANALYSIS (Part 5)")

    df_imp = _get_importance_df(model, feature_names)
    if df_imp.empty:
        logger.warning("No importance data available.")
        return df_imp

    total_imp = df_imp["importance"].sum()

    # Group sums by category
    group_sums = df_imp.groupby("category")["importance"].sum()
    text_pct      = 100 * (group_sums.get("tfidf", 0) + group_sums.get("text_derived", 0)) / total_imp
    metadata_pct  = 100 * group_sums.get("metadata", 0) / total_imp

    print(f"\n  Total feature importance sum : {total_imp:.4f}")
    print(f"  Text features (TF-IDF + derived) contribution : {text_pct:.1f}%")
    print(f"  Metadata features contribution               : {metadata_pct:.1f}%")

    # Top 5 overall
    top5 = df_imp.head(5)
    print(f"\n  Top 5 most important features:")
    for _, row in top5.iterrows():
        print(f"    [{row['category']:15s}] {row['feature']:40s} {row['importance']:.4f}")

    # Top metadata features
    meta_df = df_imp[df_imp["category"] == "metadata"].head(5)
    print(f"\n  Top 5 metadata features:")
    for _, row in meta_df.iterrows():
        print(f"    {row['feature']:40s} {row['importance']:.4f}")

    if vis_dir:
        _save_importance_chart(df_imp, vis_dir, text_pct, metadata_pct)

    return df_imp


def _save_importance_chart(
    df_imp: pd.DataFrame,
    vis_dir: str,
    text_pct: float,
    metadata_pct: float,
) -> None:
    """Save top-20 feature importance bar chart + text/metadata pie chart."""
    os.makedirs(vis_dir, exist_ok=True)

    top20 = df_imp.head(20).copy()

    # Colour by category
    colour_map = {
        "tfidf":        "#1976D2",
        "text_derived": "#42A5F5",
        "metadata":     "#FF7043",
    }
    colours = top20["category"].map(colour_map).fillna("#90A4AE")

    fig, axes = plt.subplots(1, 2, figsize=(18, 8),
                             gridspec_kw={"width_ratios": [3, 1]})

    # ── Left: horizontal bar chart ──────────────────────────────────
    ax = axes[0]
    bars = ax.barh(top20["feature"][::-1], top20["importance"][::-1],
                   color=colours[::-1], edgecolor="white", height=0.7)
    ax.set_title("Top 20 Most Important Features", fontsize=14, pad=12)
    ax.set_xlabel("Feature Importance (Gain)", fontsize=12)
    ax.set_ylabel("")

    patches = [
        mpatches.Patch(color="#1976D2", label="TF-IDF (text)"),
        mpatches.Patch(color="#42A5F5", label="Text-derived"),
        mpatches.Patch(color="#FF7043", label="Metadata"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=10)
    ax.grid(axis="x", alpha=0.3)

    # ── Right: pie chart ────────────────────────────────────────────
    ax2 = axes[1]
    remaining_pct = max(0, 100 - text_pct - metadata_pct)
    sizes  = [text_pct, metadata_pct]
    labels = [f"Text\n{text_pct:.1f}%", f"Metadata\n{metadata_pct:.1f}%"]
    colors = ["#1976D2", "#FF7043"]
    ax2.pie(sizes, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=2))
    ax2.set_title("Text vs Metadata\nContribution", fontsize=13)

    plt.suptitle("MindGuide AI — Feature Importance Analysis", fontsize=16, y=1.01)
    plt.tight_layout()

    out = os.path.join(vis_dir, "feature_importance.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Feature importance chart saved → {out}")


def permutation_importance_analysis(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
) -> pd.DataFrame:
    """
    Compute sklearn permutation importance as an alternative to
    in-built feature importance (less biased for diverse feature types).
    """
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import f1_score

    print_section("PERMUTATION IMPORTANCE")

    def scorer(est, X, y):
        return f1_score(y, est.predict(X), average="weighted", zero_division=0)

    result = permutation_importance(
        model, X_val, y_val,
        n_repeats=n_repeats, random_state=42,
        scoring=scorer,
    )

    perm_df = pd.DataFrame({
        "feature":   feature_names[:len(result.importances_mean)],
        "importance": result.importances_mean,
        "std":        result.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    print(f"\n  Top 10 features by permutation importance:")
    print(perm_df.head(10).to_string(index=False))

    return perm_df

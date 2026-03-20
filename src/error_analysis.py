"""
error_analysis.py — Part 7: Deep Failure Case Analysis
=======================================================
Identifies, categorises, and provides detailed explanations
for misclassified examples from the validation set.
"""

import numpy as np
import pandas as pd
import os
import json
from typing import Optional, List, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import get_logger, print_section

logger = get_logger("error_analysis")

# Error category definitions
ERROR_CATEGORIES = [
    "ambiguous_text",
    "conflicting_signals",
    "short_vague_input",
    "noisy_label",
    "rare_class",
]


def categorise_error(row: pd.Series) -> str:
    """
    Assign an error category to a misclassified example based on
    observable signals in the data.

    Priority: conflicting signals > short text > rare class > ambiguous > noisy
    """
    text = str(row.get("journal_text", "")).lower()
    word_count  = len(text.split())
    is_short    = word_count < 5
    is_conflict = int(row.get("contradictory_input", 0)) == 1
    is_rare     = str(row.get("true_state", "")).lower() in {
        "melancholy", "elated", "serenity", "burnt_out", "indecisive"
    }

    if is_conflict:
        return "conflicting_signals"
    if is_short:
        return "short_vague_input"
    if is_rare:
        return "rare_class"

    # Compute crude ambiguity: positive and negative words both present
    from src.utils import count_positive_words, count_negative_words
    pos = count_positive_words(text)
    neg = count_negative_words(text)
    if pos > 0 and neg > 0 and abs(pos - neg) <= 1:
        return "ambiguous_text"

    return "noisy_label"


def collect_errors(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_intensity: np.ndarray,
    y_true_intensity: np.ndarray,
    state_probas: np.ndarray,
    label_names: Optional[list] = None,
) -> pd.DataFrame:
    """
    Build a DataFrame of misclassified examples with analysis metadata.
    """
    misclassified_mask = y_true != y_pred

    # Reset index on val_df to align with numpy arrays
    val_df = val_df.reset_index(drop=True)

    error_df = val_df[misclassified_mask].copy()
    error_df["true_state"]     = y_true[misclassified_mask]
    error_df["predicted_state"] = y_pred[misclassified_mask]
    error_df["true_intensity"]      = y_true_intensity[misclassified_mask]
    error_df["predicted_intensity"] = y_pred_intensity[misclassified_mask]

    # Map encoded back to labels if provided
    if label_names:
        error_df["true_state_name"]  = error_df["true_state"].apply(
            lambda x: label_names[int(x)] if int(x) < len(label_names) else str(x)
        )
        error_df["pred_state_name"]  = error_df["predicted_state"].apply(
            lambda x: label_names[int(x)] if int(x) < len(label_names) else str(x)
        )
    else:
        error_df["true_state_name"] = error_df["true_state"]
        error_df["pred_state_name"] = error_df["predicted_state"]

    # Confidence of the wrong prediction
    idx = np.where(misclassified_mask)[0]
    error_df["confidence"] = [
        float(np.max(state_probas[i])) for i in idx
    ]

    error_df["error_category"] = error_df.apply(categorise_error, axis=1)

    logger.info(f"Total misclassified: {len(error_df)} / {len(y_true)}")
    return error_df.reset_index(drop=True)


def generate_error_report(
    error_df: pd.DataFrame,
    n_cases: int = 10,
    vis_dir: Optional[str] = None,
) -> str:
    """
    Generate a rich, human-readable error analysis report.
    Returns the report as a formatted string (also printed).
    """
    print_section("ERROR ANALYSIS (Part 7)")

    cat_counts = error_df["error_category"].value_counts()
    print(f"\n  Error category distribution:")
    for cat, cnt in cat_counts.items():
        print(f"    {cat:25s}: {cnt} ({100*cnt/len(error_df):.1f}%)")

    lines: List[str] = []
    lines.append("# MindGuide AI — Error Analysis Report\n")
    lines.append(f"Total misclassified: {len(error_df)}\n")
    lines.append("## Error Category Distribution\n")
    for cat, cnt in cat_counts.items():
        lines.append(f"- **{cat}**: {cnt} ({100*cnt/len(error_df):.1f}%)\n")
    lines.append("\n---\n")
    lines.append("## Detailed Failure Cases\n")

    # Select diverse cases — at least 2 from each main category
    selected: List[int] = []
    for cat in ERROR_CATEGORIES:
        subset = error_df[error_df["error_category"] == cat].index.tolist()
        pick   = min(2, len(subset))
        selected.extend(subset[:pick])

    # Fill up to n_cases from remaining errors
    remaining = [i for i in error_df.index.tolist() if i not in selected]
    selected   = list(dict.fromkeys(selected + remaining))[:n_cases]

    for case_num, idx in enumerate(selected, 1):
        row = error_df.loc[idx]
        text = str(row.get("journal_text", "N/A"))
        true_s  = str(row.get("true_state_name", row.get("true_state", "?")))
        pred_s  = str(row.get("pred_state_name", row.get("predicted_state", "?")))
        true_i  = row.get("true_intensity", "?")
        pred_i  = row.get("predicted_intensity", "?")
        conf    = row.get("confidence", 0)
        cat     = row.get("error_category", "unknown")
        stress  = row.get("stress_level",  "?")
        energy  = row.get("energy_level",  "?")
        sleep   = row.get("sleep_hours",   "?")
        tod     = row.get("time_of_day",   "?")
        ambience= row.get("ambience_type", "?")
        rid     = row.get("id", idx)

        why, fix = _generate_why_and_fix(row, true_s, pred_s, cat, text)

        block = f"""
### Case #{case_num}
| Field | Value |
|---|---|
| **ID** | {rid} |
| **Journal Text** | *"{text[:120]}{'...' if len(text)>120 else ''}"* |
| **Metadata** | sleep={sleep}h, stress={stress}, energy={energy}, time={tod}, ambience={ambience} |
| **True Label** | emotional_state=`{true_s}`, intensity=`{true_i}` |
| **Predicted** | emotional_state=`{pred_s}`, intensity=`{pred_i}` |
| **Confidence** | {conf:.3f} |
| **Error Category** | `{cat}` |

**Why Model Failed:** {why}

**Suggested Improvement:** {fix}

---"""
        lines.append(block)
        # Also print to console
        print(f"\n  Case #{case_num}: true={true_s}, predicted={pred_s}, conf={conf:.3f}, category={cat}")
        print(f"    Text: {text[:80]}{'...' if len(text)>80 else ''}")

    report = "\n".join(lines)

    if vis_dir:
        _save_error_chart(error_df, vis_dir)

    return report


def _generate_why_and_fix(
    row: pd.Series,
    true_state: str,
    pred_state: str,
    category: str,
    text: str,
) -> Tuple[str, str]:
    """Generate human reasoning for why the model failed and how to fix it."""
    stress = float(row.get("stress_level", 5))
    energy = float(row.get("energy_level", 5))
    sleep  = float(row.get("sleep_hours", 7))

    explanations = {
        "ambiguous_text": (
            f"The journal entry contains mixed emotional vocabulary — both positive and "
            f"negative words are present, making it genuinely ambiguous. The model "
            f"predicted '{pred_state}' because it may have found more surface-level "
            f"positive/negative word signals, but the true state '{true_state}' requires "
            f"deeper semantic understanding of the context.",
            "Use contextualised embeddings (e.g., sentence-transformers) rather than "
            "bag-of-words TF-IDF, which cannot capture the semantic nuance of mixed-tense "
            "or conditional language. Also apply multi-label soft predictions to handle ambiguity."
        ),
        "conflicting_signals": (
            f"The text signals one emotional state while the metadata tells a different story. "
            f"stress={stress}, energy={energy}, sleep={sleep}h are inconsistent with the "
            f"language used in the journal. The model weighted text features more strongly "
            f"and predicted '{pred_state}', missing the physiological signals pointing to '{true_state}'.",
            "Implement a conflict-aware attention mechanism that explicitly detects "
            "text-metadata disagreements and adjusts feature weights accordingly. "
            "Flag these cases for human follow-up or use an ensemble with separate "
            "text-only and metadata-only models, then combine with conflict-aware weighting."
        ),
        "short_vague_input": (
            f"The journal entry is very short (< 5 words): '{text}'. There is insufficient "
            f"text information for the model to make a confident determination. The prediction "
            f"'{pred_state}' is essentially a guess driven mainly by metadata, which may "
            f"not fully capture the nuance of '{true_state}'.",
            "For short-text inputs: (1) give much higher weight to demographic and physiological "
            "metadata features, (2) use a separate 'short-text model' trained specifically on "
            "minimal-text inputs, (3) always flag these as uncertain and request more detail "
            "from the user via a follow-up prompt."
        ),
        "noisy_label": (
            f"This appears to be a labelling inconsistency. The predicted '{pred_state}' "
            f"seems plausible given the text and metadata (stress={stress}, energy={energy}). "
            f"There may be a human annotation error or the true emotional state label reflects "
            f"temporal complexity (e.g., transitioning between states) that a single label "
            f"cannot capture. The model is arguably making a reasonable prediction.",
            "Implement label smoothing during training to reduce overconfidence on potentially "
            "noisy labels. Use inter-annotator agreement metrics to identify consistently "
            "mislabelled examples and clean the dataset. Consider multi-label annotation."
        ),
        "rare_class": (
            f"The true state '{true_state}' appears infrequently in the training data, "
            f"causing the model to underperform on these samples. The model defaults to the "
            f"more common '{pred_state}' because it has seen more training examples for it.",
            "Apply class-weighted loss (class_weight='balanced') or oversample rare classes "
            "with SMOTE. Collect more training examples for under-represented emotional states. "
            "Consider hierarchical classification: first predict broad category, then fine-grained state."
        ),
    }

    why, fix = explanations.get(
        category,
        (f"The model predicted '{pred_state}' instead of '{true_state}'. "
         "The failure mechanism is unclear for this case.",
         "Investigate this example manually and add it to a curated hard-example training set.")
    )
    return why, fix


def _save_error_chart(error_df: pd.DataFrame, vis_dir: str) -> None:
    """Save error category pie chart and confidence histogram for errors."""
    os.makedirs(vis_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Pie: error categories
    cat_counts = error_df["error_category"].value_counts()
    palette = ["#EF5350", "#FF7043", "#FFA726", "#FFCA28", "#66BB6A"]
    axes[0].pie(
        cat_counts.values,
        labels=cat_counts.index,
        colors=palette[:len(cat_counts)],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2),
    )
    axes[0].set_title("Error Category Distribution", fontsize=13)

    # Histogram: confidence of wrong predictions
    axes[1].hist(error_df["confidence"], bins=20, color="#EF5350", alpha=0.85,
                 edgecolor="white")
    axes[1].set_title("Confidence of Incorrect Predictions", fontsize=13)
    axes[1].set_xlabel("Model Confidence")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("MindGuide AI — Error Analysis", fontsize=15)
    plt.tight_layout()
    out = os.path.join(vis_dir, "error_analysis_plots.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Error analysis chart saved → {out}")

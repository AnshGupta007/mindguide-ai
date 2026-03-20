"""
main.py — MindGuide AI — Full Pipeline Orchestrator
=====================================================
Run this script to execute the complete pipeline end-to-end:
  1. Load and preprocess data
  2. Engineer features
  3. Train emotional state model (Part 1)
  4. Train intensity model (Part 2)
  5. Decision engine (Part 3)
  6. Uncertainty estimation (Part 4)
  7. Feature importance analysis (Part 5)
  8. Ablation study (Part 6)
  9. Error analysis (Part 7)
  10. Robustness tests (Part 9)
  11. Message generation (Part 10)
  12. Save predictions.csv and all artefacts

Usage:
    python main.py

Data directory: one level up from this file (the parent folder containing
                train.xlsx and test.xlsx).
"""

import os, sys, warnings, time
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

# ── Path setup: src/ and api/ are siblings of this file ───────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = BASE_DIR   # train.xlsx and test.xlsx are in the same folder as main.py
VIS_DIR   = os.path.join(BASE_DIR, "visualizations")
MODELS_DIR = os.path.join(BASE_DIR, "models")


sys.path.insert(0, BASE_DIR)

# ── Source imports ─────────────────────────────────────────────────────────────
from src.utils import print_section, ensure_dir
from src.data_preprocessing import (
    load_train_test, explore_data, preprocess
)
from src.feature_engineering import FeaturePipeline
from src.emotional_state_model import train_emotional_state_model
from src.intensity_model import train_intensity_model, predict_intensity
from src.decision_engine import apply_decision_engine
from src.uncertainty import full_uncertainty_pipeline
from src.feature_analysis import analyse_feature_importance
from src.ablation_study import run_ablation_study
from src.error_analysis import collect_errors, generate_error_report
from src.robustness import run_all_robustness_tests
from src.message_generator import generate_messages_for_df


def make_visualizations(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_val_state: np.ndarray,
    y_pred_state: np.ndarray,
    y_val_int: np.ndarray,
    y_pred_int: np.ndarray,
    label_names: list,
    state_probas: np.ndarray,
    uncertainty_scores: np.ndarray,
    uncertain_flags: np.ndarray,
    vis_dir: str,
) -> None:
    """Create all additional visualisations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    ensure_dir(vis_dir)

    # ── 1. Class distribution ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    state_counts = train_df["emotional_state"].value_counts()
    axes[0].bar(range(len(state_counts)), state_counts.values,
                color="#1976D2", edgecolor="white", alpha=0.85)
    axes[0].set_xticks(range(len(state_counts)))
    axes[0].set_xticklabels(state_counts.index, rotation=45, ha="right", fontsize=9)
    axes[0].set_title("Emotional State Distribution (Train Set)", fontsize=13)
    axes[0].set_xlabel("State"); axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", alpha=0.3)

    int_counts = train_df["intensity"].value_counts().sort_index()
    axes[1].bar(int_counts.index, int_counts.values,
                color="#FF7043", edgecolor="white", alpha=0.85, width=0.6)
    axes[1].set_title("Intensity Distribution (Train Set)", fontsize=13)
    axes[1].set_xlabel("Intensity (1–5)"); axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Training Data Distributions", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, "data_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── 2. Validation ground truth vs predictions ─────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if label_names:
        true_labels = [label_names[i] if i < len(label_names) else str(i)
                       for i in y_val_state]
        pred_labels = [label_names[i] if i < len(label_names) else str(i)
                       for i in y_pred_state]
    else:
        true_labels = [str(i) for i in y_val_state]
        pred_labels = [str(i) for i in y_pred_state]

    pd.Series(true_labels).value_counts().plot(
        kind="bar", ax=axes[0], color="#4CAF50", edgecolor="white", alpha=0.85
    )
    axes[0].set_title("True Emotional States (Val)", fontsize=12)
    axes[0].tick_params(axis="x", rotation=45)

    pd.Series(pred_labels).value_counts().plot(
        kind="bar", ax=axes[1], color="#1976D2", edgecolor="white", alpha=0.85
    )
    axes[1].set_title("Predicted Emotional States (Val)", fontsize=12)
    axes[1].tick_params(axis="x", rotation=45)

    plt.suptitle("Validation Set: True vs Predicted Distributions", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, "val_true_vs_predicted.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── 3. Intensity prediction accuracy ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    int_match = pd.crosstab(y_val_int, y_pred_int,
                            rownames=["True"], colnames=["Predicted"])
    sns.heatmap(int_match, annot=True, fmt="d", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Count"})
    ax.set_title("Intensity Confusion Matrix (Val)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, "intensity_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Additional visualisations saved to → {vis_dir}")


def run_pipeline():
    t0 = time.time()
    ensure_dir(VIS_DIR)
    ensure_dir(MODELS_DIR)

    # =========================================================================
    # STEP 0: Load data
    # =========================================================================
    print_section("STEP 0 — Data Loading")
    train_raw, test_raw = load_train_test(DATA_DIR)
    explore_data(train_raw, "TRAIN")
    explore_data(test_raw,  "TEST")

    # =========================================================================
    # STEP 1: Preprocessing
    # =========================================================================
    print_section("STEP 1 — Preprocessing")
    train_df, test_df, encoders, target_encoder = preprocess(train_raw, test_raw)
    label_names = list(target_encoder.classes_)
    print(f"  Emotional state classes: {label_names}")

    # =========================================================================
    # STEP 2: Feature Engineering
    # =========================================================================
    print_section("STEP 2 — Feature Engineering")

    # Train/validation split (stratified 80/20)
    from sklearn.model_selection import train_test_split
    y_state  = train_df["emotional_state_enc"].values
    y_int    = train_df["intensity"].values

    idx_tr, idx_val = train_test_split(
        np.arange(len(train_df)),
        test_size=0.20,
        stratify=y_state,
        random_state=42,
    )
    train_split = train_df.iloc[idx_tr].reset_index(drop=True)
    val_split   = train_df.iloc[idx_val].reset_index(drop=True)

    y_train_state = y_state[idx_tr]
    y_val_state   = y_state[idx_val]
    y_train_int   = y_int[idx_tr]
    y_val_int     = y_int[idx_val]

    # Fit feature pipeline on train split only
    pipeline = FeaturePipeline()
    X_train  = pipeline.fit_transform(train_split)
    X_val    = pipeline.transform(val_split)
    X_test   = pipeline.transform(test_df)

    # Text-only matrices for ablation study
    X_train_text = pipeline.fit_transform_text_only(train_split)
    X_val_text   = pipeline.transform_text_only(val_split)

    # Save pipeline
    pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    pipeline.save(pipeline_path)

    # =========================================================================
    # STEP 3: Emotional State Model (Part 1)
    # =========================================================================
    state_model, state_metrics = train_emotional_state_model(
        X_train, y_train_state,
        X_val,   y_val_state,
        label_names=label_names,
        vis_dir=VIS_DIR,
        models_dir=MODELS_DIR,
    )

    y_pred_val_state = state_model.predict(X_val)
    state_probas_val = state_model.predict_proba(X_val)

    # =========================================================================
    # STEP 4: Intensity Model (Part 2)
    # =========================================================================
    int_model, int_approach, int_metrics = train_intensity_model(
        X_train, y_train_int,
        X_val,   y_val_int,
        models_dir=MODELS_DIR,
    )

    y_pred_val_int, int_probas_val = predict_intensity(
        int_model, int_approach, X_val
    )

    # =========================================================================
    # STEP 5: Uncertainty Estimation (Part 4)
    # =========================================================================
    print_section("STEP 5 — Uncertainty Estimation (Part 4)")
    val_conf, val_flags = full_uncertainty_pipeline(
        state_probas=state_probas_val,
        intensity_probas=int_probas_val,
        intensity_pred=y_pred_val_int,
        is_short_text=val_split["is_short_text"].values,
        contradictory=val_split["contradictory_input"].values,
        vis_dir=VIS_DIR,
    )

    # =========================================================================
    # STEP 6: Feature Importance (Part 5)
    # =========================================================================
    print_section("STEP 6 — Feature Importance Analysis (Part 5)")
    feat_imp = analyse_feature_importance(
        model=state_model,
        feature_names=pipeline.feature_names,
        vis_dir=VIS_DIR,
    )

    # =========================================================================
    # STEP 7: Ablation Study (Part 6)
    # =========================================================================
    ablation_metrics = run_ablation_study(
        X_train_full=X_train,       X_val_full=X_val,
        X_train_text=X_train_text,  X_val_text=X_val_text,
        y_train=y_train_state,      y_val=y_val_state,
        label_names=label_names,
        vis_dir=VIS_DIR,
    )

    # =========================================================================
    # STEP 8: Error Analysis (Part 7)
    # =========================================================================
    print_section("STEP 8 — Error Analysis (Part 7)")
    error_df = collect_errors(
        val_df           = val_split,
        y_true           = y_val_state,
        y_pred           = y_pred_val_state,
        y_pred_intensity = y_pred_val_int,
        y_true_intensity = y_val_int,
        state_probas     = state_probas_val,
        label_names      = label_names,
    )
    error_report = generate_error_report(error_df, n_cases=10, vis_dir=VIS_DIR)

    error_report_path = os.path.join(BASE_DIR, "ERROR_ANALYSIS.md")
    with open(error_report_path, "w", encoding="utf-8") as f:
        f.write(error_report)
    print(f"  Error report saved → {error_report_path}")

    # =========================================================================
    # STEP 9: Robustness Tests (Part 9)
    # =========================================================================
    run_all_robustness_tests(
        pipeline         = pipeline,
        state_model      = state_model,
        intensity_model  = int_model,
        intensity_approach = int_approach,
        num_med          = encoders["numeric_medians"],
        cat_mode         = encoders["categorical_modes"],
        encoders         = encoders,
        label_names      = label_names,
    )

    # =========================================================================
    # STEP 10: Predict on Test Set (Final)
    # =========================================================================
    print_section("STEP 10 — Test Set Predictions")

    y_test_state = state_model.predict(X_test)
    test_state_probas = state_model.predict_proba(X_test)
    y_test_int, test_int_probas = predict_intensity(int_model, int_approach, X_test)

    test_conf, test_flags = full_uncertainty_pipeline(
        state_probas   = test_state_probas,
        intensity_probas = test_int_probas,
        intensity_pred = y_test_int,
        is_short_text  = test_df["is_short_text"].values,
        contradictory  = test_df["contradictory_input"].values,
        vis_dir=None,
    )

    # =========================================================================
    # STEP 11: Decision Engine (Part 3)
    # =========================================================================
    print_section("STEP 11 — Decision Engine (Part 3)")
    pred_df = test_df[["id", "journal_text", "stress_level",
                        "energy_level", "sleep_hours", "time_of_day"]].copy()
    pred_df["predicted_state"]     = [label_names[i] if i < len(label_names)
                                       else str(i) for i in y_test_state]
    pred_df["predicted_intensity"] = y_test_int
    pred_df["confidence"]          = test_conf
    pred_df["uncertain_flag"]      = test_flags

    pred_df = apply_decision_engine(pred_df)

    # =========================================================================
    # STEP 12: Message Generation (Part 10)
    # =========================================================================
    print_section("STEP 12 — Message Generation (Part 10)")
    pred_df["personalised_message"] = generate_messages_for_df(pred_df)

    # Show a sample
    sample = pred_df[["id", "predicted_state", "predicted_intensity",
                       "what_to_do", "when_to_do",
                       "confidence", "uncertain_flag",
                       "personalised_message"]].head(5)
    print("\n  Sample predictions (first 5 rows):")
    print(sample.to_string(index=False))

    # =========================================================================
    # STEP 13: Save predictions.csv
    # =========================================================================
    print_section("STEP 13 — Saving Outputs")

    final_cols = [
        "id", "predicted_state", "predicted_intensity",
        "confidence", "uncertain_flag",
        "what_to_do", "when_to_do",
        "personalised_message",
    ]
    output_df = pred_df[final_cols].copy()
    output_path = os.path.join(BASE_DIR, "predictions.csv")
    output_df.to_csv(output_path, index=False)
    print(f"\n  predictions.csv saved → {output_path}")
    print(f"  Rows: {len(output_df)}, Columns: {list(output_df.columns)}")

    # Save meta artefacts for API
    joblib.dump({
        "encoders":     encoders,
        "num_med":      encoders["numeric_medians"],
        "cat_mode":     encoders["categorical_modes"],
        "label_names":  label_names,
    }, os.path.join(MODELS_DIR, "encoders_meta.joblib"))

    # =========================================================================
    # STEP 14: Additional Visualisations
    # =========================================================================
    make_visualizations(
        train_df        = train_df,
        val_df          = val_split,
        y_val_state     = y_val_state,
        y_pred_state    = y_pred_val_state,
        y_val_int       = y_val_int,
        y_pred_int      = y_pred_val_int,
        label_names     = label_names,
        state_probas    = state_probas_val,
        uncertainty_scores = val_conf,
        uncertain_flags = val_flags,
        vis_dir         = VIS_DIR,
    )

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    elapsed = time.time() - t0
    print_section("PIPELINE COMPLETE")
    print(f"  Runtime                 : {elapsed:.1f}s")
    print(f"\n  Part 1 — Emotional State Model:")
    print(f"    Validation Accuracy   : {state_metrics['accuracy']:.4f}")
    print(f"    Validation F1 (wt)    : {state_metrics['f1_weighted']:.4f}")
    print(f"\n  Part 2 — Intensity Model:")
    print(f"    Approach chosen       : {int_approach}")
    print(f"    Validation Accuracy   : {int_metrics['final_accuracy']:.4f}")
    print(f"    Validation F1 (wt)    : {int_metrics['final_f1']:.4f}")
    print(f"\n  Part 5 — Feature Importance:")
    print(f"    Top feature           : {feat_imp.iloc[0]['feature'] if len(feat_imp) else 'N/A'}")
    print(f"\n  Part 6 — Ablation Study:")
    print(f"    Text-only F1          : {ablation_metrics['text_only_f1']:.4f}")
    print(f"    Text+Meta  F1         : {ablation_metrics['full_f1']:.4f}")
    print(f"    F1 gain from metadata : {ablation_metrics['f1_gain']:+.4f}")
    print(f"\n  Outputs:")
    print(f"    predictions.csv       : {output_path}")
    print(f"    ERROR_ANALYSIS.md     : {error_report_path}")
    print(f"    visualisations        : {VIS_DIR}")
    print(f"    models                : {MODELS_DIR}")
    print(f"\n  To start the API server:")
    print(f"    cd {BASE_DIR}")
    print(f"    uvicorn api.app:app --reload --port 8000")


if __name__ == "__main__":
    run_pipeline()

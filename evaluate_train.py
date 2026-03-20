import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")

# ── Path setup ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = BASE_DIR
MODELS_DIR = os.path.join(BASE_DIR, "models")
sys.path.insert(0, BASE_DIR)

from src.data_preprocessing import load_train_test, preprocess
from src.feature_engineering import FeaturePipeline
from src.intensity_model import predict_intensity
from src.utils import print_section

def evaluate_on_train():
    print_section("EVALUATE ON TRAINING DATA")
    
    # 1. Load Data
    print("Loading raw training data...")
    train_raw, _ = load_train_test(DATA_DIR)
    
    # 2. Preprocess
    print("Preprocessing training data...")
    # `preprocess` operates on both train and test. We just pass `train_raw` twice and ignore the second.
    train_df, _, _, target_encoder = preprocess(train_raw, train_raw)
    
    y_true_state = train_df["emotional_state_enc"].values
    y_true_int = train_df["intensity"].values
    label_names = list(target_encoder.classes_)
    
    # 3. Load Pipeline and Models
    print("Loading models and feature pipeline...")
    pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    if not os.path.exists(pipeline_path):
        print(f"Error: Could not find {pipeline_path}. Please run `main.py` first.")
        return
        
    pipeline = FeaturePipeline.load(pipeline_path)
    state_model = joblib.load(os.path.join(MODELS_DIR, "emotional_state_model.joblib"))
    int_model = joblib.load(os.path.join(MODELS_DIR, "intensity_model.joblib"))
    int_approach = joblib.load(os.path.join(MODELS_DIR, "intensity_approach.joblib"))
    
    # 4. Transform Data
    print("Applying feature pipeline...")
    X_train_full = pipeline.transform(train_df)
    
    # 5. Predict
    print("Generating predictions...")
    y_pred_state = state_model.predict(X_train_full)
    y_pred_int, _ = predict_intensity(int_model, int_approach, X_train_full)
    
    # 6. Calculate Metrics
    print("Calculating metrics...")
    
    # Emotional State Metrics
    state_acc = accuracy_score(y_true_state, y_pred_state)
    state_f1 = f1_score(y_true_state, y_pred_state, average="weighted")
    state_report = classification_report(y_true_state, y_pred_state, target_names=label_names)
    
    # Intensity Metrics
    int_acc = accuracy_score(y_true_int, y_pred_int)
    int_f1 = f1_score(y_true_int, y_pred_int, average="weighted")
    int_report = classification_report(y_true_int, y_pred_int)
    
    # Intensity Confusion Matrix
    int_cm = confusion_matrix(y_true_int, y_pred_int)
    
    # 7. Generate Evaluation Report
    report_md = f"""# Training Data Evaluation Report

This report evaluates the models on the **full training dataset** (100% of `train.xlsx`), whereas `main.py` uses an 80/20 train/validation split during the training phase. Note that due to training on 80% of this dataset, the metrics reported here are heavily influenced by data the model has already seen during its optimization.

## 1. Emotional State Classification
Predicts the user's emotional state from journaling reflection text and metadata.

* **Accuracy:** {state_acc:.4f}
* **F1-Score (Weighted):** {state_f1:.4f}

### Classification Report
```text
{state_report}
```

## 2. Intensity Classification
Predicts the intensity of the emotional state (1-5 scale).

* **Accuracy:** {int_acc:.4f}
* **F1-Score (Weighted):** {int_f1:.4f}
* **Intensity Approach Modeled:** {int_approach}

### Classification Report
```text
{int_report}
```

### Confusion Matrix
```text
{int_cm}
```
"""
    
    # Write report
    report_path = os.path.join(BASE_DIR, "TRAIN_EVALUATION.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
        
    print(f"\nEvaluation complete. Report saved to → {report_path}")

if __name__ == "__main__":
    evaluate_on_train()

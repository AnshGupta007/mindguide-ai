"""
data_preprocessing.py — Data Loading, Cleaning, and Preprocessing
==================================================================
Handles all data loading, cleaning, missing value imputation,
contradiction detection, and encoding for MindGuide AI.
"""

import re
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

from src.utils import get_logger, print_section, load_data

logger = get_logger("data_preprocessing")

# ─── Column definitions ───────────────────────────────────────────────────────
NUMERIC_COLS = ["sleep_hours", "energy_level", "stress_level", "duration_min"]
CATEGORICAL_COLS = ["ambience_type", "time_of_day", "previous_day_mood",
                    "face_emotion_hint", "reflection_quality"]
TEXT_COL = "journal_text"
TARGET_STATE = "emotional_state"
TARGET_INTENSITY = "intensity"
ID_COL = "id"

# Categories seen in training data (filled in after first load)
AMBIENCE_TYPES    = ["forest", "ocean", "rain", "mountain", "cafe", "unknown"]
TIME_OF_DAY_VALS  = ["morning", "afternoon", "evening", "night", "unknown"]
MOOD_VALS         = ["positive", "neutral", "negative", "unknown"]
FACE_EMOTION_VALS = ["happy", "neutral", "tense", "sad", "angry", "unknown"]
REFLECTION_LEVELS = ["high", "medium", "low", "unknown"]


# ─── Label encoders (fitted on train, applied to test) ───────────────────────
LABEL_ENCODERS: Dict[str, LabelEncoder] = {}


def _safe_lower(val) -> str:
    """Convert value to lowercased string; return 'unknown' if null."""
    if pd.isnull(val):
        return "unknown"
    return str(val).strip().lower()


# ─── Loading ─────────────────────────────────────────────────────────────────
def load_train_test(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train and test files from data_dir.
    Attempts both xlsx and csv formats.
    """
    logger.info(f"Loading data from: {data_dir}")
    for name, fname_xlsx, fname_csv in [
        ("train", "train.xlsx", "train.csv"),
        ("test",  "test.xlsx",  "test.csv"),
    ]:
        pass  # We'll do it below for actual return

    def try_load(base: str) -> pd.DataFrame:
        for ext in [".xlsx", ".xls", ".csv"]:
            path = os.path.join(data_dir, base + ext)
            if os.path.exists(path):
                logger.info(f"  Found: {path}")
                return load_data(path)
        raise FileNotFoundError(f"No file found for '{base}' in {data_dir}")

    train = try_load("train")
    test  = try_load("test")
    logger.info(f"Train shape: {train.shape}, Test shape: {test.shape}")
    return train, test


def explore_data(df: pd.DataFrame, name: str = "Data") -> None:
    """Print exploration summary for a dataset."""
    print_section(f"DATA EXPLORATION — {name}")
    print(f"Shape     : {df.shape}")
    print(f"Columns   : {list(df.columns)}")
    print(f"\nData types:")
    print(df.dtypes.to_string())
    print(f"\nMissing values:")
    miss = df.isnull().sum()
    print(miss[miss > 0].to_string() if miss.any() else "  None")
    if TARGET_STATE in df.columns:
        print(f"\nTarget (emotional_state) distribution:")
        print(df[TARGET_STATE].value_counts().to_string())
    if TARGET_INTENSITY in df.columns:
        print(f"\nTarget (intensity) distribution:")
        print(df[TARGET_INTENSITY].value_counts().to_string())
    print(f"\nSample rows:")
    print(df.head(3).to_string())


# ─── Text cleaning ───────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Clean journal text:
      - Lowercase
      - Remove non-ASCII characters
      - Collapse multiple spaces and strip
      - Keep punctuation relevant for sentiment (! ?)
    """
    if pd.isnull(text) or str(text).strip() == "":
        return "no reflection provided"
    text = str(text).lower()
    # Remove URLs
    text = re.sub(r"http\S+", "", text)
    # Keep letters, digits, spaces, and basic punctuation
    text = re.sub(r"[^a-z0-9 !?.,;'\-]", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "no reflection provided"


def is_short_text(text: str, threshold: int = 5) -> int:
    """Return 1 if cleaned text has fewer than threshold words."""
    return int(len(str(text).split()) < threshold)


# ─── Missing value handling ───────────────────────────────────────────────────
def fill_missing_values(df: pd.DataFrame,
                        numeric_medians: Optional[Dict] = None,
                        categorical_modes: Optional[Dict] = None
                        ) -> Tuple[pd.DataFrame, Dict, Dict]:
    """
    Impute missing values:
      - Numeric columns → median (fitted on train, applied to test)
      - Categorical columns → mode / "unknown"
      - Text column → "no reflection provided"
    Returns dataframe and dictionaries of computed fill values.
    """
    df = df.copy()

    if numeric_medians is None:
        numeric_medians = {}
    if categorical_modes is None:
        categorical_modes = {}

    # Numeric imputation
    for col in NUMERIC_COLS:
        if col not in df.columns:
            continue
        if col not in numeric_medians:
            # Compute and store median from current data (train)
            numeric_medians[col] = df[col].median()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(numeric_medians[col])

    # Categorical imputation
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        df[col] = df[col].apply(_safe_lower)
        if col not in categorical_modes:
            mode_vals = df[col][df[col] != "unknown"].mode()
            categorical_modes[col] = mode_vals.iloc[0] if len(mode_vals) > 0 else "unknown"
        df[col] = df[col].replace("unknown", categorical_modes[col])

    # Text imputation
    if TEXT_COL in df.columns:
        df[TEXT_COL] = df[TEXT_COL].apply(clean_text)

    logger.info("Missing values filled.")
    return df, numeric_medians, categorical_modes


# ─── Contradiction detection ──────────────────────────────────────────────────
POSITIVE_EMOTION_WORDS = {
    "amazing", "wonderful", "great", "happy", "joy", "peaceful", "bliss",
    "excited", "fantastic", "love", "grateful", "calm", "content", "hopeful",
    "thrilled", "energized", "refreshed", "clear", "light", "bright", "alive"
}


def detect_contradiction(row: pd.Series) -> int:
    """
    Flag a row as 1 if the journal text signals positive emotion
    but the metadata shows high stress AND low energy — a contradiction.
    Logic:
      - Positivity in text: many positive words, no negation
      - But stress_level >= 7 AND energy_level <= 3
    This mismatch suggests unreliable or complex input that needs
    careful handling.
    """
    text = str(row.get(TEXT_COL, "")).lower()
    pos_count = sum(1 for w in text.split() if w.strip(".,!?;:\"'") in POSITIVE_EMOTION_WORDS)
    stress = float(row.get("stress_level", 5))
    energy = float(row.get("energy_level", 5))
    word_count = len(text.split())
    pos_ratio = pos_count / max(word_count, 1)

    # Contradiction: text is quite positive BUT body signals are very negative
    if pos_ratio > 0.15 and stress >= 7 and energy <= 3:
        return 1
    return 0


def add_contradiction_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'contradictory_input' column to the dataframe."""
    df = df.copy()
    df["contradictory_input"] = df.apply(detect_contradiction, axis=1)
    n = df["contradictory_input"].sum()
    logger.info(f"Contradiction flags set: {n} rows ({100*n/len(df):.1f}%)")
    return df


def add_short_text_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'is_short_text' flag column."""
    df = df.copy()
    df["is_short_text"] = df[TEXT_COL].apply(is_short_text)
    n = df["is_short_text"].sum()
    logger.info(f"Short text flags set: {n} rows ({100*n/len(df):.1f}%)")
    return df


# ─── Categorical encoding ─────────────────────────────────────────────────────
def fit_label_encoders(df: pd.DataFrame) -> Dict[str, LabelEncoder]:
    """
    Fit label encoders on training data for each categorical column.
    Returns dict of fitted encoders.
    """
    encoders = {}
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        le.fit(df[col].astype(str))
        encoders[col] = le
        logger.info(f"  LabelEncoder fitted for '{col}': {list(le.classes_)}")
    return encoders


def apply_label_encoders(df: pd.DataFrame,
                         encoders: Dict[str, LabelEncoder]
                         ) -> pd.DataFrame:
    """
    Apply fitted label encoders to a dataframe.
    Unseen categories are mapped to 0 (fallback).
    """
    df = df.copy()
    for col, le in encoders.items():
        if col not in df.columns:
            continue
        col_clean = df[col].astype(str)
        # Map unseen to first seen class to avoid exceptions
        col_clean = col_clean.apply(
            lambda x: x if x in le.classes_ else le.classes_[0]
        )
        df[col + "_enc"] = le.transform(col_clean)
    return df


def encode_target(df: pd.DataFrame
                  ) -> Tuple[pd.DataFrame, Optional[LabelEncoder]]:
    """
    Encode emotional_state target column.
    Returns modified df and the fitted encoder.
    """
    if TARGET_STATE not in df.columns:
        return df, None
    df = df.copy()
    le = LabelEncoder()
    df[TARGET_STATE + "_enc"] = le.fit_transform(df[TARGET_STATE].astype(str))
    logger.info(f"Target classes: {list(le.classes_)}")
    return df, le


# ─── Full preprocessing pipeline ─────────────────────────────────────────────
def preprocess(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict, LabelEncoder]:
    """
    Full preprocessing pipeline.
    Fit on train, transform both train and test.

    Returns:
        train_clean, test_clean, encoders dict (with label encoders inside),
        target_label_encoder
    """
    print_section("PREPROCESSING")

    # 1. Fill missing values (fit on train)
    train_df, num_med, cat_mode = fill_missing_values(train_df)
    test_df, _, _ = fill_missing_values(test_df, num_med, cat_mode)

    # 2. Add flags
    train_df = add_contradiction_flag(train_df)
    train_df = add_short_text_flag(train_df)
    test_df  = add_contradiction_flag(test_df)
    test_df  = add_short_text_flag(test_df)

    # 3. Encode categorical columns
    cat_encoders = fit_label_encoders(train_df)
    train_df = apply_label_encoders(train_df, cat_encoders)
    test_df  = apply_label_encoders(test_df, cat_encoders)

    # 4. Encode target (train only)
    train_df, target_encoder = encode_target(train_df)

    logger.info(f"Preprocessed train shape: {train_df.shape}")
    logger.info(f"Preprocessed test shape:  {test_df.shape}")

    encoders = {
        "numeric_medians": num_med,
        "categorical_modes": cat_mode,
        "label_encoders": cat_encoders,
    }

    return train_df, test_df, encoders, target_encoder

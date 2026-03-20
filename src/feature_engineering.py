"""
feature_engineering.py — Feature Engineering for MindGuide AI
==============================================================
Extracts text features (TF-IDF + derived), metadata features,
and derived composite features. Combines into a final feature matrix.
"""

import re
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp
import joblib

from src.utils import (
    get_logger, count_positive_words, count_negative_words,
    has_negation, simple_sentiment
)

logger = get_logger("feature_engineering")

# ─── TF-IDF settings ──────────────────────────────────────────────────────────
TFIDF_MAX_FEATURES = 500
TFIDF_NGRAM_RANGE  = (1, 2)

# ─── Metadata encoded columns (created by preprocessing) ─────────────────────
META_NUM_COLS = [
    "sleep_hours", "energy_level", "stress_level", "duration_min"
]
META_CAT_ENC_COLS = [
    "ambience_type_enc", "time_of_day_enc", "previous_day_mood_enc",
    "face_emotion_hint_enc", "reflection_quality_enc"
]
FLAG_COLS = ["contradictory_input", "is_short_text"]


# ─── Text-derived features ────────────────────────────────────────────────────
def extract_text_features(texts: pd.Series) -> pd.DataFrame:
    """
    Derive numeric features from raw journal text:
      - char_count, word_count, avg_word_length
      - sentiment_polarity
      - positive_word_count, negative_word_count
      - exclamation_count, question_count
      - has_negation
    """
    feats = pd.DataFrame()
    texts = texts.fillna("").astype(str)

    feats["char_count"]       = texts.apply(len)
    feats["word_count"]       = texts.apply(lambda t: len(t.split()))
    feats["avg_word_length"]  = texts.apply(
        lambda t: np.mean([len(w) for w in t.split()]) if t.split() else 0.0
    )
    feats["sentiment_polarity"] = texts.apply(simple_sentiment)
    feats["positive_word_count"] = texts.apply(count_positive_words)
    feats["negative_word_count"] = texts.apply(count_negative_words)
    feats["exclamation_count"]  = texts.apply(lambda t: t.count("!"))
    feats["question_count"]     = texts.apply(lambda t: t.count("?"))
    feats["has_negation"]       = texts.apply(has_negation)

    return feats


# ─── TF-IDF features ─────────────────────────────────────────────────────────
def fit_tfidf(texts: pd.Series) -> TfidfVectorizer:
    """Fit a TF-IDF vectorizer on training texts."""
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=2,           # ignore very rare terms
        sublinear_tf=True,  # log-scaled TF
        strip_accents="unicode",
        analyzer="word",
    )
    vectorizer.fit(texts.fillna("").astype(str))
    logger.info(f"TF-IDF fitted: vocab size = {len(vectorizer.vocabulary_)}")
    return vectorizer


def transform_tfidf(texts: pd.Series, vectorizer: TfidfVectorizer) -> sp.csr_matrix:
    """Transform texts using a fitted TF-IDF vectorizer."""
    return vectorizer.transform(texts.fillna("").astype(str))


# ─── Derived composite features ───────────────────────────────────────────────
def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create meaningful composite features from metadata:

      stress_energy_ratio:  stress relative to energy — higher means more
                            overwhelmed relative to available resources.
      sleep_deficit:        deviation from ideal 8 hours. >0 = sleep deprived.
      is_night:             1 for evening/night sessions (different dynamics).
      wellbeing_score:      combined crude wellbeing estimate.
      urgency_score:        combined sense of urgency from stress + intensity.
    """
    df = df.copy()

    stress  = df.get("stress_level",  pd.Series([5] * len(df))).astype(float)
    energy  = df.get("energy_level",  pd.Series([5] * len(df))).astype(float)
    sleep   = df.get("sleep_hours",   pd.Series([7] * len(df))).astype(float)

    df["stress_energy_ratio"] = stress / (energy + 1.0)
    df["sleep_deficit"]       = (8.0 - sleep).clip(0, None)
    df["wellbeing_score"]     = (energy - stress + sleep) / 3.0

    # Night flag — useful since late-night sessions carry different context
    time_col = df.get("time_of_day", pd.Series(["unknown"] * len(df))).astype(str).str.lower()
    df["is_night"] = time_col.isin(["night", "evening"]).astype(int)

    return df


# ─── Assemble full feature matrix ────────────────────────────────────────────
class FeaturePipeline:
    """
    End-to-end feature pipeline that:
      1. Extracts text-derived features
      2. Fits/transforms TF-IDF
      3. Computes derived meta features
      4. Scales numeric + categorical metadata
      5. Concatenates everything into a dense feature matrix

    Usage:
        pipeline = FeaturePipeline()
        X_train = pipeline.fit_transform(train_df)
        X_test  = pipeline.transform(test_df)
    """

    def __init__(self) -> None:
        self.tfidf: Optional[TfidfVectorizer] = None
        self.scaler: Optional[StandardScaler] = None
        # Column sets determined during fit
        self._num_cols_to_scale: list = []
        self._text_feature_names: list = []

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _get_available_cols(self, df: pd.DataFrame, cols: list) -> list:
        return [c for c in cols if c in df.columns]

    def _build_numeric_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Gather all numeric and encoded categorical columns into one frame."""
        num = self._get_available_cols(df, META_NUM_COLS)
        cat = self._get_available_cols(df, META_CAT_ENC_COLS)
        flg = self._get_available_cols(df, FLAG_COLS)
        drv = [c for c in ["stress_energy_ratio", "sleep_deficit",
                            "wellbeing_score", "is_night"] if c in df.columns]
        all_cols = num + cat + flg + drv
        return df[all_cols].copy()

    # ── Fit + transform ───────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit the pipeline on training data and return feature matrix."""
        df = compute_derived_features(df)

        # 1. Text-derived features
        text_feats = extract_text_features(df["journal_text"])
        self._text_feature_names = list(text_feats.columns)

        # 2. TF-IDF
        self.tfidf = fit_tfidf(df["journal_text"])
        tfidf_mat  = transform_tfidf(df["journal_text"], self.tfidf)

        # 3. Numeric / meta frame
        num_frame = self._build_numeric_frame(df)
        self._num_cols_to_scale = list(num_frame.columns)

        # Combine text feats + meta frame for scaling
        combined = pd.concat([text_feats.reset_index(drop=True),
                               num_frame.reset_index(drop=True)], axis=1)

        self.scaler = StandardScaler()
        scaled = self.scaler.fit_transform(combined.fillna(0).astype(float))

        # 4. Concatenate TF-IDF (sparse→dense) + scaled numeric
        X = np.hstack([tfidf_mat.toarray(), scaled])
        logger.info(f"Feature matrix shape (train): {X.shape}")
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using the fitted pipeline."""
        if self.tfidf is None or self.scaler is None:
            raise RuntimeError("Pipeline not fitted — call fit_transform() first.")

        df = compute_derived_features(df)

        text_feats = extract_text_features(df["journal_text"])
        tfidf_mat  = transform_tfidf(df["journal_text"], self.tfidf)

        num_frame = self._build_numeric_frame(df)
        combined  = pd.concat([text_feats.reset_index(drop=True),
                                num_frame.reset_index(drop=True)], axis=1)
        combined  = combined.reindex(
            columns=list(text_feats.columns) + self._num_cols_to_scale,
            fill_value=0
        )
        scaled = self.scaler.transform(combined.fillna(0).astype(float))

        X = np.hstack([tfidf_mat.toarray(), scaled])
        logger.info(f"Feature matrix shape (test): {X.shape}")
        return X

    # ── Text-only matrix (for ablation) ──────────────────────────────────────
    def transform_text_only(self, df: pd.DataFrame) -> np.ndarray:
        """
        Return feature matrix using ONLY text-based features.
        Used for the text-only ablation study model.
        """
        if self.tfidf is None or self.scaler is None:
            raise RuntimeError("Pipeline not fitted.")

        text_feats = extract_text_features(df["journal_text"])
        tfidf_mat  = transform_tfidf(df["journal_text"], self.tfidf)

        # Scale only the text-derived numeric features
        n_text = len(self._text_feature_names)
        text_scaler_part = self.scaler.transform(
            pd.DataFrame(
                np.zeros((len(df), len(self.scaler.mean_))),
                columns=list(self._text_feature_names) + self._num_cols_to_scale
            ).fillna(0)
        )
        # Just pass the text column subset through an independent scaler
        from sklearn.preprocessing import StandardScaler as SS
        ts = SS()
        text_feats_scaled = ts.fit_transform(
            text_feats.fillna(0).astype(float)
        )

        X = np.hstack([tfidf_mat.toarray(), text_feats_scaled])
        logger.info(f"Text-only feature matrix shape: {X.shape}")
        return X

    def fit_transform_text_only(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit ONLY on text features (for ablation Model A).
        NOTE: This is a convenience method used in ablation study.
              The global tfidf / scaler must already be fitted via fit_transform().
        """
        text_feats = extract_text_features(df["journal_text"])
        tfidf_mat  = transform_tfidf(df["journal_text"], self.tfidf)

        from sklearn.preprocessing import StandardScaler as SS
        self._text_only_scaler = SS()
        text_feats_scaled = self._text_only_scaler.fit_transform(
            text_feats.fillna(0).astype(float)
        )
        X = np.hstack([tfidf_mat.toarray(), text_feats_scaled])
        logger.info(f"Text-only feature matrix (fit) shape: {X.shape}")
        return X

    def save(self, path: str) -> None:
        """Persist the fitted pipeline to disk."""
        joblib.dump(self, path)
        logger.info(f"FeaturePipeline saved → {path}")

    @staticmethod
    def load(path: str) -> "FeaturePipeline":
        """Load a previously saved pipeline from disk."""
        return joblib.load(path)

    @property
    def feature_names(self) -> list:
        """Return list of all feature names (approximate)."""
        if self.tfidf is None:
            return []
        tfidf_names = [f"tfidf_{t}" for t in self.tfidf.get_feature_names_out()]
        return tfidf_names + self._text_feature_names + self._num_cols_to_scale

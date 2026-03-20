"""
utils.py — Helper functions for MindGuide AI
Shared utility functions used across all modules.
"""

import os
import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Tuple, Dict, Any

# ─── Logger setup ────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for the given module name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s — %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


# ─── Directory helpers ────────────────────────────────────────────────────────
def ensure_dir(path: str) -> None:
    """Create directory if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def project_path(*parts: str) -> str:
    """Return absolute path relative to the project root (mindguide-ai/)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, *parts)


# ─── Data helpers ─────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """
    Load a CSV or Excel file into a DataFrame.
    Supports .csv, .xlsx, and .xls extensions.
    """
    ext = os.path.splitext(path)[-1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")
    return df


def print_section(title: str, width: int = 60) -> None:
    """Print a nicely formatted section header."""
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)


def print_df_summary(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Print basic summary statistics for a DataFrame."""
    print_section(f"Summary: {name}")
    print(f"Shape       : {df.shape}")
    print(f"Columns     : {list(df.columns)}")
    print(f"Dtypes      :\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nFirst 3 rows:\n{df.head(3).to_string()}")


# ─── Text helpers ─────────────────────────────────────────────────────────────
POSITIVE_WORDS = {
    "happy", "great", "amazing", "wonderful", "fantastic", "joyful", "calm",
    "peaceful", "relaxed", "energized", "content", "grateful", "hopeful",
    "excited", "motivated", "refreshed", "clear", "focused", "bright",
    "good", "excellent", "positive", "bliss", "love", "joy", "serene",
    "inspired", "light", "comfortable", "confident", "alive", "awake"
}

NEGATIVE_WORDS = {
    "sad", "anxious", "stressed", "worried", "angry", "frustrated",
    "exhausted", "tired", "overwhelmed", "depressed", "lonely", "hopeless",
    "scared", "fearful", "irritated", "lost", "confused", "heavy",
    "dark", "dull", "empty", "numb", "stuck", "bad", "terrible",
    "awful", "miserable", "drained", "scattered", "restless", "tense"
}

NEGATION_WORDS = {"not", "never", "can't", "cannot", "don't", "doesn't",
                  "didn't", "no", "neither", "nor", "nothing", "nobody"}


def count_positive_words(text: str) -> int:
    """Count positive-sentiment words in text."""
    words = str(text).lower().split()
    return sum(1 for w in words if w.strip(".,!?;:\"'") in POSITIVE_WORDS)


def count_negative_words(text: str) -> int:
    """Count negative-sentiment words in text."""
    words = str(text).lower().split()
    return sum(1 for w in words if w.strip(".,!?;:\"'") in NEGATIVE_WORDS)


def has_negation(text: str) -> int:
    """Return 1 if text contains a negation word, else 0."""
    words = str(text).lower().split()
    return int(any(w.strip(".,!?;:\"'") in NEGATION_WORDS for w in words))


def simple_sentiment(text: str) -> float:
    """
    Compute simple rule-based sentiment polarity in [-1, 1].
    Positive words → +1 each, negative words → -1 each.
    Normalised by total word count to avoid length bias.
    """
    words = str(text).lower().split()
    if not words:
        return 0.0
    score = count_positive_words(text) - count_negative_words(text)
    return float(np.clip(score / max(len(words), 1), -1, 1))


# ─── Metric helpers ───────────────────────────────────────────────────────────
def entropy_from_proba(proba: np.ndarray) -> float:
    """
    Compute Shannon entropy from a probability vector.
    Clips tiny values to avoid log(0).
    Returns a value in [0, log2(n_classes)].
    """
    p = np.clip(proba, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


def normalised_entropy(proba: np.ndarray) -> float:
    """Entropy normalised to [0, 1] by dividing by log2(n_classes)."""
    n = len(proba)
    if n <= 1:
        return 0.0
    max_ent = np.log2(n)
    return entropy_from_proba(proba) / max_ent


def confidence_score(proba: np.ndarray) -> float:
    """
    Combined confidence score using max probability and normalised entropy.
    Returns value in [0, 1].  Higher = more confident.
    """
    max_prob = float(np.max(proba))
    n_ent = normalised_entropy(proba)
    return float(max_prob * (1.0 - n_ent))

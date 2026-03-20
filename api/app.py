"""
app.py — FastAPI Service for MindGuide AI
==========================================
Exposes a single /predict endpoint that accepts journal entries
and metadata, runs all model stages, and returns a wellness recommendation.
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.feature_engineering import FeaturePipeline
from src.decision_engine import decide
from src.message_generator import generate_message
from src.uncertainty import (
    compute_state_confidence, compute_intensity_confidence,
    compute_combined_confidence, compute_uncertain_flag,
)
from src.data_preprocessing import (
    fill_missing_values, add_contradiction_flag, add_short_text_flag,
    apply_label_encoders
)

# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="MindGuide AI",
    description="Emotional state prediction and wellness recommendations API.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Models (loaded lazily at startup) ───────────────────────────────────────
_pipeline: Optional[FeaturePipeline]  = None
_state_model   = None
_int_model     = None
_int_approach: str = "classification"
_encoders: dict = {}
_num_med: dict  = {}
_cat_mode: dict = {}
_label_names    = None

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def _load_models():
    global _pipeline, _state_model, _int_model, _int_approach
    global _encoders, _num_med, _cat_mode, _label_names

    if _pipeline is not None:
        return  # already loaded

    try:
        _pipeline    = FeaturePipeline.load(os.path.join(MODELS_DIR, "feature_pipeline.joblib"))
        _state_model = joblib.load(os.path.join(MODELS_DIR, "emotional_state_model.joblib"))
        int_pack     = joblib.load(os.path.join(MODELS_DIR, "intensity_model.joblib"))
        _int_model   = int_pack["model"]
        _int_approach= int_pack["approach"]
        meta         = joblib.load(os.path.join(MODELS_DIR, "encoders_meta.joblib"))
        _encoders    = meta.get("encoders", {})
        _num_med     = meta.get("num_med", {})
        _cat_mode    = meta.get("cat_mode", {})
        _label_names = meta.get("label_names", None)
    except Exception as e:
        raise RuntimeError(f"Failed to load models from {MODELS_DIR}: {e}")


# ─── Request / Response schemas ───────────────────────────────────────────────
class JournalEntry(BaseModel):
    journal_text:       str   = Field(..., description="Free-text journal entry")
    ambience_type:      Optional[str]  = Field("forest", description="forest|ocean|rain|mountain|cafe")
    sleep_hours:        Optional[float] = Field(7.0, ge=0, le=14)
    energy_level:       Optional[float] = Field(5.0, ge=0, le=10)
    stress_level:       Optional[float] = Field(5.0, ge=0, le=10)
    time_of_day:        Optional[str]  = Field("morning", description="morning|afternoon|evening|night")
    previous_day_mood:  Optional[str]  = Field("neutral", description="positive|neutral|negative")
    face_emotion_hint:  Optional[str]  = Field("neutral", description="happy|neutral|tense|sad|angry")
    reflection_quality: Optional[str]  = Field("medium", description="high|medium|low")
    duration_min:       Optional[float] = Field(20.0, ge=1, le=120)


class WellnessRecommendation(BaseModel):
    predicted_state:     str
    predicted_intensity: int
    confidence:          float
    uncertain_flag:      int
    what_to_do:          str
    when_to_do:          str
    message:             str


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.on_event("startup")
def _startup():
    """Attempt to load models (okay to fail — models are built by main.py)."""
    try:
        _load_models()
    except Exception as e:
        print(f"[WARNING] Models not loaded at startup: {e}. "
              "Run main.py first, then restart the API.")


@app.get("/", summary="Health check")
def root():
    return {"status": "ok", "service": "MindGuide AI"}


@app.get("/health", summary="Health check JSON")
def health():
    return {
        "status": "healthy",
        "models_loaded": _pipeline is not None,
    }


@app.post("/predict", response_model=WellnessRecommendation, summary="Predict emotional state")
def predict(entry: JournalEntry):
    """
    Predict emotional state + intensity, apply decision engine,
    and return a personalised wellness recommendation.
    """
    _load_models()

    # Build a single-row DataFrame from the request
    row = {
        "journal_text":       entry.journal_text or "",
        "ambience_type":      entry.ambience_type or "forest",
        "sleep_hours":        entry.sleep_hours or 7.0,
        "energy_level":       entry.energy_level or 5.0,
        "stress_level":       entry.stress_level or 5.0,
        "time_of_day":        entry.time_of_day or "morning",
        "previous_day_mood":  entry.previous_day_mood or "neutral",
        "face_emotion_hint":  entry.face_emotion_hint or "neutral",
        "reflection_quality": entry.reflection_quality or "medium",
        "duration_min":       entry.duration_min or 20.0,
        "id":                 -1,
    }
    df = pd.DataFrame([row])
    df, _, _ = fill_missing_values(df, _num_med, _cat_mode)
    df = add_contradiction_flag(df)
    df = add_short_text_flag(df)
    df = apply_label_encoders(df, _encoders.get("label_encoders", {}))

    # Feature transform
    X = _pipeline.transform(df)

    # State prediction
    y_state = _state_model.predict(X)
    probas  = _state_model.predict_proba(X)
    state_label = _label_names[int(y_state[0])] if _label_names else str(y_state[0])

    # Intensity prediction
    if _int_approach == "classification":
        y_int = int(_int_model.predict(X)[0]) + 1
        try:
            int_probas = _int_model.predict_proba(X)
        except Exception:
            int_probas = None
    else:
        y_int_raw  = _int_model.predict(X)[0]
        y_int      = max(1, min(5, int(round(float(y_int_raw)))))
        int_probas = None

    # Uncertainty
    from src.utils import confidence_score
    state_conf = float(confidence_score(probas[0]))
    int_conf   = float(np.max(int_probas[0])) if int_probas is not None else 0.7
    combined   = (state_conf + int_conf) / 2.0

    short = int(df["is_short_text"].iloc[0])
    contra = int(df["contradictory_input"].iloc[0])
    flag = compute_uncertain_flag(
        np.array([combined]),
        np.array([short]),
        np.array([contra]),
        probas,
    )[0]

    # Decision engine
    decision = decide(
        predicted_state     = state_label,
        predicted_intensity = y_int,
        stress_level        = float(df["stress_level"].iloc[0]),
        energy_level        = float(df["energy_level"].iloc[0]),
        time_of_day         = str(df["time_of_day"].iloc[0]),
        sleep_hours         = float(df["sleep_hours"].iloc[0]),
    )

    # Message
    message = generate_message(
        predicted_state     = state_label,
        predicted_intensity = y_int,
        what_to_do          = decision["what_to_do"],
        when_to_do          = decision["when_to_do"],
        journal_text        = entry.journal_text,
        uncertain_flag      = int(flag),
        confidence          = combined,
    )

    return WellnessRecommendation(
        predicted_state     = state_label,
        predicted_intensity = y_int,
        confidence          = round(combined, 4),
        uncertain_flag      = int(flag),
        what_to_do          = decision["what_to_do"],
        when_to_do          = decision["when_to_do"],
        message             = message,
    )

"""
decision_engine.py — Part 3: What to Do & When to Do It
=========================================================
A rule-based decision engine that translates emotional predictions
into actionable wellness recommendations.

Philosophy:
  The goal is not to prescribe, but to gently guide. Rules here encode
  evidence-informed reasoning about emotional regulation — what kind of
  activity fits the emotional state and its intensity, and how urgently
  the person needs to act.

Actions available:
  box_breathing, journaling, grounding, deep_work, yoga,
  sound_therapy, light_planning, rest, movement, pause
"""

import re
import numpy as np
from typing import Tuple, Dict

from src.utils import get_logger

logger = get_logger("decision_engine")

# ─── Valid outputs ─────────────────────────────────────────────────────────────
ACTIONS = [
    "box_breathing", "journaling", "grounding", "deep_work", "yoga",
    "sound_therapy", "light_planning", "rest", "movement", "pause",
]

TIMINGS = ["now", "within_15_min", "later_today", "tonight", "tomorrow_morning"]

# ─── State category groups ────────────────────────────────────────────────────
# Grouping predicted states into behavioral families lets us write
# clean rules that are easy to extend as we encounter new emotional labels.
ANXIOUS_STATES  = {
    "anxious", "stressed", "overwhelmed", "tense", "nervous", "worried"
}
SAD_STATES      = {
    "sad", "melancholy", "low", "blue", "down", "hopeless", "grieving",
    "lonely", "depressed"
}
CALM_STATES     = {
    "calm", "peaceful", "relaxed", "serene", "tranquil", "at_ease"
}
HAPPY_STATES    = {
    "happy", "positive", "energetic", "excited", "elated", "joyful",
    "optimistic", "content", "grateful"
}
TIRED_STATES    = {
    "tired", "exhausted", "fatigued", "drained", "sleepy", "weary", "burnt_out"
}
CONFUSED_STATES = {
    "confused", "uncertain", "mixed", "ambivalent", "indecisive", "scattered"
}
ANGRY_STATES    = {
    "angry", "frustrated", "irritated", "annoyed", "agitated", "furious"
}


def _normalise_state(state: str) -> str:
    """Lowercase and strip whitespace from the predicted state."""
    return str(state).strip().lower().replace(" ", "_").replace("-", "_")


def _get_category(state: str) -> str:
    """Map a specific state label to its broad category."""
    s = _normalise_state(state)
    if s in ANXIOUS_STATES:  return "anxious"
    if s in SAD_STATES:      return "sad"
    if s in CALM_STATES:     return "calm"
    if s in HAPPY_STATES:    return "happy"
    if s in TIRED_STATES:    return "tired"
    if s in CONFUSED_STATES: return "confused"
    if s in ANGRY_STATES:    return "angry"
    return "unknown"


# ─── What to do ───────────────────────────────────────────────────────────────
def _decide_action(
    state: str,
    intensity: int,
    energy_level: float,
    stress_level: float,
    sleep_hours: float,
) -> str:
    """
    Choose the most beneficial wellness action based on emotional state,
    intensity, and physiological signals.

    Design rationale:
      - High intensity negative states require IMMEDIATE de-escalation
        (breathing, grounding) before any planning or reflection.
      - Mid-range intensity allows slightly more complex interventions
        (journaling, sound therapy) that promote processing.
      - Low intensity negative states benefit from gentle planning that
        builds agency and optimism.
      - Positive / calm states should be channelled productively (deep work,
        yoga) rather than disrupted.
      - Fatigue overrides activity recommendations — rest is non-negotiable.
      - Anger is channelled outward (movement) or regulated (breathing).
    """
    cat = _get_category(state)

    # ── Anxious / Stressed ─────────────────────────────────────────
    if cat == "anxious":
        if intensity >= 4:
            # Very high anxiety → immediate physiological de-escalation.
            return "box_breathing"
        elif intensity >= 2:
            # Moderate anxiety → reflective or sensory calming.
            if energy_level < 5:
                return "sound_therapy"
            return "journaling"
        else:
            # Low anxiety → gentle self-awareness without over-intervention.
            return "pause"

    # ── Sad / Low ─────────────────────────────────────────────────
    if cat == "sad":
        if intensity >= 4:
            # Strong sadness → grounding first.
            return "grounding"
        if energy_level < 4:
            # Low energy + sadness → restorative actions only.
            return "rest" if sleep_hours < 6 else "sound_therapy"
        if energy_level >= 6:
            # High energy → movement.
            return "movement"
        # Mid-energy sad
        return "journaling" if stress_level >= 5 else "light_planning"

    # ── Calm / Peaceful ───────────────────────────────────────────
    if cat == "calm":
        if energy_level >= 6:
            return "deep_work"
        elif energy_level >= 4:
            # Calm + moderate energy 
            return "light_planning" if stress_level < 5 else "yoga"
        else:
            return "pause" if sleep_hours >= 6 else "rest"

    # ── Happy / Positive ──────────────────────────────────────────
    if cat == "happy":
        if stress_level < 4:
            # Happy + low stress
            if energy_level >= 6:
                return "deep_work"
            return "light_planning"
        else:
            # Elevated stress (excitement-stress)
            return "movement" if energy_level >= 6 else "yoga"

    # ── Tired / Exhausted ─────────────────────────────────────────
    if cat == "tired":
        if sleep_hours < 6:
            return "rest"
        return "sound_therapy" if stress_level >= 5 else "pause"

    # ── Confused / Uncertain ──────────────────────────────────────
    if cat == "confused":
        if intensity >= 3:
            return "grounding"
        return "journaling" if energy_level >= 4 else "sound_therapy"

    # ── Angry / Frustrated ────────────────────────────────────────
    if cat == "angry":
        if intensity >= 4:
            return "box_breathing"
        if energy_level >= 6:
            return "movement"
        return "grounding" if stress_level >= 6 else "journaling"

    # ── Fallback ──────────────────────────────────────────────────
    return "pause"


# ─── When to do it ────────────────────────────────────────────────────────────
_ACTIVE_ACTIONS = {"movement", "yoga", "deep_work", "light_planning"}


def _decide_timing(
    action: str,
    state: str,
    intensity: int,
    stress_level: float,
    energy_level: float,
    time_of_day: str,
    sleep_hours: float,
) -> str:
    """
    Determine the best timing for the recommended action.

    Design rationale:
      - Urgency overrides everything: if stress or intensity is very high,
        the person needs to act NOW.
      - Active activities (movement, yoga, deep work) are contra-indicated
        for night sessions — recommending them for the next morning prevents
        sleep disruption and ensures compliance.
      - Evening rest recommendations are "tonight" to cue the natural
        wind-down period.
      - Low-urgency / positive states allow deferral to later today or
        tomorrow, reducing pressure.
    """
    tod = str(time_of_day).strip().lower()
    urgency = (stress_level + intensity) / 2.0

    # Rule 1 — Immediate danger signals: act now.
    if stress_level >= 7 or intensity >= 4:
        return "now"

    # Rule 2 — Time of day × action type conflicts.
    if tod in ("night", "evening") and action in _ACTIVE_ACTIONS:
        # Energetic activities at night disrupt sleep / circadian rhythm.
        return "tomorrow_morning"

    # Rule 3 — Evening + tired → tonight (rest / wind-down cue).
    cat = _get_category(state)
    if tod == "evening" and cat == "tired":
        return "tonight"

    # Rule 4 — Significant stress in day-time → prompt but not urgent.
    if stress_level >= 5 and tod in ("morning", "afternoon"):
        return "within_15_min"

    # Rule 5 — Low energy during active hours → gentle, soon.
    if energy_level < 3 and tod in ("morning", "afternoon"):
        return "within_15_min"

    # Rule 6 — Urgency score fallback.
    if urgency >= 3.5:
        return "now"
    if urgency >= 2.5:
        return "within_15_min"
    if urgency >= 1.5:
        return "later_today"

    # Rule 7 — Calm / happy / positive state with low urgency → defer.
    return "later_today"


# ─── Public interface ─────────────────────────────────────────────────────────
def decide(
    predicted_state: str,
    predicted_intensity: int,
    stress_level: float,
    energy_level: float,
    time_of_day: str,
    sleep_hours: float,
) -> Dict[str, str]:
    """
    Main decision engine entry point.

    Parameters
    ----------
    predicted_state     : Model-predicted emotional state label.
    predicted_intensity : Model-predicted intensity (1–5).
    stress_level        : Self-reported stress (0–10 scale).
    energy_level        : Self-reported energy (0–10 scale).
    time_of_day         : One of morning / afternoon / evening / night.
    sleep_hours         : Hours slept previous night.

    Returns
    -------
    dict with keys: what_to_do, when_to_do
    """
    # Guard: clip numeric inputs to valid ranges
    stress_level   = float(np.clip(stress_level,   0, 10))
    energy_level   = float(np.clip(energy_level,   0, 10))
    sleep_hours    = float(np.clip(sleep_hours,    0, 14))
    predicted_intensity = int(np.clip(predicted_intensity, 1, 5))

    action = _decide_action(
        predicted_state, predicted_intensity,
        energy_level, stress_level, sleep_hours,
    )
    timing = _decide_timing(
        action, predicted_state, predicted_intensity,
        stress_level, energy_level, time_of_day, sleep_hours,
    )

    return {"what_to_do": action, "when_to_do": timing}


def apply_decision_engine(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Vectorised wrapper — applies decide() row-by-row to a predictions
    DataFrame and returns it with 'what_to_do' and 'when_to_do' columns.
    """
    import pandas as pd
    results = df.apply(
        lambda row: decide(
            predicted_state=row.get("predicted_state", "unknown"),
            predicted_intensity=int(row.get("predicted_intensity", 3)),
            stress_level=float(row.get("stress_level", 5)),
            energy_level=float(row.get("energy_level", 5)),
            time_of_day=str(row.get("time_of_day", "morning")),
            sleep_hours=float(row.get("sleep_hours", 7)),
        ),
        axis=1,
        result_type="expand",
    )
    df = df.copy()
    df["what_to_do"] = results["what_to_do"]
    df["when_to_do"] = results["when_to_do"]
    return df

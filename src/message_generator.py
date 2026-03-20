"""
message_generator.py — Part 10: Personalised Wellness Message Generator
========================================================================
Generates concise, warm, personalised messages based on the predicted
emotional state, intensity, confidence, and the recommended wellness action.
"""

import random
from typing import Optional

from src.utils import get_logger

logger = get_logger("message_generator")

# Seed for reproducibility in testing; use None in production.
_RNG_SEED: Optional[int] = None


def _random_pick(options: list, seed_extra: str = "") -> str:
    """
    Pick a random item from a list.
    Deterministic when _RNG_SEED is set, random in production.
    """
    if _RNG_SEED is not None:
        rng = random.Random(_RNG_SEED + hash(seed_extra) % 1000)
        return rng.choice(options)
    return random.choice(options)


# ─── Action descriptions ──────────────────────────────────────────────────────
# Human-friendly descriptions of what each action feels like
ACTION_PHRASES = {
    "box_breathing": [
        "a simple box-breathing exercise (4 counts in → 4 hold → 4 out → 4 hold)",
        "a calming box-breath cycle — just 4 repetitions takes under 2 minutes",
        "slow, rhythmic box breathing to reset your nervous system",
    ],
    "journaling": [
        "free-form journaling — write whatever comes without judgment",
        "a short journaling session to give your thoughts somewhere to land",
        "a few minutes of unfiltered writing to process what you're feeling",
    ],
    "grounding": [
        "the 5-4-3-2-1 grounding technique — name 5 things you see, 4 you hear …",
        "a quick grounding exercise to reconnect with the present moment",
        "gentle sensory grounding — touch something near you, breathe slowly",
    ],
    "deep_work": [
        "leaning into a focused 25-minute deep work or creative session",
        "channelling your current energy into a meaningful task you've been planning",
        "a short, dedicated work sprint — your mind is primed for it right now",
    ],
    "yoga": [
        "slow, restorative yoga or gentle stretching",
        "a 10-minute yoga flow to reconnect body and breath",
        "mindful movement through simple yoga poses",
    ],
    "sound_therapy": [
        "some healing sound — binaural waves, nature sounds, or your favourite calming music",
        "listening to soothing ambient sound for 10 minutes",
        "using sound to ease your mind — even white noise or gentle rain helps",
    ],
    "light_planning": [
        "writing down 1–3 small intentions for the day or next few hours",
        "a few minutes of gentle, low-pressure planning to build a sense of direction",
        "a quick, compassionate to-do list — just 3 things, nothing more",
    ],
    "rest": [
        "rest, and truly mean it — lie down without your phone for at least 20 minutes",
        "giving yourself permission to rest — your body is asking for it",
        "a short, restful break: close your eyes and let your mind drift",
    ],
    "movement": [
        "some energising physical movement — a short walk, stretching, or light cardio",
        "moving your body: walk around the block, do jumping jacks, or dance",
        "any form of movement that gets you out of your head and into your body",
    ],
    "pause": [
        "a mindful pause — just stop, breathe, and check in with yourself for 2 minutes",
        "stepping away from whatever you're doing for a brief, quiet moment",
        "a moment of stillness before you continue your day",
    ],
}

ACTION_FALLBACK = "taking a moment to breathe and check in with yourself"

# ─── Timing phrases ───────────────────────────────────────────────────────────
TIMING_PHRASES = {
    "now":              ["right now", "immediately", "straight away", "as soon as possible"],
    "within_15_min":    ["within the next 15 minutes", "soon — give yourself 15 minutes",
                         "before you move on with your day"],
    "later_today":      ["sometime today, when you have a quiet moment",
                         "later this afternoon when you get a chance",
                         "at your own pace — but try to fit it in today"],
    "tonight":          ["tonight, as part of your wind-down routine",
                         "this evening before bed",
                         "tonight — treat it as your end-of-day practice"],
    "tomorrow_morning": ["first thing tomorrow morning",
                         "tomorrow, at the start of your day",
                         "in the morning when your energy is freshest"],
}

TIMING_FALLBACK = "when you feel ready"

# ─── Opening lines by state category ─────────────────────────────────────────
def _opening(state: str, intensity: int) -> str:
    """Generate a warm, empathic opening line."""
    state = str(state).lower().strip()
    intensity = int(intensity)

    severe = intensity >= 4

    # Anxious / stressed
    if any(w in state for w in ["anxious", "stressed", "worried", "nervous", "tense"]):
        if severe:
            return "You're carrying a lot right now, and that's completely valid."
        return "It sounds like things feel a bit elevated — you're not alone in that."

    # Sad / low
    if any(w in state for w in ["sad", "low", "hopeless", "depressed", "melancholy", "grief"]):
        if severe:
            return "What you're feeling is real, and it takes courage to acknowledge it."
        return "It seems today is weighing on you a little — that's okay."

    # Tired / exhausted
    if any(w in state for w in ["tired", "exhaust", "fatigued", "drained", "weary"]):
        return "Your mind and body are signalling they need some recovery time."

    # Angry / frustrated
    if any(w in state for w in ["angry", "frustrated", "irritated", "annoyed"]):
        if severe:
            return "That frustration is energy — let's help you direct it somewhere useful."
        return "A little friction is normal — let's help you process it."

    # Confused / uncertain
    if any(w in state for w in ["confused", "uncertain", "scatter", "lost", "indecisi"]):
        return "Uncertainty can feel heavy, even when nothing is technically wrong."

    # Calm / peaceful
    if any(w in state for w in ["calm", "peaceful", "serene", "relax", "tranquil", "at_ease"]):
        return "It's great that you're taking a moment to reflect."

    # Happy / positive
    if any(w in state for w in ["happy", "joyful", "excited", "elated", "positive",
                                "content", "grateful", "optim", "energetic"]):
        return "You're in a great headspace — let's make the most of it!"

    # Fallback
    return "Thank you for taking time to check in with yourself today."


# ─── Uncertain message addition ───────────────────────────────────────────────
UNCERTAIN_DISCLAIMER = (
    "\n\n*Note: Your input had some complexity or limited detail, so this "
    "suggestion is based on a partial read. If it doesn't resonate, trust "
    "your own sense of what you need right now.*"
)

# ─── Main generator ───────────────────────────────────────────────────────────
def generate_message(
    predicted_state: str,
    predicted_intensity: int,
    what_to_do: str,
    when_to_do: str,
    journal_text: str = "",
    uncertain_flag: int = 0,
    confidence: float = 1.0,
    tone: str = "warm",   # reserved for future tuning
) -> str:
    """
    Generate a personalised, concise wellness recommendation message.

    Parameters
    ----------
    predicted_state     : Predicted emotional state (string label).
    predicted_intensity : Intensity score (1-5).
    what_to_do          : Recommended action from decision engine.
    when_to_do          : Recommended timing from decision engine.
    journal_text        : Original journal entry (used for personalisation).
    uncertain_flag      : 1 if prediction confidence is low.
    confidence          : Numeric confidence score.
    tone                : Message tone style (default "warm").

    Returns
    -------
    str — A 2-4 sentence personalised message.
    """
    # 1. Opening empathy line
    opening = _opening(predicted_state, predicted_intensity)

    # 2. Action phrase
    action_options = ACTION_PHRASES.get(what_to_do, [ACTION_FALLBACK])
    action_phrase  = _random_pick(action_options, seed_extra=what_to_do)

    # 3. Timing phrase
    timing_options = TIMING_PHRASES.get(when_to_do, [TIMING_FALLBACK])
    timing_phrase  = _random_pick(timing_options, seed_extra=when_to_do)

    # 4. Intensity qualifier
    if predicted_intensity >= 4:
        qualifier = " — your signals suggest this is worth prioritising"
    elif predicted_intensity <= 2:
        qualifier = " — even a brief attempt will make a difference"
    else:
        qualifier = ""

    # 5. Assemble message
    message = (
        f"{opening} "
        f"We'd recommend {action_phrase}{qualifier}. "
        f"The best time to try this is {timing_phrase}."
    )

    # 6. Append uncertainty note if needed
    if uncertain_flag == 1:
        message += UNCERTAIN_DISCLAIMER

    return message.strip()


def generate_messages_for_df(df: "pd.DataFrame") -> list:
    """
    Vectorised wrapper: apply generate_message() to each row of predictions.
    Expects columns: predicted_state, predicted_intensity, what_to_do,
                     when_to_do, journal_text, uncertain_flag, confidence.
    Returns list of message strings.
    """
    messages = []
    for _, row in df.iterrows():
        msg = generate_message(
            predicted_state     = str(row.get("predicted_state", "unknown")),
            predicted_intensity = int(row.get("predicted_intensity", 3)),
            what_to_do          = str(row.get("what_to_do", "pause")),
            when_to_do          = str(row.get("when_to_do", "later_today")),
            journal_text        = str(row.get("journal_text", "")),
            uncertain_flag      = int(row.get("uncertain_flag", 0)),
            confidence          = float(row.get("confidence", 0.5)),
        )
        messages.append(msg)
    return messages


import sys
import os
import datetime
import json
from typing import Dict

import streamlit as st

# -------------------------------------------------------------------------
# 1️⃣  Make sure the internal API package can be imported
# -------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from api.app import predict, JournalEntry, _load_models
except Exception as exc:  # pragma: no cover
    st.error(f"❌ Could not import the prediction API – {exc}")
    st.stop()

# -------------------------------------------------------------------------
# 2️⃣  Choose the right caching decorators depending on the Streamlit version
# -------------------------------------------------------------------------
# For model loading (resource‑level cache)
if hasattr(st, "cache_resource"):
    cache_resource = st.cache_resource
else:  # fallback for very old releases
    cache_resource = st.experimental_singleton  # type: ignore[attr-defined]

# For data‑level cache (we actually don’t need it for the history table,
# but we keep the alias for possible future use)
if hasattr(st, "cache_data"):
    cache_data = st.cache_data
else:
    cache_data = st.experimental_memo  # type: ignore[attr-defined]

# -------------------------------------------------------------------------
# 3️⃣  Page configuration & optional styling
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="MindGuide AI",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="auto",
)

# Tiny CSS – you can comment this out if you prefer the stock look
st.markdown(
    """
    <style>
    .stMetric {
        background: rgba(230,230,230,0.4);
        border-radius: 8px;
        padding: 0.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------------
# 4️⃣  Load heavy ML models (only once per session)
# -------------------------------------------------------------------------
@cache_resource
def _load_ml_models() -> bool:
    """Wrap the internal `_load_models` in the appropriate cache."""
    _load_models()
    return True

# Try to load the models immediately so we can show a clear error if it fails
try:
    models_ready = _load_ml_models()
except Exception as exc:  # pragma: no cover
    st.error(f"❌ Failed to load the ML models – {exc}")
    models_ready = False

# -------------------------------------------------------------------------
# 5️⃣  Session‑state helpers (history of predictions)
# -------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history: list[Dict] = []  # type: ignore[assignment]

def _store_prediction(entry: Dict) -> None:
    """Append a new prediction dict to the in‑memory history."""
    st.session_state.history.append(entry)

# -------------------------------------------------------------------------
# 6️⃣  Title & short description
# -------------------------------------------------------------------------
st.title("🧠 MindGuide AI Dashboard")
st.markdown(
    """
    Write a short journal entry, fill in a few physiological/contextual details,
    and click **Analyze** to receive a personalised wellness recommendation.
    """
)

# -------------------------------------------------------------------------
# 7️⃣  INPUT FORM (kept on the main page – exactly like the original)
# -------------------------------------------------------------------------
with st.form(key="journal_form"):
    journal_text = st.text_area(
        "🖊️ What's on your mind?",
        height=150,
        help="A short paragraph describing your current thoughts or feelings."
    )

    # Three‑column layout for the numeric / categorical inputs
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        ambience_type = st.selectbox(
            "🌳 Ambience",
            ["forest", "ocean", "rain", "mountain", "cafe"],
            help="The soundscape you’re hearing (real or imagined)."
        )
        sleep_hours = st.slider(
            "💤 Sleep Hours",
            min_value=0.0,
            max_value=14.0,
            value=7.0,
            step=0.5,
            help="How many hours you slept last night."
        )
        energy_level = st.slider(
            "⚡ Energy Level",
            min_value=0.0,
            max_value=10.0,
            value=5.0,
            step=0.5,
            help="Your perceived energy right now."
        )

    with col_b:
        stress_level = st.slider(
            "😰 Stress Level",
            min_value=0.0,
            max_value=10.0,
            value=5.0,
            step=0.5,
            help="Current stress (0 = low, 10 = high)."
        )
        time_of_day = st.selectbox(
            "🕒 Time of Day",
            ["morning", "afternoon", "evening", "night"],
            help="When you are writing this entry."
        )
        previous_day_mood = st.selectbox(
            "📈 Yesterday’s Mood",
            ["positive", "neutral", "negative"],
            help="Overall mood you felt yesterday."
        )

    with col_c:
        face_emotion_hint = st.selectbox(
            "😊 Face Emotion Hint",
            ["happy", "neutral", "tense", "sad", "angry"],
            help="What facial expression you think you’re showing."
        )
        reflection_quality = st.selectbox(
            "🧠 Reflection Quality",
            ["high", "medium", "low"],
            help="Depth of your journaling (high = very thoughtful)."
        )
        duration_min = st.number_input(
            "⏱️ Journaling Duration (min)",
            min_value=1.0,
            max_value=120.0,
            value=20.0,
            step=1.0,
            help="Approximate minutes you spent journaling."
        )

    submitted = st.form_submit_button("🚀 Analyze & Get Recommendation")

# -------------------------------------------------------------------------
# 8️⃣  PROCESS FORM SUBMISSION
# -------------------------------------------------------------------------
if submitted:
    if not journal_text.strip():
        st.error("❗ Please write something in the journal box before submitting.")
    elif not models_ready:
        st.error("❗ The prediction model is not available. Please restart the app.")
    else:
        # -----------------------------------------------------------------
        # Build the data object expected by the API
        # -----------------------------------------------------------------
        user_entry = JournalEntry(
            journal_text=journal_text,
            ambience_type=ambience_type,
            sleep_hours=float(sleep_hours),
            energy_level=float(energy_level),
            stress_level=float(stress_level),
            time_of_day=time_of_day,
            previous_day_mood=previous_day_mood,
            face_emotion_hint=face_emotion_hint,
            reflection_quality=reflection_quality,
            duration_min=float(duration_min),
        )

        # -----------------------------------------------------------------
        # Call the model
        # -----------------------------------------------------------------
        with st.spinner("🔎 Analysing your entry…"):
            try:
                result = predict(user_entry)
            except Exception as exc:  # pragma: no cover
                st.error(f"❌ Prediction failed – {exc}")
                st.stop()

        # -----------------------------------------------------------------
        # SUCCESS UI
        # -----------------------------------------------------------------
        st.success("✅ Prediction complete!")
        st.balloons()

        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Predicted State",
            result.predicted_state.title(),
            help="The emotional state inferred by the model."
        )
        col2.metric(
            "Intensity (1‑5)",
            f"{result.predicted_intensity}",
            help="How strongly you feel that state."
        )
        col3.metric(
            "Confidence",
            f"{result.confidence:.2%}",
            help="Model’s confidence in this prediction."
        )

        if getattr(result, "uncertain_flag", False):
            st.warning(
                "⚠️ Low confidence or contradictory inputs detected. "
                "Treat the recommendation as a suggestion rather than a prescription."
            )

        st.subheader("💡 Personalized Recommendation")
        st.write(f"**What to do:** {result.what_to_do}")
        st.write(f"**When to do:** {result.when_to_do}")

        st.info(f"**Message:**  \n{result.message}")

        # -----------------------------------------------------------------
        # Store in session‑state history
        # -----------------------------------------------------------------
        now_iso = datetime.datetime.now().isoformat(timespec="seconds")
        _store_prediction(
            {
                "timestamp": now_iso,
                "journal": journal_text,
                "predicted_state": result.predicted_state,
                "intensity": result.predicted_intensity,
                "confidence": result.confidence,
                "what_to_do": result.what_to_do,
                "when_to_do": result.when_to_do,
                "message": result.message,
                "uncertain": getattr(result, "uncertain_flag", False),
            }
        )

        # -----------------------------------------------------------------
        # Downloadable markdown report (single entry)
        # -----------------------------------------------------------------
        report_md = f"""\
# MindGuide AI – Prediction Report

**Date & time:** {now_iso}
**Journal entry:**  
{journal_text}

---

## Prediction
- **State**: {result.predicted_state.title()}
- **Intensity**: {result.predicted_intensity}
- **Confidence**: {result.confidence:.2%}
- **Uncertain**: {"Yes" if getattr(result, "uncertain_flag", False) else "No"}

## Recommendation
- **What to do:** {result.what_to_do}
- **When to do:** {result.when_to_do}

---

### Message from the model
{result.message}
"""

        st.download_button(
            label="📥 Download Report (Markdown)",
            data=report_md,
            file_name=f"mindguide_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            key="download_report",
        )

# -------------------------------------------------------------------------
# 9️⃣  HISTORY PANEL (always visible below the form)
# -------------------------------------------------------------------------
st.markdown("---")  # universal horizontal rule
st.subheader("🕑 Past Analyses")

if not st.session_state.history:
    st.info("No predictions yet – run the form above to start recording history.")
else:
    # -------------------------------------------------------------
    # Import pandas once – give a friendly message if it isn’t installed
    # -------------------------------------------------------------
    try:
        import pandas as pd
    except Exception as exc:  # pragma: no cover
        st.error(
            "❌ Pandas is required to display the history table. "
            "Install it with `pip install pandas` and reload the app."
        )
        st.stop()

    # Build a tidy DataFrame on‑the‑fly (no memoisation – we want it fresh)
    df = pd.DataFrame(st.session_state.history)

    # Human‑readable column names
    df = df.rename(
        columns={
            "timestamp": "⏰ Time",
            "predicted_state": "State",
            "intensity": "Intensity",
            "confidence": "Confidence",
            "what_to_do": "What",
            "when_to_do": "When",
            "uncertain": "Uncertain",
        }
    )
    # Format the numeric confidence as a percentage string
    df["Confidence"] = df["Confidence"].apply(lambda x: f"{x:.2%}")
    # Show the table (plain – works on every Streamlit version)
    st.dataframe(df, use_container_width=True)

    # -------------------------------------------------------------
    # Expandable detail view for each entry
    # -------------------------------------------------------------
    st.markdown("**Details** – expand any row for the full journal and the model’s message.")
    for i, entry in enumerate(reversed(st.session_state.history)):
        with st.expander(
            f"{entry['timestamp']} – {entry['predicted_state'].title()} (Intensity {entry['intensity']})",
            expanded=False,
            # unique key avoids Streamlit warning about duplicate expanders
            key=f"expander_{i}",
        ):
            st.markdown(f"**Journal**  \n{entry['journal']}")
            st.markdown(
                f"**Recommendation**  \n*What:* {entry['what_to_do']}  \n*When:* {entry['when_to_do']}"
            )
            st.markdown(f"**Message**  \n{entry['message']}")
            if entry["uncertain"]:
                st.warning("⚠️ This prediction had low confidence or contradictory inputs.")


import sys
import os
import streamlit as st

# Ensure the root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.app import predict, JournalEntry, _load_models

st.set_page_config(page_title="MindGuide AI", page_icon="🧠", layout="centered")

st.title("🧠 MindGuide AI Dashboard")
st.markdown("Enter your journal entry and physiological/contextual data to get personalized wellness recommendations.")

@st.cache_resource
def load_ml_models():
    _load_models()

try:
    load_ml_models()
except Exception as e:
    st.error(f"Models not fully loaded or trained. Please run `python main.py` first.\n\nError details: {e}")

with st.form("journal_form"):
    journal_text = st.text_area("What's on your mind?", height=150)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        ambience_type = st.selectbox("Ambience", ["forest", "ocean", "rain", "mountain", "cafe"])
        sleep_hours = st.slider("Sleep Hours", 0.0, 14.0, 7.0, 0.5)
        energy_level = st.slider("Energy Level", 0.0, 10.0, 5.0, 0.5)
    
    with col2:
        stress_level = st.slider("Stress Level", 0.0, 10.0, 5.0, 0.5)
        time_of_day = st.selectbox("Time of Day", ["morning", "afternoon", "evening", "night"])
        previous_day_mood = st.selectbox("Previous Day Mood", ["positive", "neutral", "negative"])
        
    with col3:
        face_emotion_hint = st.selectbox("Face Emotion Hint", ["happy", "neutral", "tense", "sad", "angry"])
        reflection_quality = st.selectbox("Reflection Quality", ["high", "medium", "low"])
        duration_min = st.number_input("Journaling Duration (min)", 1.0, 120.0, 20.0)

    submitted = st.form_submit_button("Analyze & get recommendation")

if submitted:
    if not journal_text.strip():
        st.error("Please enter a journal entry.")
    else:
        entry = JournalEntry(
            journal_text=journal_text,
            ambience_type=ambience_type,
            sleep_hours=float(sleep_hours),
            energy_level=float(energy_level),
            stress_level=float(stress_level),
            time_of_day=time_of_day,
            previous_day_mood=previous_day_mood,
            face_emotion_hint=face_emotion_hint,
            reflection_quality=reflection_quality,
            duration_min=float(duration_min)
        )
        
        with st.spinner("Analyzing your entry..."):
            try:
                res = predict(entry)
                
                st.subheader("Results")
                
                scol1, scol2, scol3 = st.columns(3)
                scol1.metric("Predicted Emotional State", res.predicted_state.title())
                scol2.metric("Emotional Intensity (1-5)", res.predicted_intensity)
                scol3.metric("Confidence", f"{res.confidence:.2%}")
                
                if res.uncertain_flag:
                    st.warning("Note: Low confidence or contradictory input detected. The model is uncertain about this prediction.")
                
                st.subheader("Personalized Recommendation")
                st.write(f"**What to do:** {res.what_to_do}")
                st.write(f"**When to do:** {res.when_to_do}")
                
                st.info(f"**Message:**\n\n{res.message}")
                    
            except Exception as e:
                st.error(f"Error during prediction: {e}")

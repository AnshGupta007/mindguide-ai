# MindGuide AI

MindGuide AI is an advanced machine learning pipeline that predicts emotional states and emotional intensity based on journal entries and physiological/contextual metadata (e.g., sleep hours, stress level, energy level, time of day). 

The platform uses a comprehensive natural language and tabular data processing pipeline to analyze texts, determine uncertainties, and offer highly personalized suggestions. 

## 📁 Repository Structure

```text
mindguide-ai/
├── api/                        # FastAPI application endpoints
│   ├── app.py                  # API endpoints definition
│   └── inference.py            # Real-time inference logic for the API
├── models/                     # Saved artefacts, models, and label encoders
├── src/                        # Core ML pipeline modules
│   ├── ablation_study.py       # Compares Text-only vs. Text+Meta ML models
│   ├── data_preprocessing.py   # Handles missing values, contradiction detection, and cleaning
│   ├── decision_engine.py      # Rules-based engine assigning 'what_to_do'/'when_to_do'
│   ├── emotional_state_model.py # Random Forest model for emotional state prediction
│   ├── error_analysis.py       # Misclassification categorization and error reporting
│   ├── feature_analysis.py     # Feature importance extraction
│   ├── feature_engineering.py  # TF-IDF, CountVectorizer, and tabular feature handling
│   ├── intensity_model.py      # Evaluates continuous vs categorical modeling for Intensity
│   ├── message_generator.py    # Generates final contextual user responses 
│   ├── robustness.py           # Evaluates model robustness across boundary inputs
│   ├── uncertainty.py          # Uncertainty thresholding and logic rules
│   └── utils.py                # Logging and loading helper functions
├── visualizations/             # Output folder for feature importance plots, heatmaps, etc.
├── main.py                     # Primary pipeline script for Training + Testing end-to-end
├── evaluate_train.py           # Evaluation script for computing metrics on training set
├── requirements.txt            # Python dependencies
├── train.xlsx / .csv           # Training dataset
├── test.xlsx / .csv            # Testing dataset
└── dashboard.py                # Streamlit UI Dashboard
```

## ⚙️ Setup Instructions

### Prerequisites
- Python 3.8+
- Recommended: Create a virtual environment (`python -m venv venv`)

### Installation
1. Activate your virtual environment:
   - **Windows:** `venv\Scripts\activate`
   - **MacOS/Linux:** `source venv/bin/activate`
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Running the Pipeline

### 1. Train the Models and Generate Predictions (`main.py`)
To execute the complete end-to-end pipeline (data preprocessing, feature engineering, model training, ablation studies, error analysis, robustness testing, and message generation), run:
```bash
python main.py
```
This generates:
- Saved models in `models/`
- `predictions.csv` with predictions and messages for the `test` set.
- A comprehensive sequence of visualizations in `visualizations/`.
- `ERROR_ANALYSIS.md` in the root folder.

### 2. Evaluate on the Training Data (`evaluate_train.py`)
To evaluate the models specifically across the entirety of the training data file, use:
```bash
python evaluate_train.py
```
This script evaluates the `emotional_state_model.joblib` and `intensity_model.joblib` over `train.xlsx`, generating a detailed classification report saved as `TRAIN_EVALUATION.md`.

### 3. Launching the API
The AI model predictions are served through a localized FastAPI application that can be tested out-of-the-box.
To deploy the prediction server on your local machine:
```bash
uvicorn api.app:app --reload --port 8000
```
- API Docs (Swagger): http://localhost:8000/docs
- API Root: http://localhost:8000/

### 4. Interactive UI Dashboard
You can also launch a visual dashboard using Streamlit to interactively input journal entries and physiological data.
Before running it, make sure you have installed streamlit (`pip install streamlit`).
```bash
streamlit run dashboard.py
```
This will open a web application in your default browser at `http://localhost:8501`.

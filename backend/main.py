# backend/main.py
import os
import sys
import numpy as np
import pandas as pd
import joblib
import shap

from fastapi import FastAPI, HTTPException

# make `src` importable when running from repo root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.schemas import LoanApplication, PredictionResponse, ShapContribution
from src.preprocess import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.utils import load_model, load_preprocessor, MODEL_DIR

app = FastAPI(title="AI Loan Risk & Decision API", version="1.0.0")

MODEL = None
PREPROCESSOR = None
EXPLAINER = None
FEATURE_NAMES = None


@app.on_event("startup")
def load_artifacts():
    global MODEL, PREPROCESSOR, EXPLAINER, FEATURE_NAMES
    try:
        MODEL = load_model()
        PREPROCESSOR = load_preprocessor()
        EXPLAINER = joblib.load(os.path.join(MODEL_DIR, "shap_explainer.pkl"))
        FEATURE_NAMES = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
        print("[startup] Artifacts loaded successfully.")
    except Exception as e:
        print(f"[startup] WARNING: Could not load artifacts: {e}")


def risk_from_prob(p: float) -> str:
    if p < 0.33:
        return "LOW"
    elif p < 0.66:
        return "MEDIUM"
    return "HIGH"


@app.get("/")
def root():
    return {"message": "AI Loan Risk & Decision API is running."}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication):
    if MODEL is None or PREPROCESSOR is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")

    data = application.dict()

    # Build dataframe in same column order as training
    row = {col: [data[col]] for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    df = pd.DataFrame(row)

    X_t = PREPROCESSOR.transform(df)

    proba = float(MODEL.predict_proba(X_t)[0][1])
    decision = int(proba >= 0.5)
    status = "APPROVED" if decision == 0 else "REJECTED"

    # SHAP local explanation
    try:
        shap_vals = EXPLAINER.shap_values(X_t)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_vals = np.array(shap_vals).reshape(-1)
    except Exception:
        shap_vals = np.zeros(len(FEATURE_NAMES))

    # top 5 contributors by absolute impact
    pairs = list(zip(FEATURE_NAMES, shap_vals))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    top = [
        ShapContribution(feature=str(f), value=float(v))
        for f, v in pairs[:5]
    ]

    return PredictionResponse(
        loan_status=status,
        decision=decision,
        default_probability=round(proba, 4),
        risk_category=risk_from_prob(proba),
        top_contributors=top,
    )
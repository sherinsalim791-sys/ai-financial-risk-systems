# AI-Powered Financial Risk & Loan Decision System

End-to-end ML project: loan approval prediction, credit risk classification,
default probability estimation, and Explainable AI (SHAP).

## Stack
- scikit-learn, XGBoost, SHAP, MLflow
- FastAPI (backend), Streamlit (frontend)
- Docker Compose

## Run locally

```bash
# 1. Setup
python -m venv venv && source venv/bin/activate
pip install pandas numpy scikit-learn xgboost shap mlflow fastapi uvicorn streamlit joblib

# 2. Preprocess
python -m src.preprocess

# 3. Train (logs to MLflow)
python -m src.train
mlflow ui        # inspect experiments at http://localhost:5000

# 4. Run API
uvicorn backend.main:app --reload

# 5. Run UI
streamlit run frontend/app.py
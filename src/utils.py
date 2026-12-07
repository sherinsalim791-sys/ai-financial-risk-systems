# src/utils.py
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "credit_risk_dataset.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "credit_risk_processed.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")


def load_raw_data():
    return pd.read_csv(RAW_DATA_PATH)


def save_processed_data(df):
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)


def load_processed_data():
    return pd.read_csv(PROCESSED_DATA_PATH)


def save_model(model, path=MODEL_PATH):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, path)


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def save_preprocessor(preprocessor, path=PREPROCESSOR_PATH):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(preprocessor, path)


def load_preprocessor(path=PREPROCESSOR_PATH):
    return joblib.load(path)
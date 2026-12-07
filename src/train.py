import os
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import shap
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

from src.utils import load_processed_data, save_model, load_preprocessor, MODEL_DIR

from src.preprocess import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    return metrics, y_pred, y_proba


def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss", random_state=42
        ),
    }


def run_training():
    mlflow.set_experiment("loan-risk-default-prediction")

    print("[train] Loading processed data...")
    df = load_processed_data()

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = load_preprocessor()
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    results = {}

    for name, model in get_models().items():
        print(f"\n[train] Training {name}...")
        with mlflow.start_run(run_name=name):
            model.fit(X_train_t, y_train)
            metrics, y_pred, y_proba = evaluate_model(model, X_test_t, y_test)

            for k, v in metrics.items():
                mlflow.log_metric(k, v)
            mlflow.log_param("model_type", name)
            mlflow.sklearn.log_model(model, artifact_path="model")

            cm = confusion_matrix(y_test, y_pred)
            mlflow.log_text(str(cm), "confusion_matrix.txt")

            results[name] = (model, metrics)
            print(f"[train] {name} metrics: {metrics}")

    # ---- Select best model based on ROC-AUC ----
    best_name = max(results, key=lambda k: results[k][1]["roc_auc"])
    best_model, best_metrics = results[best_name]
    print(f"\n[train] BEST MODEL: {best_name} -> ROC-AUC={best_metrics['roc_auc']:.4f}")

    save_model(best_model)
    print(f"[train] Best model saved to {MODEL_DIR}/model.pkl")

    # ---- SHAP Explainer (required for XAI) ----
    print("[train] Building SHAP explainer for best model...")
    try:
        if best_name in ["RandomForest", "XGBoost", "DecisionTree"]:
            explainer = shap.TreeExplainer(best_model)
        else:
            explainer = shap.LinearExplainer(best_model, X_train_t)
        joblib.dump(explainer, os.path.join(MODEL_DIR, "shap_explainer.pkl"))
        print("[train] SHAP explainer saved.")
    except Exception as e:
        print(f"[train] SHAP explainer warning: {e}")

    # Save feature names for API/SHAP
    feature_names = preprocessor.get_feature_names_out().tolist()
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))
    print("[train] Feature names saved.")


if __name__ == "__main__":
    run_training()
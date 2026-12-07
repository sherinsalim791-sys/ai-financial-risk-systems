import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from src.utils import (
    load_raw_data, save_processed_data, save_preprocessor
)

TARGET = "loan_status"

NUMERIC_FEATURES = [
    "person_age", "person_income", "person_emp_length",
    "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_cred_hist_length"
]

CATEGORICAL_FEATURES = [
    "person_home_ownership", "loan_intent", "loan_grade",
    "cb_person_default_on_file"
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Drop duplicates
    df = df.drop_duplicates()

    # 2. Fix age outliers (dataset has ages like 144 -> treat as missing)
    df.loc[df["person_age"] > 100, "person_age"] = np.nan
    df.loc[df["person_emp_length"] > 60, "person_emp_length"] = np.nan

    # 3. Drop rows with missing target
    df = df.dropna(subset=[TARGET])

    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor


def run_preprocessing():
    print("[preprocess] Loading raw data...")
    df = load_raw_data()
    print(f"[preprocess] Raw shape: {df.shape}")

    df = clean_data(df)
    print(f"[preprocess] After cleaning: {df.shape}")

    save_processed_data(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    save_preprocessor(preprocessor)

    print("[preprocess] Preprocessor saved.")
    print(f"[preprocess] Train: {X_train.shape}, Test: {X_test.shape}")

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    run_preprocessing()
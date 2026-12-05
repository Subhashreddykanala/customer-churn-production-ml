"""Data ingestion, cleaning, splitting and the leakage-free preprocessing pipeline.

Leakage prevention:
  * Splitting happens BEFORE any statistic is learned.
  * Imputation / scaling / one-hot encoding live inside a scikit-learn Pipeline and are
    fitted on the training split only.
  * customerID (an identifier) is dropped; the target is never part of the features.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless cleaning only (safe to run before splitting - learns nothing from data)."""
    df = df.copy()
    # TotalCharges is text in the raw file; blanks (new customers, tenure==0) become NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    for col in C.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()
    if C.TARGET in df.columns:
        df[C.TARGET] = df[C.TARGET].map({"Yes": 1, "No": 0}).astype(int)
    return df


def split_data(df: pd.DataFrame):
    """Stratified 70/15/15 split. Returns X_train, X_val, X_test, y_train, y_val, y_test."""
    X, y = df[C.FEATURES], df[C.TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)
    val_frac = C.VAL_SIZE / (1.0 - C.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, stratify=y_tmp, random_state=C.RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), C.NUMERIC_FEATURES),
            ("bin", "passthrough", C.BINARY_NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_pipeline(estimator, scale_numeric: bool = True) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(scale_numeric)), ("model", estimator)])


def prepare_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Clean + select/order the feature columns for unseen data (batch CLI / API)."""
    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    return clean(df[C.FEATURES].copy())[C.FEATURES]

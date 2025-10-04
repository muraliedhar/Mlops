"""
Shared utilities for data loading, preprocessing, training, and evaluation.
Generic enough to be reused by multiple sklearn regressors.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from joblib import dump

DATA_URL = "http://lib.stat.cmu.edu/datasets/boston"
TARGET_COL = "MEDV"
FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]

def load_data() -> pd.DataFrame:
    """
    Reconstruct the Boston Housing dataset from the CMU URL
    exactly as specified in the assignment instructions.
    Returns a DataFrame with columns = FEATURE_NAMES + [TARGET_COL].
    """
    raw_df = pd.read_csv(DATA_URL, sep="\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    df = pd.DataFrame(data, columns=FEATURE_NAMES)
    df[TARGET_COL] = target
    return df

def train_test_split_xy(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    random_state: int = 42
):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def make_pipeline(estimator, scale: bool = True) -> Pipeline:
    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)

def fit_model(pipeline: Pipeline, X_train, y_train) -> Pipeline:
    pipeline.fit(X_train, y_train)
    return pipeline

def evaluate_model(pipeline: Pipeline, X_test, y_test) -> float:
    preds = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    return mse

def save_model(pipeline: Pipeline, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump(pipeline, path)

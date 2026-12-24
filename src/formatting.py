"""Data cleaning and feature/target formatting."""

from __future__ import annotations

import logging
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the DataFrame with missing rows removed."""
    cleaned = df.dropna().copy()
    dropped_rows = len(df) - len(cleaned)
    if dropped_rows > 0:
        logger.info("Dropped %d rows containing null values.", dropped_rows)
    return cleaned


def format_features_and_target(
    df: pd.DataFrame,
    target_column: str,
    drop_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned DataFrame into model-ready feature matrix X and target vector y."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")

    cleaned = clean_dataframe(df)
    columns_to_drop = [col for col in drop_columns if col in cleaned.columns]
    if target_column not in columns_to_drop:
        columns_to_drop.append(target_column)

    X = cleaned.drop(columns=columns_to_drop).copy()
    y = cleaned[target_column].astype(int).copy()

    # Ensure boolean features are cast to numeric for scaler/model consistency.
    bool_cols = X.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        X[col] = X[col].astype(int)

    constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
    if constant_cols:
        logger.warning(
            "Constant feature column(s) detected (zero variance): %s",
            constant_cols,
        )

    logger.info(
        "Formatted dataset: X shape=%s, y shape=%s, positive_rate=%.4f",
        X.shape,
        y.shape,
        float(y.mean()),
    )
    return X, y


def format_inference_features(
    df: pd.DataFrame,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Validate and align incoming records to the exact training feature schema."""
    missing = [col for col in feature_names if col not in df.columns]
    if missing:
        raise ValueError(f"Inference input missing required feature(s): {missing}")

    formatted = df.loc[:, list(feature_names)].copy()
    bool_cols = formatted.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        formatted[col] = formatted[col].astype(int)

    if formatted.isnull().any().any():
        null_cols = formatted.columns[formatted.isnull().any()].tolist()
        raise ValueError(f"Inference input contains null values in: {null_cols}")

    return formatted

"""Data splitting, feature scaling, and class-imbalance resampling."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import ProcessingConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessedDataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_fit: pd.DataFrame
    y_train_fit: pd.Series
    scaler: StandardScaler | None
    feature_names: list[str]


def process_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    config: ProcessingConfig,
) -> ProcessedDataset:
    """Split, scale (fit on train only), and optionally SMOTE-resample training data."""
    stratify_target = y if config.stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify_target,
    )
    feature_names = list(X_train.columns)
    logger.info(
        "Split data: train=%d rows, test=%d rows (stratify=%s)",
        len(X_train),
        len(X_test),
        config.stratify,
    )

    scaler: StandardScaler | None = None
    if config.scale_features:
        scaler = StandardScaler()
        X_train_processed = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=feature_names,
            index=X_train.index,
        )
        X_test_processed = pd.DataFrame(
            scaler.transform(X_test),
            columns=feature_names,
            index=X_test.index,
        )
        logger.info("Applied StandardScaler (fit on training split only).")
    else:
        X_train_processed = X_train.copy()
        X_test_processed = X_test.copy()

    if config.use_smote:
        before_counts = y_train.value_counts().to_dict()
        smote = SMOTE(random_state=config.smote_random_state)
        X_res, y_res = smote.fit_resample(X_train_processed, y_train)
        X_train_fit = pd.DataFrame(X_res, columns=feature_names)
        y_train_fit = pd.Series(y_res, name=y_train.name)
        logger.info(
            "Applied SMOTE: before=%s, after=%s",
            before_counts,
            y_train_fit.value_counts().to_dict(),
        )
    else:
        X_train_fit = X_train_processed.copy()
        y_train_fit = y_train.copy()

    return ProcessedDataset(
        X_train=X_train_processed,
        X_test=X_test_processed,
        y_train=y_train,
        y_test=y_test,
        X_train_fit=X_train_fit,
        y_train_fit=y_train_fit,
        scaler=scaler,
        feature_names=feature_names,
    )


def save_processed_splits(dataset: ProcessedDataset, output_dir: str | Path) -> None:
    """Persist processed train/test splits as CSV files for auditability."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset.X_train_fit.assign(target=dataset.y_train_fit.values).to_csv(
        out / "train.csv", index=False
    )
    dataset.X_test.assign(target=dataset.y_test.values).to_csv(
        out / "test.csv", index=False
    )
    logger.info("Saved processed splits to %s", out)

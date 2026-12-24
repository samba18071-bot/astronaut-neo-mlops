"""Model training, hyperparameter tuning, and versioned artifact bundling."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from src.config import TrainingConfig, TuningConfig
from src.evaluation import evaluate_model
from src.processing import ProcessedDataset

logger = logging.getLogger(__name__)

MODEL_REGISTRY: dict[str, type[Any]] = {
    "LogisticRegression": LogisticRegression,
    "RandomForestClassifier": RandomForestClassifier,
    "DecisionTreeClassifier": DecisionTreeClassifier,
}


def build_models(config: TrainingConfig) -> dict[str, Any]:
    """Instantiate baseline models from configuration."""
    models: dict[str, Any] = {}
    for name, spec in config.models.items():
        class_name = spec["class"]
        if class_name not in MODEL_REGISTRY:
            raise ValueError(f"Unsupported model class: {class_name}")
        params = spec.get("params", {}) or {}
        models[name] = MODEL_REGISTRY[class_name](**params)
    return models


def train_and_evaluate_baselines(
    dataset: ProcessedDataset,
    config: TrainingConfig,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Train all baseline models on the processed training set and evaluate on test."""
    models = build_models(config)
    metrics_by_model: dict[str, dict[str, Any]] = {}

    for name, model in models.items():
        logger.info("Training baseline model: %s", name)
        model.fit(dataset.X_train_fit, dataset.y_train_fit)
        metrics_by_model[name] = evaluate_model(
            model, dataset.X_test, dataset.y_test, label=name
        )
    return models, metrics_by_model


def tune_random_forest(
    dataset: ProcessedDataset,
    tuning_config: TuningConfig,
    random_state: int = 42,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Run GridSearchCV on RandomForestClassifier using configured metric."""
    logger.info(
        "Starting GridSearchCV (scoring=%s, cv=%d, n_jobs=%d)...",
        tuning_config.scoring,
        tuning_config.cv,
        tuning_config.n_jobs,
    )
    rf = RandomForestClassifier(random_state=random_state)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=tuning_config.param_grid,
        cv=tuning_config.cv,
        n_jobs=tuning_config.n_jobs,
        verbose=1,
        scoring=tuning_config.scoring,
    )
    grid_search.fit(dataset.X_train_fit, dataset.y_train_fit)
    tuning_summary: dict[str, Any] = {
        "best_params": grid_search.best_params_,
        "best_cv_score": float(grid_search.best_score_),
        "scoring": tuning_config.scoring,
    }
    logger.info(
        "GridSearchCV completed: best_%s=%.4f, params=%s",
        tuning_config.scoring,
        tuning_summary["best_cv_score"],
        tuning_summary["best_params"],
    )
    return grid_search.best_estimator_, tuning_summary


def save_model_bundle(
    output_path: str | Path,
    *,
    model: Any,
    model_name: str,
    scaler: Any,
    feature_names: list[str],
    metrics: dict[str, Any],
    ingestion_metadata: dict[str, object],
    config_hash: str,
    tuning_summary: dict[str, Any] | None = None,
) -> Path:
    """Save model, preprocessing scaler, schema, and lineage metadata as one bundle."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "model_name": model_name,
        "scaler": scaler,
        "feature_names": feature_names,
        "metrics": metrics,
        "metadata": {
            "version": f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{config_hash}",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_hash": config_hash,
            "dataset_sha256": ingestion_metadata.get("sha256"),
            "dataset_rows": ingestion_metadata.get("rows"),
            "tuning": tuning_summary,
        },
    }
    joblib.dump(bundle, path)
    logger.info("Saved versioned model bundle (%s) to %s", bundle["metadata"]["version"], path)
    return path

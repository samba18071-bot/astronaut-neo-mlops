"""End-to-end MLOps pipeline entrypoint for NEO hazardous asteroid classification.

Usage:
    python pipeline.py --mode train --config config/config.yaml
    python pipeline.py --mode train --config config/config.yaml --skip-tuning
    python pipeline.py --mode predict --input neo.csv --output predictions.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn

from src.config import load_config
from src.evaluation import (
    check_promotion_gates,
    evaluate_model,
    save_metrics_report,
)
from src.formatting import format_features_and_target
from src.inference import predict_csv
from src.ingestion import ingest_csv
from src.processing import process_dataset, save_processed_splits
from src.training import (
    save_model_bundle,
    train_and_evaluate_baselines,
    tune_random_forest,
)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def run_training_pipeline(
    config_path: str,
    *,
    skip_tuning: bool = False,
    save_splits: bool = False,
) -> int:
    logger = logging.getLogger("pipeline.train")
    config = load_config(config_path)

    # 1. Ingestion
    raw_df, ingestion_meta = ingest_csv(
        config.data.raw_path,
        config.data.required_columns,
    )

    # 2. Formatting
    X, y = format_features_and_target(
        raw_df,
        target_column=config.data.target_column,
        drop_columns=config.data.drop_columns,
    )

    # 3. Processing (split, scale, SMOTE)
    dataset = process_dataset(X, y, config.processing)
    if save_splits:
        save_processed_splits(dataset, config.artifacts.processed_dir)

    # 4. Configure MLflow tracking (defaults to local `mlflow ui` server)
    import os

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("astronaut")

    # 5. Baseline Training & Evaluation (logged to MLflow)
    baseline_models, baseline_metrics = train_and_evaluate_baselines(
        dataset, config.training
    )
    for model_name, metrics in baseline_metrics.items():
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "test_size": config.processing.test_size,
                    "stratify": config.processing.stratify,
                    "scale_features": config.processing.scale_features,
                    "use_smote": config.processing.use_smote,
                    "config_hash": config.config_hash(),
                }
            )
            mlflow.set_tag("dataset_sha256", str(ingestion_meta.get("sha256", "")))
            mlflow.log_metrics(
                {
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                }
            )
            mlflow.sklearn.log_model(
                baseline_models[model_name],
                name="model",
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

    # Select best baseline by recall as fallback / comparison anchor
    best_model_name = max(
        baseline_metrics,
        key=lambda name: baseline_metrics[name]["recall"],
    )
    best_model = baseline_models[best_model_name]
    best_metrics = baseline_metrics[best_model_name]
    tuning_summary = None

    # 5. Optional Hyperparameter Tuning (GridSearchCV on RandomForest)
    if config.training.tuning.enabled and not skip_tuning:
        tuned_rf, tuning_summary = tune_random_forest(
            dataset, config.training.tuning
        )
        tuned_metrics = evaluate_model(
            tuned_rf,
            dataset.X_test,
            dataset.y_test,
            label="random_forest_tuned",
        )
        best_model_name = "random_forest_tuned"
        best_model = tuned_rf
        best_metrics = tuned_metrics
    else:
        logger.info("Skipping GridSearchCV tuning; using best baseline: %s", best_model_name)

    # 6. Promotion Gate Check
    gates_passed, gate_failures = check_promotion_gates(
        best_metrics, config.evaluation.promotion_gates
    )
    report = {
        "config_hash": config.config_hash(),
        "ingestion": ingestion_meta,
        "selected_model": best_model_name,
        "selected_metrics": best_metrics,
        "baseline_metrics": baseline_metrics,
        "tuning": tuning_summary,
        "promotion_gates": {
            "passed": gates_passed,
            "rules": config.evaluation.promotion_gates,
            "failures": gate_failures,
        },
    }

    metrics_path = config.artifacts.output_dir / config.artifacts.metrics_filename
    save_metrics_report(report, metrics_path)

    if not gates_passed:
        logger.error("Promotion gates FAILED: %s", gate_failures)
        return 1

    bundle_path = config.artifacts.output_dir / config.artifacts.bundle_filename
    save_model_bundle(
        bundle_path,
        model=best_model,
        model_name=best_model_name,
        scaler=dataset.scaler,
        feature_names=dataset.feature_names,
        metrics=best_metrics,
        ingestion_metadata=ingestion_meta,
        config_hash=config.config_hash(),
        tuning_summary=tuning_summary,
    )
    logger.info("Pipeline completed successfully. Selected model: %s", best_model_name)
    return 0


def run_prediction_pipeline(
    config_path: str,
    input_csv: str,
    output_csv: str,
    bundle_override: str | None = None,
) -> int:
    config = load_config(config_path)
    bundle_path = (
        Path(bundle_override)
        if bundle_override
        else config.artifacts.output_dir / config.artifacts.bundle_filename
    )
    predict_csv(bundle_path, input_csv, output_csv)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps pipeline for Near-Earth Object hazardous classification."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "predict"],
        default="train",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML pipeline configuration.",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip GridSearchCV hyperparameter tuning for faster runs.",
    )
    parser.add_argument(
        "--save-splits",
        action="store_true",
        help="Persist processed train/test CSV splits.",
    )
    parser.add_argument(
        "--input",
        dest="input_csv",
        help="Input CSV path (required when --mode predict).",
    )
    parser.add_argument(
        "--output",
        dest="output_csv",
        default="artifacts/predictions.csv",
        help="Output CSV path for predictions.",
    )
    parser.add_argument(
        "--bundle",
        dest="bundle_path",
        default=None,
        help="Optional override path to model_bundle.joblib.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    if args.mode == "train":
        return run_training_pipeline(
            args.config,
            skip_tuning=args.skip_tuning,
            save_splits=args.save_splits,
        )
    if not args.input_csv:
        raise ValueError("--input is required when --mode predict is selected.")
    return run_prediction_pipeline(
        args.config,
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        bundle_override=args.bundle_path,
    )


if __name__ == "__main__":
    sys.exit(main())

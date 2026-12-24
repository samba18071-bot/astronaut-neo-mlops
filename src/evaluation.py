"""Model evaluation metrics and automated promotion gates."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)


def evaluate_predictions(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Compute classification metrics, confusion matrix, and full report."""
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }
    return metrics


def evaluate_model(model: Any, X_test: Any, y_test: Any, label: str = "model") -> dict[str, Any]:
    """Run predictions on test data and log summary metrics."""
    y_pred = model.predict(X_test)
    metrics = evaluate_predictions(y_test, y_pred)
    logger.info(
        "[%s] accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        label,
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    )
    return metrics


def check_promotion_gates(
    metrics: dict[str, Any],
    promotion_gates: dict[str, dict[str, Any]],
) -> tuple[bool, dict[str, str]]:
    """Evaluate metrics against configured promotion thresholds.

    Returns (passed, failures_dict).
    """
    failures: dict[str, str] = {}
    for metric_name, rule in promotion_gates.items():
        if metric_name not in metrics:
            failures[metric_name] = "missing metric"
            continue
        value = float(metrics[metric_name])
        op = rule["op"]
        threshold = float(rule["threshold"])
        if op == "min" and value < threshold:
            failures[metric_name] = f"{value:.4f} < min {threshold:.4f}"
        elif op == "max" and value > threshold:
            failures[metric_name] = f"{value:.4f} > max {threshold:.4f}"
    return (len(failures) == 0), failures


def save_metrics_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write evaluation metrics report to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    logger.info("Saved metrics report to %s", path)
    return path

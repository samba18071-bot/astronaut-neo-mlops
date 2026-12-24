"""Inference module for loading a versioned model bundle and scoring records."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.formatting import format_inference_features

logger = logging.getLogger(__name__)


def load_model_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Load a previously saved model bundle from disk."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}")
    return joblib.load(path)


def predict_dataframe(
    bundle: dict[str, Any],
    input_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate input schema, apply saved scaler, and return predictions."""
    feature_names: list[str] = bundle["feature_names"]
    features = format_inference_features(input_df, feature_names)

    scaler = bundle.get("scaler")
    if scaler is not None:
        features = pd.DataFrame(
            scaler.transform(features),
            columns=feature_names,
            index=features.index,
        )

    model = bundle["model"]
    predictions = model.predict(features)
    result = pd.DataFrame({"hazardous_prediction": predictions.astype(bool)}, index=input_df.index)

    if hasattr(model, "predict_proba"):
        result["hazardous_probability"] = model.predict_proba(features)[:, 1]

    result["model_version"] = bundle["metadata"]["version"]
    return result


def predict_csv(
    bundle_path: str | Path,
    input_csv: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Score a CSV file using a saved model bundle and optionally write results."""
    bundle = load_model_bundle(bundle_path)
    df = pd.read_csv(input_csv)
    preds = predict_dataframe(bundle, df)
    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(out_path, index=False)
        logger.info("Saved %d predictions to %s", len(preds), out_path)
    return preds

"""Production FastAPI inference service for NEO hazardous classification."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from src.inference import load_model_bundle, predict_dataframe

logger = logging.getLogger(__name__)

DEFAULT_BUNDLE_PATH = "artifacts/model_bundle.joblib"
resources: dict[str, Any] = {}


class NeoFeatures(BaseModel):
    """Input schema matching the 6 features used to train the NEO classifier."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "est_diameter_min": 0.2658,
                "est_diameter_max": 0.5943,
                "relative_velocity": 73588.7267,
                "miss_distance": 61438126.524,
                "sentry_object": False,
                "absolute_magnitude": 20.0,
            }
        }
    )

    est_diameter_min: float = Field(..., ge=0.0, description="Minimum estimated diameter (km).")
    est_diameter_max: float = Field(..., ge=0.0, description="Maximum estimated diameter (km).")
    relative_velocity: float = Field(..., ge=0.0, description="Relative velocity (km/h).")
    miss_distance: float = Field(..., ge=0.0, description="Miss distance from Earth (km).")
    sentry_object: bool = Field(..., description="Whether the object is tracked by Sentry.")
    absolute_magnitude: float = Field(..., description="Intrinsic brightness (H magnitude).")


class PredictionResponse(BaseModel):
    """Output schema returned by /predict."""

    hazardous_prediction: bool = Field(..., description="Predicted hazard classification.")
    hazardous_probability: float | None = Field(
        default=None, description="Estimated probability of being hazardous."
    )
    model_version: str = Field(..., description="Version of the serving model bundle.")
    status: str = Field(default="success")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized model bundle once at startup and clean up on shutdown."""
    bundle_path = os.getenv("MODEL_BUNDLE_PATH", DEFAULT_BUNDLE_PATH)
    resources["bundle"] = load_model_bundle(bundle_path)
    logger.info(
        "Loaded model bundle '%s' (version=%s) from %s",
        resources["bundle"].get("model_name"),
        resources["bundle"]["metadata"]["version"],
        bundle_path,
    )
    yield
    resources.clear()
    logger.info("Application teardown complete.")


app = FastAPI(
    title="NEO Hazardous Asteroid Classification API",
    description="Real-time inference API backed by the versioned MLOps model bundle.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> dict[str, str]:
    """Liveness/readiness probe for cloud orchestrators."""
    bundle = resources.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model engine uninitialized.",
        )
    return {
        "status": "healthy",
        "service": "neo-inference-engine",
        "model_version": str(bundle["metadata"]["version"]),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict(payload: NeoFeatures) -> PredictionResponse:
    """Validate input, apply saved preprocessing scaler, and return hazard prediction."""
    bundle = resources.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model engine uninitialized.",
        )
    try:
        input_df = pd.DataFrame([payload.model_dump()])
        result_df = predict_dataframe(bundle, input_df)
        row = result_df.iloc[0]
        prob = (
            float(row["hazardous_probability"])
            if "hazardous_probability" in result_df.columns
            else None
        )
        return PredictionResponse(
            hazardous_prediction=bool(row["hazardous_prediction"]),
            hazardous_probability=prob,
            model_version=str(row["model_version"]),
            status="success",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {exc}",
        ) from exc

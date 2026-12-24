"""Production FastAPI inference service for NEO hazardous classification."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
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
    drift_warnings: list[str] = Field(
        default_factory=list,
        description="Warnings if any input feature is an extreme outlier vs training data.",
    )
    status: str = Field(default="success")


HOME_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NEO Hazardous Asteroid Predictor</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0b1120; color: #e2e8f0; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }
    .card {
      width: 100%; max-width: 640px; background: #111827;
      border: 1px solid #1f2937; border-radius: 14px; padding: 28px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    }
    h1 { margin: 0 0 6px; font-size: 1.45rem; color: #f8fafc; }
    .sub { margin: 0 0 20px; color: #94a3b8; font-size: 0.92rem; }
    .links { display: flex; gap: 10px; margin-bottom: 22px; flex-wrap: wrap; }
    .links a {
      font-size: 0.82rem; color: #38bdf8; text-decoration: none;
      border: 1px solid #1e3a5f; padding: 5px 11px; border-radius: 999px;
      background: #0f172a;
    }
    .links a:hover { border-color: #38bdf8; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    label { display: block; font-size: 0.8rem; color: #94a3b8; margin-bottom: 5px; }
    input, select {
      width: 100%; padding: 9px 11px; border-radius: 8px;
      border: 1px solid #334155; background: #0f172a; color: #f1f5f9;
      font-size: 0.92rem;
    }
    button {
      margin-top: 18px; width: 100%; padding: 11px; border: 0; border-radius: 8px;
      background: #2563eb; color: #fff; font-weight: 600; font-size: 0.95rem;
      cursor: pointer;
    }
    button:hover { background: #1d4ed8; }
    .result {
      margin-top: 18px; padding: 14px; border-radius: 10px;
      background: #0f172a; border: 1px solid #334155; display: none;
    }
    .badge {
      display: inline-block; padding: 4px 10px; border-radius: 999px;
      font-size: 0.82rem; font-weight: 600; margin-bottom: 8px;
    }
    .danger { background: #7f1d1d; color: #fecaca; }
    .safe { background: #14532d; color: #bbf7d0; }
    .warn { margin-top: 8px; font-size: 0.82rem; color: #fbbf24; }
    @media (max-width: 520px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="card">
    <h1>NEO Hazardous Asteroid Predictor</h1>
    <p class="sub">Real-time ML inference powered by FastAPI, Docker, MLflow, and Azure Container Apps.</p>
    <div class="links">
      <a href="/docs">Swagger API Docs</a>
      <a href="/health">Health Check</a>
      <a href="/model-info">Model Info</a>
    </div>
    <form id="predict-form">
      <div class="grid">
        <div>
          <label for="est_diameter_min">Est. Diameter Min (km)</label>
          <input id="est_diameter_min" type="number" step="any" min="0" value="0.2658" required />
        </div>
        <div>
          <label for="est_diameter_max">Est. Diameter Max (km)</label>
          <input id="est_diameter_max" type="number" step="any" min="0" value="0.5943" required />
        </div>
        <div>
          <label for="relative_velocity">Relative Velocity (km/h)</label>
          <input id="relative_velocity" type="number" step="any" min="0" value="73588.7267" required />
        </div>
        <div>
          <label for="miss_distance">Miss Distance (km)</label>
          <input id="miss_distance" type="number" step="any" min="0" value="61438126.524" required />
        </div>
        <div>
          <label for="absolute_magnitude">Absolute Magnitude (H)</label>
          <input id="absolute_magnitude" type="number" step="any" value="20.0" required />
        </div>
        <div>
          <label for="sentry_object">Sentry Object</label>
          <select id="sentry_object">
            <option value="false" selected>False</option>
            <option value="true">True</option>
          </select>
        </div>
      </div>
      <button type="submit">Predict Hazard Risk</button>
    </form>
    <div id="result" class="result"></div>
  </div>
  <script>
    const form = document.getElementById("predict-form");
    const resultDiv = document.getElementById("result");
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        est_diameter_min: parseFloat(document.getElementById("est_diameter_min").value),
        est_diameter_max: parseFloat(document.getElementById("est_diameter_max").value),
        relative_velocity: parseFloat(document.getElementById("relative_velocity").value),
        miss_distance: parseFloat(document.getElementById("miss_distance").value),
        absolute_magnitude: parseFloat(document.getElementById("absolute_magnitude").value),
        sentry_object: document.getElementById("sentry_object").value === "true",
      };
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      resultDiv.style.display = "block";
      if (!res.ok) {
        resultDiv.innerHTML = `<span class="badge danger">Error ${res.status}</span><div>${JSON.stringify(data.detail)}</div>`;
        return;
      }
      const cls = data.hazardous_prediction ? "danger" : "safe";
      const label = data.hazardous_prediction ? "POTENTIALLY HAZARDOUS" : "NON-HAZARDOUS";
      const prob = data.hazardous_probability !== null ? (data.hazardous_probability * 100).toFixed(2) + "%" : "N/A";
      const warns = (data.drift_warnings || []).length
        ? `<div class="warn">Drift warning: ${data.drift_warnings.join("; ")}</div>`
        : "";
      resultDiv.innerHTML = `
        <span class="badge ${cls}">${label}</span>
        <div>Probability: <strong>${prob}</strong></div>
        <div style="font-size:0.8rem;color:#94a3b8;margin-top:4px;">Model version: ${data.model_version}</div>
        ${warns}
      `;
    });
  </script>
</body>
</html>
"""


def detect_feature_drift(bundle: dict[str, Any], payload: NeoFeatures) -> list[str]:
    """Flag numeric inputs far outside the training distribution (|z-score| > 5)."""
    scaler = bundle.get("scaler")
    feature_names: list[str] = bundle.get("feature_names", [])
    if scaler is None or not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        return []
    values = payload.model_dump()
    warnings: list[str] = []
    for idx, name in enumerate(feature_names):
        if name not in values or name == "sentry_object":
            continue
        scale = float(scaler.scale_[idx])
        if scale == 0.0:
            continue
        z_score = abs((float(values[name]) - float(scaler.mean_[idx])) / scale)
        if z_score > 5.0:
            warnings.append(f"{name} is {z_score:.1f} std devs from training mean")
    return warnings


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


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    """Serve a lightweight interactive web UI at the root URL."""
    return HTMLResponse(content=HOME_PAGE_HTML)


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


@app.get("/model-info", status_code=status.HTTP_200_OK)
def model_info() -> dict[str, Any]:
    """Expose serving model metadata, features, and evaluation metrics."""
    bundle = resources.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model engine uninitialized.",
        )
    metrics = bundle.get("metrics", {})
    return {
        "model_name": bundle.get("model_name"),
        "model_version": bundle["metadata"]["version"],
        "feature_names": bundle.get("feature_names", []),
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
        },
        "dataset_rows": bundle["metadata"].get("dataset_rows"),
        "dataset_sha256": bundle["metadata"].get("dataset_sha256"),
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
        drift_warnings = detect_feature_drift(bundle, payload)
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
            drift_warnings=drift_warnings,
            status="success",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {exc}",
        ) from exc

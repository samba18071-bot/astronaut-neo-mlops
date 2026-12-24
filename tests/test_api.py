"""Automated integration tests for the FastAPI NEO inference service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import app


def test_home_page_returns_html() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "NEO Hazardous Asteroid Predictor" in response.text


def test_model_info_returns_metadata() -> None:
    with TestClient(app) as client:
        response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "model_version" in data
    assert len(data["feature_names"]) == 6
    assert "recall" in data["metrics"]


def test_health_check_returns_200() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["service"] == "neo-inference-engine"
    assert "model_version" in body


def test_prediction_valid_payload_returns_200() -> None:
    payload = {
        "est_diameter_min": 0.2658,
        "est_diameter_max": 0.5943,
        "relative_velocity": 73588.7267,
        "miss_distance": 61438126.524,
        "sentry_object": False,
        "absolute_magnitude": 20.0,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["hazardous_prediction"], bool)
    assert data["hazardous_probability"] is None or (
        0.0 <= data["hazardous_probability"] <= 1.0
    )
    assert isinstance(data["model_version"], str)
    assert data["status"] == "success"


def test_prediction_missing_feature_returns_422() -> None:
    payload = {
        "est_diameter_min": 0.2658,
        "relative_velocity": 73588.7267,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_prediction_negative_diameter_returns_422() -> None:
    payload = {
        "est_diameter_min": -1.0,
        "est_diameter_max": 0.5943,
        "relative_velocity": 73588.7267,
        "miss_distance": 61438126.524,
        "sentry_object": False,
        "absolute_magnitude": 20.0,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_prediction_outlier_flags_drift_warning() -> None:
    payload = {
        "est_diameter_min": 500.0,
        "est_diameter_max": 900.0,
        "relative_velocity": 73588.7267,
        "miss_distance": 61438126.524,
        "sentry_object": False,
        "absolute_magnitude": 20.0,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["drift_warnings"]) >= 1

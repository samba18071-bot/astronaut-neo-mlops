from fastapi.testclient import TestClient

from app import app


VALID_PAYLOAD = {
    "est_diameter_min": 0.12,
    "est_diameter_max": 0.27,
    "relative_velocity": 48000.0,
    "miss_distance": 1500000.0,
    "sentry_object": False,
    "absolute_magnitude": 21.5,
}


def test_predict_rejects_negative_diameter() -> None:
    payload = {**VALID_PAYLOAD, "est_diameter_min": -0.5}
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_missing_miss_distance() -> None:
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "miss_distance"}
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_triggers_five_sigma_drift_warning() -> None:
    payload = {**VALID_PAYLOAD, "relative_velocity": 1e9}
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["drift_warnings"]) > 0

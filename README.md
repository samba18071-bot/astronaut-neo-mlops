# Near-Earth Object (NEO) Hazardous Asteroid Classifier — End-to-End MLOps Pipeline

[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/deploy.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/Serving-FastAPI-009688?logo=fastapi&logoColor=white)](app.py)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)](pipeline.py)
[![DVC](https://img.shields.io/badge/Data-DVC-945DD6?logo=dvc&logoColor=white)](neo.csv.dvc)
[![Docker](https://img.shields.io/badge/Container-Multi--Stage%20Docker-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Azure](https://img.shields.io/badge/Cloud-Azure%20Container%20Apps-0078D4?logo=microsoft-azure&logoColor=white)](.github/workflows/deploy.yml)

Production-ready MLOps system that predicts whether a Near-Earth Object (asteroid) is **potentially hazardous** using NASA NEO tabular telemetry (`90,836` rows, `~9.73%` positive class). Built from a monolithic notebook into a modular, reproducible, tested, containerized, and cloud-deployed inference service.

> See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full system diagrams, request sequence flows, data leakage controls, security hardening, and Azure infrastructure details.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["Data & Lineage"]
        A["neo.csv (90,836 rows)"] --> B["DVC Pointer (neo.csv.dvc)"]
        A --> C["src/ingestion.py (Schema & SHA-256)"]
    end

    subgraph Pipeline["Modular ML Pipeline"]
        C --> D["src/formatting.py (Clean & Cast)"]
        D --> E["src/processing.py (Stratified Split, StandardScaler, SMOTE)"]
        E --> F["src/training.py (Baselines + GridSearchCV)"]
        F --> G["src/evaluation.py (Metrics & Promotion Gates)"]
    end

    subgraph Tracking["Artifacts & Registry"]
        F --> H["MLflow Tracking (astronaut)"]
        G --> I["artifacts/model_bundle.joblib (Model + Scaler + Schema)"]
        G --> J["artifacts/metrics.json"]
    end

    subgraph Serving["Inference Service"]
        I --> K["FastAPI + Pydantic (app.py)"]
        K --> L["Multi-Stage Docker (non-root appuser)"]
    end

    subgraph Cloud["CI/CD & Cloud (Azure)"]
        L --> M["GitHub Actions (pytest + integrity check)"]
        M --> N["Azure Container Registry (ACR)"]
        N --> O["Azure Container Apps (HTTPS /docs /health /predict)"]
    end
```

### CI/CD Workflow (`main` branch)

```mermaid
flowchart LR
    P["git push origin main"] --> CI["validate-and-test: Python 3.11, Bundle Check, pytest"]
    CI -->|Pass| Auth["azure/login@v2 (AZURE_CREDENTIALS)"]
    Auth --> Build["az acr build (Tag: SHA & latest)"]
    Build --> Deploy["az containerapp update (Rolling Update)"]
```

---

## Project Structure

```text
astronaut/
├── .github/workflows/
│   └── deploy.yml              # CI/CD: pytest + model check → ACR build → ACA deploy
├── config/
│   └── config.yaml             # Centralized paths, features, splits, tuning, promotion gates
├── docs/screenshots/           # Verified dashboard, API, and cloud screenshots
├── src/
│   ├── __init__.py
│   ├── config.py               # Typed dataclass config loader + deterministic SHA-256 hash
│   ├── ingestion.py            # CSV ingestion, schema validation, SHA-256 lineage
│   ├── formatting.py           # Null removal, bool→int casting, constant-column check, alignment
│   ├── processing.py           # Stratified split, StandardScaler (train-only), SMOTE (train-only)
│   ├── training.py             # Baseline models, GridSearchCV tuning, versioned bundle export
│   ├── evaluation.py           # Metrics, confusion matrix, automated promotion gates, JSON report
│   └── inference.py            # Loads versioned bundle & scores DataFrames/CSVs with parity
├── tests/
│   └── test_api.py             # FastAPI TestClient integration tests (200 / 422 contracts)
├── artifacts/
│   ├── model_bundle.joblib     # Bundled model + scaler + feature_names + metadata
│   └── metrics.json            # Full evaluation report & promotion gate results
├── app.py                      # FastAPI + Pydantic real-time inference server
├── pipeline.py                 # End-to-end CLI orchestrator (--mode train | predict)
├── Dockerfile                  # Multi-stage python:3.11-slim build (non-root appuser)
├── requirements.txt            # Training, tracking, testing & dev dependencies
├── requirements-serve.txt      # Slim serving-only dependencies for Docker runtime
├── neo.csv.dvc                 # DVC pointer tracking raw dataset version
└── pytest.ini                  # Pytest path configuration
```

---

## Model Performance & Promotion Gates

Evaluated on the stratified held-out test set (`27,251` rows; `2,652` hazardous, `24,599` non-hazardous) after `StandardScaler` and train-only `SMOTE` resampling.

| Model | Accuracy | Precision | Recall | F1 Score | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`logistic_regression`** | 0.7843 | 0.3010 | **0.9201** | 0.4536 | Yes (best recall) |
| `random_forest` | **0.8947** | **0.4673** | 0.5867 | **0.5202** | — |
| `decision_tree` | 0.8830 | 0.4243 | 0.5671 | 0.4854 | — |

**Automated Promotion Gates** (from [config/config.yaml](config/config.yaml)):
- `recall >= 0.60` → **PASS** (`0.9201`)
- `f1 >= 0.45` → **PASS** (`0.4536`)
- **Confusion Matrix (`logistic_regression`):** `TN = 18,933`, `FP = 5,666`, `FN = 212`, `TP = 2,440`

---

## Screenshots

### 1. MLflow Experiment Tracking — Metrics Comparison
![MLflow Experiment Metrics Comparison](docs/screenshots/mlflow-metrics.png)

### 2. MLflow Logged Models
![MLflow Logged Models](docs/screenshots/mlflow-models.png)

### 3. Postman API Verification (`POST /predict` → `200 OK`, `58 ms`)
![Postman Prediction Response](docs/screenshots/postman-predict.png)

### 4. Azure Container Apps Deployment (Private Details Redacted)
![Azure Container Apps Overview](docs/screenshots/azure-deployment.png)

---

## Quick Start

### 1. Local Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data Setup (`neo.csv`)
Raw data (`neo.csv`, 90,836 rows) is tracked with DVC (`neo.csv.dvc`). Pull it from your configured remote or download the NASA Near-Earth Object dataset and place it in the project root:

```bash
dvc pull
```
### 2. Run the Training Pipeline & MLflow UI
```bash
# Fast baseline training (skips GridSearchCV)
python pipeline.py --mode train --skip-tuning

# Full pipeline including GridSearchCV hyperparameter tuning
python pipeline.py --mode train --config config/config.yaml

# Launch MLflow UI at http://127.0.0.1:5000
mlflow ui --host 127.0.0.1 --port 5000
```

### 3. Run the FastAPI Inference Service
```bash
uvicorn app:app --reload --port 8000
# Interactive Swagger UI: http://127.0.0.1:8000/docs
```

### 4. Run Automated Tests
```bash
pytest tests/ -v
```

### 5. Build & Run with Docker
```bash
docker build -t neo-api:v1 .
docker run -d --name neo-api -p 8000:8000 neo-api:v1
```

---

## API Reference

### `GET /`
Serves a built-in dark-mode interactive **NEO Hazardous Asteroid Predictor** web UI with links to `/docs`, `/health`, and `/model-info`.

### `GET /health`
Returns `200 OK` when the versioned model bundle is loaded in memory (`503` otherwise).

### `GET /model-info`
Returns the serving model name, version, feature schema, dataset lineage hash, and evaluation metrics.

### `POST /predict`
Validates all 6 input features with Pydantic (`422 Unprocessable Entity` on missing fields or negative physical quantities), applies the saved `StandardScaler` before inference, and emits `drift_warnings` whenever any numeric input is more than `5` standard deviations from the training mean.

**Request:**
```json
{
  "est_diameter_min": 0.2658,
  "est_diameter_max": 0.5943,
  "relative_velocity": 73588.7267,
  "miss_distance": 61438126.524,
  "sentry_object": false,
  "absolute_magnitude": 20.0
}
```

**Response (`200 OK`):**
```json
{
  "hazardous_prediction": true,
  "hazardous_probability": 0.8244518132385583,
  "model_version": "20261224T133149Z-20f37defef4c",
  "status": "success"
}
```

---

## Cloud Deployment & Cost Governance (Azure)

Deployed via **Azure Container Registry (`mymlregistry2026`)** → **Azure Container Apps (`ml-prediction-app`)** in `centralindia` on port `8000` with external HTTPS ingress.

- **CI/CD Trigger:** Push to `main` runs [.github/workflows/deploy.yml](.github/workflows/deploy.yml) using GitHub Secret `AZURE_CREDENTIALS`.
- **Immutable Tagging:** Every image is tagged with `${{ github.sha }}` for auditability and instant rollback.
- **Teardown (stop storage/registry charges):**
  ```bash
  az group delete --name my-ml-rg --yes --no-wait
  ```

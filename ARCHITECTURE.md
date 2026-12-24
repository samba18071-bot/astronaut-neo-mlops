# System Architecture — NEO Hazardous Asteroid MLOps Platform

> End-to-end architecture reference covering data lineage, modular training, experiment tracking, real-time serving, drift detection, containerization, and automated Azure deployment.

---

## 1. High-Level Platform Architecture

```mermaid
flowchart TB
    subgraph SRC["1. Data & Versioning Layer"]
        CSV["neo.csv\n90,836 rows · 10 cols"]
        DVC["DVC Pointer\nneo.csv.dvc"]
        CFG["config/config.yaml\nCentralized YAML Contract"]
        CSV -. "MD5 tracked" .-> DVC
    end

    subgraph PIPE["2. Modular Training Pipeline (pipeline.py)"]
        ING["src/ingestion.py\nSchema Validation\nSHA-256 Lineage"]
        FMT["src/formatting.py\nNull Cleaning · Bool→Int\nZero-Variance Warning"]
        PRO["src/processing.py\nStratified 70/30 Split\nStandardScaler · SMOTE (Train Only)"]
        TRN["src/training.py\nBaselines + GridSearchCV\nBundle Packaging"]
        EVL["src/evaluation.py\nMetrics · Confusion Matrix\nPromotion Gates"]
        ING --> FMT --> PRO --> TRN --> EVL
    end

    subgraph REG["3. Tracking & Artifact Layer"]
        MLF["MLflow Tracking Server\nExperiment: astronaut\nParams · Metrics · Models"]
        BND["artifacts/model_bundle.joblib\nModel + Scaler + Schema + Metadata"]
        REP["artifacts/metrics.json\nFull Evaluation Report"]
    end

    subgraph SRV["4. Real-Time Inference Layer"]
        UI["Interactive Web UI\nGET /"]
        API["FastAPI + Pydantic\napp.py"]
        INF["src/inference.py\nShared Transform Parity"]
        DRF["Drift Detector\n|z-score| > 5 Warning"]
        UI --> API
        API --> DRF
        API --> INF
    end

    subgraph OPS["5. Container, CI/CD & Cloud Layer"]
        DKR["Multi-Stage Docker\npython:3.11-slim · appuser\nrequirements-serve.txt"]
        GHA["GitHub Actions\n.github/workflows/deploy.yml"]
        ACR["Azure Container Registry\nmymlregistry2026"]
        ACA["Azure Container Apps\nml-prediction-app (my-ml-rg)\nHTTPS · Port 8000"]
    end

    CSV --> ING
    CFG --> PIPE
    TRN --> MLF
    EVL --> BND
    EVL --> REP
    BND --> API
    API --> DKR
    DKR --> GHA
    GHA --> ACR --> ACA
```

---

## 2. Real-Time Prediction Sequence

```mermaid
sequenceDiagram
    actor User as Client / Web UI / Postman
    participant ACA as Azure Container App (HTTPS)
    participant API as FastAPI + Pydantic (app.py)
    participant Drift as detect_feature_drift()
    participant Inf as src/inference.py
    participant Bundle as In-Memory Model Bundle

    Note over API,Bundle: Startup (lifespan): loads model_bundle.joblib once into RAM

    User->>ACA: POST /predict (JSON with 6 NEO features)
    ACA->>API: Forward request (port 8000)
    API->>API: Validate types & bounds (>= 0) via NeoFeatures

    alt Invalid payload (missing field / negative value)
        API-->>User: 422 Unprocessable Entity (structured error)
    else Valid payload
        API->>Drift: Compute z-score vs scaler.mean_ / scaler.scale_
        Drift-->>API: drift_warnings[] (flags |z| > 5)
        API->>Inf: predict_dataframe(bundle, input_df)
        Inf->>Bundle: Align feature_names & scaler.transform()
        Bundle-->>Inf: prediction + probability + model_version
        Inf-->>API: Result DataFrame
        API-->>User: 200 OK (prediction, probability, version, drift_warnings)
    end
```

---

## 3. CI/CD Deployment Pipeline

```mermaid
flowchart LR
    PUSH["git push origin main"] --> CI

    subgraph CI["Stage 1: Continuous Integration (validate-and-test)"]
        direction TB
        C1["Checkout Repo (actions/checkout@v4)"]
        C2["Setup Python 3.11 + pip cache"]
        C3["Install requirements.txt"]
        C4["Verify model_bundle.joblib Integrity"]
        C5["Run pytest tests/ -v (7 tests)"]
        C1 --> C2 --> C3 --> C4 --> C5
    end

    CI --> |"All Checks Pass\n(main branch only)"| CD

    subgraph CD["Stage 2: Continuous Deployment (build-and-deploy)"]
        direction TB
        D1["azure/login@v2\n(AZURE_CREDENTIALS Secret)"]
        D2["az acr build (linux/amd64)\nTag: github.sha & latest"]
        D3["az containerapp update\nRolling Zero-Downtime Update"]
        D1 --> D2 --> D3
    end

    CD --> LIVE["Live HTTPS Endpoint\nml-prediction-app (centralindia)"]
```

---

## 4. Component Responsibility Matrix

| Layer | File | Core Responsibility | Key Design Decision |
| :--- | :--- | :--- | :--- |
| **Configuration** | [`config/config.yaml`](config/config.yaml) | Paths, columns, split, model grids, promotion gates | Single source of truth — zero magic numbers in code |
| **Config Loader** | [`src/config.py`](src/config.py) | Typed dataclasses + `config_hash()` | Deterministic SHA-256 links every artifact to its exact config |
| **Ingestion** | [`src/ingestion.py`](src/ingestion.py) | CSV loading, schema validation, file SHA-256 | Fails fast on missing columns; records dataset lineage |
| **Formatting** | [`src/formatting.py`](src/formatting.py) | Null removal, bool→int cast, feature alignment | Warns on zero-variance columns (`sentry_object`); shared train/serve schema |
| **Processing** | [`src/processing.py`](src/processing.py) | Stratified split, `StandardScaler`, `SMOTE` | Scaler & SMOTE fit **exclusively** on training split (no leakage) |
| **Training** | [`src/training.py`](src/training.py) | Baseline training, `GridSearchCV`, bundle export | Bundles model + scaler + schema + metadata into one joblib artifact |
| **Evaluation** | [`src/evaluation.py`](src/evaluation.py) | Accuracy, precision, recall, F1, confusion matrix | Automated promotion gates block bad models (`recall >= 0.60`, `f1 >= 0.45`) |
| **Inference** | [`src/inference.py`](src/inference.py) | Loads versioned bundle & scores DataFrames/CSVs | Guarantees identical preprocessing between training and serving |
| **API & UI** | [`app.py`](app.py) | FastAPI endpoints (`/`, `/health`, `/model-info`, `/predict`) | `lifespan` loads bundle once; Pydantic enforces contract; z-score drift alerts |
| **Orchestrator** | [`pipeline.py`](pipeline.py) | CLI entrypoint (`--mode train \| predict`) | Logs runs, params, metrics & models directly to MLflow (`astronaut`) |
| **Tests** | [`tests/test_api.py`](tests/test_api.py) | Automated API integration tests (`TestClient`) | Verifies HTML UI, metadata, health, valid predictions, 422 errors & drift |
| **Container** | [`Dockerfile`](Dockerfile) | Multi-stage `python:3.11-slim` build | Slim `requirements-serve.txt` (no MLflow bloat), non-root `appuser` |
| **CI/CD** | [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) | Automated test, build & Azure rollout | Immutable `${{ github.sha }}` image tags enable instant rollbacks |

---

## 5. Data & Leakage-Prevention Contract

| Property | Specification |
| :--- | :--- |
| **Dataset** | `neo.csv` — `90,836` rows, `10` columns (`0` nulls, `0` duplicates) |
| **Dataset SHA-256** | `61b67ccfd0c4b01b0c628ee7c9a32cba0149b5e1fe56619bbae1373bbd5b3e66` |
| **Target** | `hazardous` (`~9.73%` positive — `8,840` True / `81,996` False) |
| **Dropped Columns** | `id`, `name`, `orbiting_body` (constant `"Earth"`), `hazardous` (target) |
| **Model Features (6)** | `est_diameter_min`, `est_diameter_max`, `relative_velocity`, `miss_distance`, `sentry_object`, `absolute_magnitude` |
| **Split Strategy** | Stratified 70% train (`63,585`) / 30% test (`27,251`), `random_state=101` |
| **Scaling** | `StandardScaler` fit on train only, transformed on test & inference |
| **Resampling** | `SMOTE(random_state=42)` fit on scaled train only (`57,397` / `57,397`) |
| **Online Guardrail** | `detect_feature_drift()` flags any numeric input with `\|z-score\| > 5.0` |

> [!NOTE]
> `sentry_object` is constant (`False`) across all `90,836` rows. `src/formatting.py` logs a zero-variance warning during ingestion; it is retained by default to preserve compatibility with the original notebook schema and can be excluded via `config/config.yaml`.

---

## 6. Security & Container Hardening

- **Multi-stage Docker build:** Build tools stay in Stage 1 (`builder`); Stage 2 (`runner`) copies only compiled wheels + runtime files.
- **Minimal attack surface:** Serving container installs [`requirements-serve.txt`](requirements-serve.txt) (7 packages) instead of heavy training/tracking dependencies.
- **Non-root execution:** Runs as dedicated `appuser` inside the container.
- **Input contract enforcement:** Pydantic rejects missing attributes and negative physical values (`422 Unprocessable Entity`) before reaching NumPy/scikit-learn.
- **Secret hygiene:** Azure credentials live exclusively in GitHub Secrets (`AZURE_CREDENTIALS`); raw data is tracked via DVC; cloud identifiers are redacted from committed screenshots.
- **MLflow serialization safety:** Explicitly allow-lists only `sklearn.tree._tree.Tree` via `skops_trusted_types` when logging tree estimators.

---

## 7. Cloud Infrastructure & Cost Governance (Azure)

| Resource | Name | Region / Spec | Purpose |
| :--- | :--- | :--- | :--- |
| **Resource Group** | `my-ml-rg` | `centralindia` | Single lifecycle & teardown boundary |
| **Container Registry** | `mymlregistry2026` | `Basic` SKU | Stores immutable `${{ github.sha }}` & `latest` images |
| **Container Apps Env** | `ml-app-env` | Express | Managed serverless container runtime |
| **Container App** | `ml-prediction-app` | Port `8000`, External HTTPS | Scales to zero when idle; serves UI & REST API |
| **Log Analytics** | Auto-provisioned | `centralindia` | Captures container logs & health telemetry |

> [!TIP]
> **Teardown command** (deletes all Azure resources to stop registry/storage billing):
> ```bash
> az group delete --name my-ml-rg --yes --no-wait
> ```

---

## 8. API Surface Overview

| Method | Path | Response | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | `200 OK` (`text/html`) | Built-in dark-mode interactive NEO predictor UI |
| `GET` | `/docs` | `200 OK` (`text/html`) | Auto-generated OpenAPI / Swagger UI |
| `GET` | `/health` | `200 OK` / `503` | Cloud liveness/readiness probe + `model_version` |
| `GET` | `/model-info` | `200 OK` (`application/json`) | Active model metadata, feature schema & metrics |
| `POST` | `/predict` | `200 OK` / `422` | Validates features, runs inference, returns probability & `drift_warnings` |

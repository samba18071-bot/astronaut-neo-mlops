"""Typed configuration loader for the NEO classification pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    raw_path: Path
    target_column: str
    drop_columns: tuple[str, ...]
    required_columns: tuple[str, ...]


@dataclass(frozen=True)
class ProcessingConfig:
    test_size: float
    random_state: int
    stratify: bool
    scale_features: bool
    use_smote: bool
    smote_random_state: int


@dataclass(frozen=True)
class TuningConfig:
    enabled: bool
    scoring: str
    cv: int
    n_jobs: int
    param_grid: dict[str, list[Any]]


@dataclass(frozen=True)
class TrainingConfig:
    models: dict[str, dict[str, Any]]
    tuning: TuningConfig


@dataclass(frozen=True)
class EvaluationConfig:
    promotion_gates: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ArtifactsConfig:
    output_dir: Path
    bundle_filename: str
    metrics_filename: str
    processed_dir: Path


@dataclass(frozen=True)
class PipelineConfig:
    data: DataConfig
    processing: ProcessingConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    artifacts: ArtifactsConfig

    def config_hash(self) -> str:
        """Return a short deterministic SHA-256 hash of the config."""
        payload = json.dumps(
            {
                "raw_path": str(self.data.raw_path),
                "target": self.data.target_column,
                "drop_columns": list(self.data.drop_columns),
                "test_size": self.processing.test_size,
                "random_state": self.processing.random_state,
                "stratify": self.processing.stratify,
                "scale_features": self.processing.scale_features,
                "use_smote": self.processing.use_smote,
                "smote_random_state": self.processing.smote_random_state,
                "tuning": {
                    "enabled": self.training.tuning.enabled,
                    "scoring": self.training.tuning.scoring,
                    "cv": self.training.tuning.cv,
                    "param_grid": self.training.tuning.param_grid,
                },
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_config(config_path: str | Path = "config/config.yaml") -> PipelineConfig:
    """Load and validate pipeline configuration from a YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    tuning_raw = raw["training"]["tuning"]
    return PipelineConfig(
        data=DataConfig(
            raw_path=Path(raw["data"]["raw_path"]),
            target_column=raw["data"]["target_column"],
            drop_columns=tuple(raw["data"]["drop_columns"]),
            required_columns=tuple(raw["data"]["required_columns"]),
        ),
        processing=ProcessingConfig(
            test_size=float(raw["processing"]["test_size"]),
            random_state=int(raw["processing"]["random_state"]),
            stratify=bool(raw["processing"]["stratify"]),
            scale_features=bool(raw["processing"]["scale_features"]),
            use_smote=bool(raw["processing"]["use_smote"]),
            smote_random_state=int(raw["processing"]["smote_random_state"]),
        ),
        training=TrainingConfig(
            models=dict(raw["training"]["models"]),
            tuning=TuningConfig(
                enabled=bool(tuning_raw["enabled"]),
                scoring=str(tuning_raw["scoring"]),
                cv=int(tuning_raw["cv"]),
                n_jobs=int(tuning_raw["n_jobs"]),
                param_grid=dict(tuning_raw["param_grid"]),
            ),
        ),
        evaluation=EvaluationConfig(
            promotion_gates=dict(raw["evaluation"]["promotion_gates"]),
        ),
        artifacts=ArtifactsConfig(
            output_dir=Path(raw["artifacts"]["output_dir"]),
            bundle_filename=str(raw["artifacts"]["bundle_filename"]),
            metrics_filename=str(raw["artifacts"]["metrics_filename"]),
            processed_dir=Path(raw["artifacts"]["processed_dir"]),
        ),
    )

"""Data ingestion and schema validation for the NEO dataset."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file for dataset lineage."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_schema(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    allow_empty: bool = False,
) -> None:
    """Validate that an ingested DataFrame satisfies the expected schema contract."""
    if not allow_empty and df.empty:
        raise ValueError("Ingested dataset is empty.")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def ingest_csv(
    raw_path: str | Path,
    required_columns: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load a CSV dataset, validate its schema, and return data + ingestion metadata."""
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")

    df = pd.read_csv(path)
    validate_schema(df, required_columns)

    null_counts = {col: int(count) for col, count in df.isnull().sum().items() if count > 0}
    metadata: dict[str, object] = {
        "source_path": str(path),
        "sha256": compute_file_sha256(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "null_counts": null_counts,
        "duplicate_rows": int(df.duplicated().sum()),
    }
    logger.info(
        "Ingested %d rows x %d cols from %s (null_cols=%d, duplicates=%d)",
        metadata["rows"],
        len(df.columns),
        path,
        len(null_counts),
        metadata["duplicate_rows"],
    )
    return df, metadata

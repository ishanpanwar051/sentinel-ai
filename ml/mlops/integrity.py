"""Artifact SHA-256 integrity manifest and dataset fingerprinting utilities."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

MANIFEST_FILENAME = "manifest.json"
CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunks (low RAM footprint)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest using bounded streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dataset_fingerprint(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    target_col: str,
    timestamp_col: str | None = None,
) -> dict[str, Any]:
    """Build deterministic content/schema fingerprint for reproducible dataset versioning."""
    cols = sorted(str(c) for c in df.columns)
    schema_hash = hashlib.sha256("|".join(f"{c}:{df[c].dtype}" for c in cols).encode("utf-8")).hexdigest()[:16]

    # Sampled + full shape content hash (CPU/RAM-friendly even for large CSVs)
    sample_idx = sorted(set([0, len(df) // 4, len(df) // 2, (3 * len(df)) // 4, max(len(df) - 1, 0)])) if len(df) else []
    row_hashes = pd.util.hash_pandas_object(df[cols], index=False).to_numpy(dtype="uint64")
    content_hasher = hashlib.sha256()
    content_hasher.update(row_hashes.tobytes())
    content_sha256 = content_hasher.hexdigest()

    date_min, date_max = None, None
    if timestamp_col and timestamp_col in df.columns and len(df):
        ts_series = pd.to_datetime(df[timestamp_col], errors="coerce", utc=True).dropna()
        if not ts_series.empty:
            date_min = ts_series.min().isoformat()
            date_max = ts_series.max().isoformat()

    pos_count = int((df[target_col] == 1).sum()) if target_col in df.columns else 0
    return {
        "dataset_name": dataset_name,
        "content_sha256": content_sha256,
        "schema_hash": schema_hash,
        "row_count": int(len(df)),
        "column_count": int(len(cols)),
        "positive_count": pos_count,
        "positive_rate": round(pos_count / max(len(df), 1), 6),
        "timestamp_min": date_min,
        "timestamp_max": date_max,
        "sample_probe_indices": sample_idx,
    }


def write_bundle_manifest(
    bundle_path: Path,
    *,
    model_version: str,
    model_name: str,
    algorithm: str,
    calibration_method: str,
    mlflow_run_id: str | None = None,
    shadow_model_name: str | None = None,
    dataset_fingerprint: dict[str, Any] | None = None,
    manifest_path: Path | None = None,
) -> Path:
    """Write SHA-256 integrity manifest alongside a serialized model bundle."""
    target = manifest_path or (bundle_path.parent / MANIFEST_FILENAME)
    payload = {
        "schema_version": "1.0",
        "artifact_filename": bundle_path.name,
        "sha256": compute_sha256(bundle_path),
        "size_bytes": int(bundle_path.stat().st_size),
        "model_version": model_version,
        "model_name": model_name,
        "algorithm": algorithm,
        "calibration_method": calibration_method,
        "shadow_model_name": shadow_model_name,
        "mlflow_run_id": mlflow_run_id,
        "dataset_fingerprint": dataset_fingerprint or {},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def verify_bundle_manifest(
    bundle_path: Path,
    *,
    manifest_path: Path | None = None,
    allow_missing_manifest: bool = False,
) -> dict[str, Any]:
    """
    Verify bundle bytes match manifest SHA-256 BEFORE calling joblib.load().
    Raises ValueError on digest mismatch or missing manifest (unless explicitly allowed).
    """
    target = manifest_path or (bundle_path.parent / MANIFEST_FILENAME)
    actual_sha = compute_sha256(bundle_path)
    if not target.exists():
        if allow_missing_manifest:
            return {
                "verified": False,
                "status": "MANIFEST_MISSING_ALLOWED_LEGACY",
                "actual_sha256": actual_sha,
                "expected_sha256": None,
                "manifest_path": str(target),
            }
        raise ValueError(
            f"Integrity manifest missing for model bundle '{bundle_path}'. Expected '{target}'."
        )

    manifest = json.loads(target.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("sha256") or "").strip().lower()
    if not expected_sha or actual_sha.lower() != expected_sha:
        raise ValueError(
            f"Model bundle SHA-256 mismatch for '{bundle_path}'! "
            f"Expected '{expected_sha[:12]}...', got '{actual_sha[:12]}...'. Refusing to deserialize."
        )

    return {
        "verified": True,
        "status": "VERIFIED",
        "actual_sha256": actual_sha,
        "expected_sha256": expected_sha,
        "model_version": manifest.get("model_version"),
        "model_name": manifest.get("model_name"),
        "shadow_model_name": manifest.get("shadow_model_name"),
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "manifest_path": str(target),
    }

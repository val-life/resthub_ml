"""Manifest checks for the files required by the inference bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


CONTENT_MODELS_FILENAME = "content_models.joblib"
NEIGHBOR_STORE_FILENAME = "neighbor_store.joblib"
STAGE1_MODEL_FILENAME = "stage1_family_counts.cbm"
MANIFEST_FILENAME = "manifest.json"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_verify_manifest(artifact_dir: str | Path) -> dict[str, Any]:
    """Read the bundle manifest and verify every file it records."""
    output_dir = Path(artifact_dir)
    manifest_path = output_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported model artifact schema: {manifest.get('schema_version')}"
        )

    for filename, expected_hash in manifest.get("artifact_sha256", {}).items():
        if Path(filename).name != filename:
            raise ValueError(f"Invalid model artifact filename: {filename}")
        path = output_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact is missing: {path}")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(f"Stage 2 artifact hash mismatch: {path.name}")
    return manifest

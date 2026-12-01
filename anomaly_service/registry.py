"""Very small file-based model registry.

models/
  v1/model.joblib      the fitted pipeline
  v1/metadata.json     version, training date, metrics, parameters
  v1/reference.csv     sample of training inputs, used for drift checks
  v2/...
The live model is always the highest version number.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from anomaly_service.config import MODEL_DIR


def versions(model_dir: Path = MODEL_DIR) -> list[int]:
    if not model_dir.exists():
        return []
    return sorted(int(p.name[1:]) for p in model_dir.glob("v*") if p.name[1:].isdigit()
                  and (p / "model.joblib").exists())


def latest_version(model_dir: Path = MODEL_DIR) -> int | None:
    v = versions(model_dir)
    return v[-1] if v else None


def save(model, metadata: dict, reference: pd.DataFrame, model_dir: Path = MODEL_DIR) -> int:
    version = (latest_version(model_dir) or 0) + 1
    path = model_dir / f"v{version}"
    path.mkdir(parents=True, exist_ok=True)
    metadata = {"version": version, **metadata}
    reference.to_csv(path / "reference.csv", index=False)
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2))
    joblib.dump(model, path / "model.joblib")  # written last: a version only counts once this exists
    return version


def load(version: int | None = None, model_dir: Path = MODEL_DIR):
    """Return (model, metadata, reference). Defaults to the latest version."""
    version = version or latest_version(model_dir)
    if version is None:
        raise FileNotFoundError(f"No trained model in {model_dir}. Run: python -m anomaly_service.train")
    path = model_dir / f"v{version}"
    model = joblib.load(path / "model.joblib")
    metadata = json.loads((path / "metadata.json").read_text())
    reference = pd.read_csv(path / "reference.csv")
    return model, metadata, reference

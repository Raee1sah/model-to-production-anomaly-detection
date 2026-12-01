"""Train the anomaly detector, evaluate it, register a new version and log the run to MLflow.

Usage:
    python -m anomaly_service.train                  # uses data/sensor_training_data.csv
    python -m anomaly_service.train --data my.csv    # any CSV with the three feature columns
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from anomaly_service import registry
from anomaly_service.config import CONTAMINATION, DATA_DIR, FEATURES, MLFLOW_URI, N_ESTIMATORS
from anomaly_service.data import make_dataset
from anomaly_service.model import build_pipeline, score

log = logging.getLogger("train")


def evaluate(model, test: pd.DataFrame) -> dict:
    """Basic statistics on a labelled hold-out set."""
    s, flag = score(model, test)
    y = test["is_anomaly"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y, flag, zero_division=0)), 4),
        "recall": round(float(recall_score(y, flag, zero_division=0)), 4),
        "f1": round(float(f1_score(y, flag, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def log_to_mlflow(params: dict, metrics: dict, version: int) -> None:
    """MLflow tracking is optional: training still works if it is unavailable."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("factory-anomaly-detection")
        with mlflow.start_run(run_name=f"model-v{version}"):
            mlflow.log_params(params)
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.set_tag("registry_version", version)
    except Exception as exc:  # noqa: BLE001
        log.warning("MLflow logging skipped: %s", exc)


def train(df: pd.DataFrame, source: str, contamination: float = CONTAMINATION) -> tuple[int, dict]:
    labelled = "is_anomaly" in df.columns
    if labelled:
        train_df, test_df = train_test_split(df, test_size=0.25, random_state=42,
                                             stratify=df["is_anomaly"])
    else:
        train_df, test_df = df, None

    model = build_pipeline(contamination)
    model.fit(train_df[FEATURES])  # unsupervised: labels are never used for fitting

    metrics = evaluate(model, test_df) if labelled else {}
    params = {"algorithm": "IsolationForest", "n_estimators": N_ESTIMATORS,
              "contamination": contamination, "n_train": len(train_df), "source": source}
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "params": params,
        "metrics": metrics,
        "feature_stats": train_df[FEATURES].describe().loc[["mean", "std", "min", "max"]]
                                             .round(3).to_dict(),
    }
    reference = train_df[FEATURES].sample(min(2000, len(train_df)), random_state=42)
    version = registry.save(model, metadata, reference)
    log_to_mlflow(params, metrics, version)
    return version, metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_DIR / "sensor_training_data.csv"))
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.data)
    except FileNotFoundError:
        log.info("No data at %s, generating the synthetic training set", args.data)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df = make_dataset()
        df.to_csv(args.data, index=False)

    version, metrics = train(df, source=Path(args.data).name)
    log.info("Registered model v%s", version)
    for k, v in metrics.items():
        log.info("  %-9s %s", k, v)


if __name__ == "__main__":
    main()

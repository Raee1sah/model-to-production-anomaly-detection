"""Reproduce the drift-and-retraining experiment and evaluate it independently.

Runs entirely in-process against the real FastAPI app (no Docker, no open ports) in a
temporary folder, using the same seeds as the documented manual run:

  stage 1  600 readings, no drift                     (simulator seed 7)
  stage 2  1200 readings, temperature drifts to +5 °C (seed 11)  -> monitor + auto-retrain
  stage 3  400 readings at +5 °C, scored by v2        (seed 12)

Then both models are scored on two large labelled test sets generated with fresh seeds
(never streamed, never used for training): one without drift and one at +5 °C.

Usage:  python experiments/drift_experiment.py
"""
import os
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

tmp = Path(tempfile.mkdtemp(prefix="drift-exp-"))
os.environ.update({"DATA_DIR": str(tmp / "data"), "MODEL_DIR": str(tmp / "models"),
                   "DB_PATH": str(tmp / "data" / "predictions.db"),
                   "MLFLOW_TRACKING_URI": f"sqlite:///{tmp / 'mlflow.db'}",
                   "ADMIN_TOKEN": "exp", "API_URL": "http://127.0.0.1:9"})
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "simulator"))

import logging  # noqa: E402

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402

from anomaly_service import monitoring, registry, store  # noqa: E402
from anomaly_service.api import app  # noqa: E402
from anomaly_service.config import FEATURES  # noqa: E402
from anomaly_service.data import make_dataset  # noqa: E402
from anomaly_service.model import score  # noqa: E402
from anomaly_service.retrain import retrain_from_logs  # noqa: E402
from anomaly_service.train import train  # noqa: E402
from stream import readings  # noqa: E402

logging.disable(logging.WARNING)


def stream(client, count, seed, drift_after=None, drift_per_item=0.01):
    args = Namespace(count=count, drift_after=drift_after, drift_per_item=drift_per_item,
                     max_drift=5.0, anomaly_rate=0.03, machine="LINE-1")
    s = {"sent": 0, "flagged": 0, "injected": 0, "caught": 0}
    for r, fault in readings(args, np.random.default_rng(seed)):
        p = client.post("/predict", json=r).json()
        s["sent"] += 1
        s["flagged"] += p["is_anomaly"]
        s["injected"] += fault is not None
        s["caught"] += bool(fault and p["is_anomaly"])
    return s


def fmt(s):
    return (f"{s['flagged']}/{s['sent']} flagged ({s['flagged'] / s['sent']:.1%}), "
            f"faults caught {s['caught']}/{s['injected']}")


def evaluate(model, df):
    _, flag = score(model, df)
    y = df["is_anomaly"].to_numpy()
    healthy = y == 0
    return {"recall": recall_score(y, flag), "precision": precision_score(y, flag),
            "f1": f1_score(y, flag), "false_alarm_rate": flag[healthy].mean(),
            "caught": int(flag[~healthy].sum()), "faults": int((~healthy).sum())}


def main():
    v1, m1 = train(make_dataset(), source="sensor_training_data.csv")
    print(f"v1 trained: hold-out F1 {m1['f1']}, ROC AUC {m1['roc_auc']}, "
          f"caught {m1['tp']}/{m1['tp'] + m1['fn']}, false alarms {m1['fp']}/{m1['fp'] + m1['tn']}")

    with TestClient(app) as client:
        s1 = stream(client, 600, seed=7)
        print("\nstage 1  no drift      :", fmt(s1))
        r = monitoring.check()
        print(f"         monitor        : {r['status']}, last-200 anomaly rate {r['anomaly_rate']:.1%}")

        s2 = stream(client, 1200, seed=11, drift_after=0)
        print("stage 2  drift to +5 °C :", fmt(s2))
        r = monitoring.check()
        print(f"         monitor        : {r['status']}, last-200 anomaly rate "
              f"{r['anomaly_rate']:.1%}, alerts {r['alerts']}")

        retrain_rows = store.recent(1000)[FEATURES]
        v2 = retrain_from_logs(1000)
        client.post("/reload", headers={"x-admin-token": "exp"})
        print(f"         retrain        : v{v2} registered, API now on "
              f"v{client.get('/health').json()['model_version']}")

        s3 = stream(client, 400, seed=12, drift_after=0, drift_per_item=1.0)
        print("stage 3  v2 at +5 °C    :", fmt(s3))
        r = monitoring.check()
        print(f"         monitor        : {r['status']}, last-200 anomaly rate {r['anomaly_rate']:.1%}")

        stage3 = store.recent(400)[FEATURES]
        overlap = len(pd.merge(stage3.round(2), retrain_rows.round(2), on=FEATURES))
        print(f"\nIndependence: stage-3 readings identical to v2's 1000 training rows: {overlap}")

    print("\nIndependent labelled test sets (20,000 items each, fresh seeds, 3 % faults):")
    print(f"{'model':6} {'test set':10} {'caught':>13} {'recall':>7} {'precision':>9} "
          f"{'F1':>6} {'false alarms':>13}")
    for name, df in [("no drift", make_dataset(20_000, seed=1001)),
                     ("+5 °C", make_dataset(20_000, seed=1002, drift=5.0))]:
        for v in (v1, v2):
            e = evaluate(registry.load(v)[0], df)
            print(f"v{v:<5} {name:10} {e['caught']:>6}/{e['faults']:<6} {e['recall']:>7.3f} "
                  f"{e['precision']:>9.3f} {e['f1']:>6.3f} {e['false_alarm_rate']:>12.1%}")


if __name__ == "__main__":
    main()

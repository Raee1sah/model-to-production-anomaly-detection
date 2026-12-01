"""Prediction service: takes sensor readings over a REST API and returns anomaly scores.

Run:  uvicorn anomaly_service.api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from anomaly_service import __version__, registry, store
from anomaly_service.config import ADMIN_TOKEN, FEATURES
from anomaly_service.model import score

log = logging.getLogger("api")


class SensorReading(BaseModel):
    """One measurement per produced item. Bounds reject physically impossible values."""
    item_id: str | None = Field(None, examples=["ITEM-000123"])
    machine_id: str = Field("LINE-1", examples=["LINE-1"])
    temperature: float = Field(..., ge=-20, le=200, description="°C", examples=[70.2])
    humidity: float = Field(..., ge=0, le=100, description="% relative humidity", examples=[45.1])
    sound: float = Field(..., ge=0, le=160, description="dB", examples=[72.4])


class BatchRequest(BaseModel):
    readings: list[SensorReading] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    item_id: str | None
    anomaly_score: float = Field(description="0..1, values above 0.5 are flagged")
    is_anomaly: bool
    model_version: int


class ModelHolder:
    """Keeps the live model in memory and lets it be swapped without downtime."""

    def __init__(self):
        self._lock = threading.Lock()
        self.model = self.metadata = None

    def load(self):
        model, metadata, _ = registry.load()
        with self._lock:
            self.model, self.metadata = model, metadata
        log.info("Loaded model v%s", metadata["version"])

    def get(self):
        with self._lock:
            return self.model, self.metadata


holder = ModelHolder()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    store.init()
    holder.load()
    yield


app = FastAPI(title="Factory Anomaly Detection API", version=__version__, lifespan=lifespan,
              description="Scores production-line sensor readings for anomalies.")


def _predict(readings: list[SensorReading]) -> list[Prediction]:
    model, meta = holder.get()
    if model is None:
        raise HTTPException(503, "Model not loaded")
    start = time.perf_counter()
    X = pd.DataFrame([r.model_dump() for r in readings])
    scores, flags = score(model, X)
    latency = (time.perf_counter() - start) * 1000 / len(readings)

    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    rows, out = [], []
    for r, s, f in zip(readings, scores, flags):
        rows.append({"received_at": now, "item_id": r.item_id, "machine_id": r.machine_id,
                     **{k: getattr(r, k) for k in FEATURES},
                     "anomaly_score": float(s), "is_anomaly": int(f),
                     "model_version": meta["version"], "latency_ms": latency})
        out.append(Prediction(item_id=r.item_id, anomaly_score=round(float(s), 4),
                              is_anomaly=bool(f), model_version=meta["version"]))
    try:
        store.log_predictions(rows)
    except Exception as exc:  # noqa: BLE001 - logging must never block a prediction
        log.error("Could not log predictions: %s", exc)
    return out


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(reading: SensorReading):
    """Score one reading as it streams in from the line."""
    return _predict([reading])[0]


@app.post("/predict/batch", response_model=list[Prediction], tags=["prediction"])
def predict_batch(req: BatchRequest):
    """Score a micro-batch of up to 1000 readings in one call."""
    return _predict(req.readings)


@app.get("/health", tags=["ops"])
def health():
    model, meta = holder.get()
    return {"status": "ok" if model is not None else "degraded",
            "model_version": meta["version"] if meta else None}


@app.get("/model-info", tags=["ops"])
def model_info():
    _, meta = holder.get()
    return meta


@app.post("/reload", tags=["ops"])
def reload(x_admin_token: str = Header(...)):
    """Switch to the newest registered model version. Requires the admin token."""
    if x_admin_token != ADMIN_TOKEN:
        raise HTTPException(401, "Invalid admin token")
    old = holder.get()[1]["version"]
    holder.load()
    return {"previous_version": old, "current_version": holder.get()[1]["version"]}

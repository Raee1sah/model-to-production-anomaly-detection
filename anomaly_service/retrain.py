"""Retrain on recent production data and hot-swap the live model.

When the line drifts (new sensor calibration, seasonal humidity, machine wear), the
model trained on old data starts flagging healthy items. This job retrains on the
most recent logged readings, runs a training sanity check, registers it and tells the API
to reload it.

Usage:
    python -m anomaly_service.retrain               # last 1000 logged readings
    python -m anomaly_service.retrain --rows 5000
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from contextlib import contextmanager

import requests

from anomaly_service import registry, store
from anomaly_service.config import (ADMIN_TOKEN, API_URL, CONTAMINATION, FEATURES, MODEL_DIR,
                                    RETRAIN_LOCK_STALE_S)
from anomaly_service.model import score
from anomaly_service.train import train

log = logging.getLogger("retrain")
MIN_ROWS = 500


class RetrainBusy(Exception):
    """Another retraining job is already running."""


@contextmanager
def retrain_lock():
    """Only one retraining job at a time, across processes (monitor, manual runs, cron).
    A lock file is created atomically; one older than RETRAIN_LOCK_STALE_S is treated
    as left behind by a crashed job and removed."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    lock = MODEL_DIR / ".retrain.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime > RETRAIN_LOCK_STALE_S:
        log.warning("Removing stale retrain lock")
        lock.unlink(missing_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RetrainBusy("a retraining job is already running") from None
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def retrain_from_logs(rows: int = 1000) -> int | None:
    try:
        with retrain_lock():
            return _retrain(rows)
    except RetrainBusy as exc:
        log.warning("Skipping: %s", exc)
        return None


def _retrain(rows: int) -> int | None:
    data = store.recent(rows)
    if len(data) < MIN_ROWS:
        log.warning("Only %s logged readings, need %s. Skipping retrain.", len(data), MIN_ROWS)
        return None

    # Production data has no labels, so the new model is trained unsupervised on
    # everything recent, exactly like the first model.
    version, _ = train(data[FEATURES], source=f"prediction_log:last_{len(data)}")
    model, _, _ = registry.load(version)

    # Training sanity check. This only catches a broken fit (e.g. corrupted data or a
    # wrong setting): an Isolation Forest flags about `contamination` of its own training
    # data by construction, even if trained on noise. It does NOT show the model detects
    # faults; that needs independently labelled data (see experiments/drift_experiment.py).
    _, flags = score(model, data)
    rate = float(flags.mean())
    if not (0.5 * CONTAMINATION <= rate <= 2 * CONTAMINATION):
        log.error("v%s failed the training sanity check (flag rate %.1f%%); keeping the "
                  "current model", version, rate * 100)
        _discard(version)
        return None

    log.info("Registered v%s trained on %s recent readings (sanity check: flag rate %.1f%%)",
             version, len(data), rate * 100)
    _reload_api()
    return version


def _discard(version: int) -> None:
    import shutil
    shutil.rmtree(MODEL_DIR / f"v{version}", ignore_errors=True)


def _reload_api() -> None:
    try:
        r = requests.post(f"{API_URL}/reload", headers={"x-admin-token": ADMIN_TOKEN}, timeout=10)
        r.raise_for_status()
        log.info("API reloaded: %s", r.json())
    except requests.RequestException as exc:
        log.warning("Could not reach the API to reload (%s). It will pick up the new "
                    "model on its next restart.", exc)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=1000)
    retrain_from_logs(p.parse_args().rows)


if __name__ == "__main__":
    main()

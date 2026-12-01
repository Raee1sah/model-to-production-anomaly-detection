"""Monitoring and alerting.

Checks the most recent predictions against three rules:
  1. anomaly rate   - too many flagged items means a real production problem
                      (or a broken model)
  2. data drift     - live inputs no longer look like the training data (KS test)
  3. latency        - the service is getting too slow for the stream

Usage:
    python -m anomaly_service.monitoring                       # one check
    python -m anomaly_service.monitoring --watch 30            # check every 30 s
    python -m anomaly_service.monitoring --watch 30 --auto-retrain
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone

import pandas as pd
from scipy.stats import ks_2samp

from anomaly_service import registry, store
from anomaly_service.config import (DRIFT_MIN_STAT, DRIFT_P_VALUE, FEATURES, MAX_ANOMALY_RATE,
                                    MAX_P95_LATENCY_MS, WINDOW)

log = logging.getLogger("monitor")


def drift_report(live: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Two-sample Kolmogorov-Smirnov test per feature. Drift needs both a small p-value
    and a meaningful effect size, so large samples don't raise alarms on tiny shifts."""
    report = {}
    for f in FEATURES:
        res = ks_2samp(live[f], reference[f])
        report[f] = {"ks_stat": round(float(res.statistic), 3), "p_value": float(res.pvalue),
                     "live_mean": round(float(live[f].mean()), 2),
                     "train_mean": round(float(reference[f].mean()), 2),
                     "drift": bool(res.pvalue < DRIFT_P_VALUE and res.statistic > DRIFT_MIN_STAT)}
    return report


def check(window: int = WINDOW) -> dict:
    """Run all rules on the last `window` predictions and store any alerts."""
    live = store.recent(window)
    if len(live) < 30:
        return {"status": "waiting", "n": len(live), "alerts": []}

    # compare against the reference data of the model that made these predictions
    _, meta, reference = registry.load(int(live["model_version"].iloc[-1]))
    anomaly_rate = float(live["is_anomaly"].mean())
    p95 = float(live["latency_ms"].quantile(0.95))
    drift = drift_report(live, reference)

    alerts = []
    if anomaly_rate > MAX_ANOMALY_RATE:
        alerts.append(("anomaly_rate", f"{anomaly_rate:.1%} of the last {len(live)} items flagged "
                                       f"(limit {MAX_ANOMALY_RATE:.0%})"))
    drifted = [f for f, d in drift.items() if d["drift"]]
    if drifted:
        detail = ", ".join(f"{f} {drift[f]['train_mean']}→{drift[f]['live_mean']}" for f in drifted)
        alerts.append(("data_drift", f"Input drift on {detail}"))
    if p95 > MAX_P95_LATENCY_MS:
        alerts.append(("latency", f"p95 latency {p95:.1f} ms (limit {MAX_P95_LATENCY_MS:.0f} ms)"))

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for rule, msg in alerts:
        store.log_alert(now, rule, msg)
        log.warning("ALERT [%s] %s", rule, msg)

    return {"status": "alert" if alerts else "ok", "n": len(live),
            "model_version": meta["version"], "anomaly_rate": anomaly_rate,
            "p95_latency_ms": p95, "drift": drift, "alerts": [r for r, _ in alerts]}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--watch", type=int, default=0, help="seconds between checks (0 = run once)")
    p.add_argument("--auto-retrain", action="store_true",
                   help="retrain and hot-reload the API when drift is detected")
    args = p.parse_args()

    while True:
        result = check()
        log.info("status=%s n=%s anomaly_rate=%s alerts=%s", result["status"], result["n"],
                 f"{result.get('anomaly_rate', 0):.1%}", result["alerts"])
        # Only retrain when the whole window was scored by the current model,
        # otherwise we would retrain again on drift we already reacted to.
        if (args.auto_retrain and "data_drift" in result["alerts"]
                and result["model_version"] == registry.latest_version()
                and store.recent(WINDOW)["model_version"].min() == result["model_version"]):
            from anomaly_service.retrain import retrain_from_logs
            retrain_from_logs()
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()

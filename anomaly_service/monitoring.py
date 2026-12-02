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
from anomaly_service.config import (DRIFT_CHECKS_TO_RETRAIN, DRIFT_MIN_STAT, DRIFT_P_VALUE,
                                    FEATURES, MAX_ANOMALY_RATE, MAX_P95_LATENCY_MS,
                                    RETRAIN_COOLDOWN_S, WINDOW)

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

    return {"status": "alert" if alerts else "ok", "n": len(live), "window": live[FEATURES],
            "model_version": meta["version"], "anomaly_rate": anomaly_rate,
            "p95_latency_ms": p95, "drift": drift, "alerts": [r for r, _ in alerts]}


class RetrainPolicy:
    """Decides when drift justifies retraining, so the system reacts to lasting change
    instead of chasing every fluctuation.

    Retrain only when all of these hold:
      1. drift was flagged on `required_checks` consecutive checks (it persists),
      2. the drift has settled: the latest window looks like the previous one, so we
         don't train on a moving target while a sensor is still drifting,
      3. the cooldown since the last retrain has passed,
      4. every prediction in the window came from the live model (we are not
         reacting to data the previous model scored).
    A lock in the retraining job itself stops two retrains running at once.
    """

    def __init__(self, required_checks: int = DRIFT_CHECKS_TO_RETRAIN,
                 cooldown_s: float = RETRAIN_COOLDOWN_S, clock=time.monotonic):
        self.required_checks, self.cooldown_s, self.clock = required_checks, cooldown_s, clock
        self.consecutive_drift = 0
        self.last_retrain = None

    def decide(self, result: dict, window_versions: set[int], live_version: int,
               stable: bool = True) -> tuple[bool, str]:
        if "data_drift" not in result.get("alerts", []):
            self.consecutive_drift = 0
            return False, "no drift"
        self.consecutive_drift += 1
        if self.consecutive_drift < self.required_checks:
            return False, f"drift on {self.consecutive_drift}/{self.required_checks} checks"
        if not stable:
            return False, "drift still moving"
        if self.last_retrain is not None:
            waited = self.clock() - self.last_retrain
            if waited < self.cooldown_s:
                return False, f"cooldown, {self.cooldown_s - waited:.0f} s left"
        if window_versions != {live_version}:
            return False, "window still contains predictions from an older model"
        return True, f"drift persisted for {self.consecutive_drift} checks"

    def retrained(self) -> None:
        self.consecutive_drift = 0
        self.last_retrain = self.clock()


def is_stable(current: pd.DataFrame, previous: pd.DataFrame | None) -> bool:
    """True when two consecutive windows show no significant change between them."""
    if previous is None:
        return False
    return not any(d["drift"] for d in drift_report(current, previous).values())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--watch", type=int, default=0, help="seconds between checks (0 = run once)")
    p.add_argument("--auto-retrain", action="store_true",
                   help="retrain and hot-reload the API when drift is detected")
    args = p.parse_args()

    policy = RetrainPolicy()
    previous_window = None
    while True:
        result = check()
        log.info("status=%s n=%s anomaly_rate=%s alerts=%s", result["status"], result["n"],
                 f"{result.get('anomaly_rate', 0):.1%}", result["alerts"])
        if args.auto_retrain and result["status"] != "waiting":
            versions = set(store.recent(WINDOW)["model_version"].astype(int))
            stable = is_stable(result["window"], previous_window)
            go, reason = policy.decide(result, versions, registry.latest_version(), stable)
            if "data_drift" in result["alerts"]:
                log.info("retrain decision: %s (%s)", "RETRAIN" if go else "wait", reason)
            if go:
                from anomaly_service.retrain import retrain_from_logs
                retrain_from_logs()
                policy.retrained()
        previous_window = result.get("window")
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()

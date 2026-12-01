"""Simulated sensor stream for the production line.

Sends one reading per produced item to the prediction API, continuously, like the
factory sensors would. Faults are injected at random, and sensor drift can be
switched on to show the monitoring and retraining loop working.

Usage:
    python simulator/stream.py                              # 2 items/s, forever
    python simulator/stream.py --rate 20 --count 1000       # faster, stop after 1000
    python simulator/stream.py --drift-after 300 --drift-per-item 0.02
    python simulator/stream.py --batch-size 50              # micro-batches
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anomaly_service.data import faulty_reading, normal_reading  # noqa: E402

RED, GREEN, RESET = "\033[91m", "\033[92m", "\033[0m"


def wait_for_api(url: str, timeout: int = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{url}/health", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    sys.exit(f"API at {url} not reachable")


def readings(args, rng):
    """Endless generator of (reading, injected_fault) pairs."""
    i = 0
    while args.count is None or i < args.count:
        drift = 0.0
        if args.drift_after is not None and i >= args.drift_after:
            drift = min((i - args.drift_after) * args.drift_per_item, args.max_drift)
        if rng.random() < args.anomaly_rate:
            r, fault = faulty_reading(rng, drift)
        else:
            r, fault = normal_reading(rng, drift), None
        r = {k: round(float(v), 2) for k, v in r.items()}
        r.update(item_id=f"SIM-{i:07d}", machine_id=args.machine)
        yield r, fault
        i += 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000"))
    p.add_argument("--rate", type=float, default=float(os.getenv("SIM_RATE", "2")),
                   help="items per second")
    p.add_argument("--count", type=int, default=None, help="stop after N items")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--anomaly-rate", type=float, default=0.03)
    p.add_argument("--drift-after", type=int,
                   default=int(os.environ["SIM_DRIFT_AFTER"]) if os.getenv("SIM_DRIFT_AFTER") else None)
    p.add_argument("--drift-per-item", type=float, default=0.01, help="°C added per item")
    p.add_argument("--max-drift", type=float, default=5.0, help="°C cap on total drift")
    p.add_argument("--machine", default="LINE-1")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    wait_for_api(args.url)
    rng = np.random.default_rng(args.seed)
    session = requests.Session()
    stats = {"sent": 0, "flagged": 0, "injected": 0, "caught": 0}
    batch = []

    for reading, fault in readings(args, rng):
        batch.append((reading, fault))
        if len(batch) < args.batch_size:
            continue
        payload = [r for r, _ in batch]
        try:
            if args.batch_size == 1:
                preds = [session.post(f"{args.url}/predict", json=payload[0], timeout=5).json()]
            else:
                preds = session.post(f"{args.url}/predict/batch", json={"readings": payload},
                                     timeout=10).json()
        except requests.RequestException as exc:
            print(f"request failed: {exc}; retrying in 2 s")
            time.sleep(2)
            batch.clear()
            continue

        for (r, fault), pred in zip(batch, preds):
            stats["sent"] += 1
            stats["flagged"] += pred["is_anomaly"]
            stats["injected"] += fault is not None
            stats["caught"] += bool(fault and pred["is_anomaly"])
            if not args.quiet:
                colour = RED if pred["is_anomaly"] else GREEN
                tag = f" injected={fault}" if fault else ""
                print(f"{r['item_id']}  T={r['temperature']:6.2f}  H={r['humidity']:5.2f}  "
                      f"S={r['sound']:6.2f}  -> {colour}score={pred['anomaly_score']:.3f}{RESET}"
                      f"  v{pred['model_version']}{tag}")
        batch.clear()
        time.sleep(args.batch_size / args.rate)

    print(f"\nDone. sent={stats['sent']} flagged={stats['flagged']} "
          f"injected faults={stats['injected']} caught={stats['caught']}")


if __name__ == "__main__":
    main()

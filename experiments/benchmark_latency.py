"""Measure prediction latency at two scopes against a running API.

1. Client round trip: time from sending POST /predict to receiving the response
   (HTTP, validation, scoring and logging; same machine, so no real network hop).
2. In-API scoring time: the `latency_ms` the API stores per prediction, which covers
   only building the input table and running the model. This is what the dashboard
   and the latency alert use.

Usage:
    uvicorn anomaly_service.api:app --port 8000      # in another terminal
    python experiments/benchmark_latency.py --n 1000
"""
import argparse
import platform
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anomaly_service.config import DB_PATH  # noqa: E402
from anomaly_service.data import normal_reading  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--n", type=int, default=1000)
    args = p.parse_args()

    rng, s = np.random.default_rng(3), requests.Session()
    reading = lambda: {k: round(float(v), 2) for k, v in normal_reading(rng).items()}  # noqa: E731
    for _ in range(50):  # warm-up, not measured
        s.post(f"{args.url}/predict", json=reading())

    with sqlite3.connect(DB_PATH) as c:
        first_id = c.execute("select coalesce(max(id), 0) from predictions").fetchone()[0]
    rt = []
    for _ in range(args.n):
        t = time.perf_counter()
        s.post(f"{args.url}/predict", json=reading()).raise_for_status()
        rt.append((time.perf_counter() - t) * 1000)
    with sqlite3.connect(DB_PATH) as c:
        internal = [r[0] for r in c.execute("select latency_ms from predictions where id > ?",
                                             (first_id,))]

    batch = []
    for _ in range(20):
        rows = [reading() for _ in range(100)]
        t = time.perf_counter()
        s.post(f"{args.url}/predict/batch", json={"readings": rows}).raise_for_status()
        batch.append((time.perf_counter() - t) * 1000)

    pct = lambda a, q: np.percentile(a, q)  # noqa: E731
    print(f"Machine: {platform.processor() or platform.machine()}, {platform.python_version()}")
    print(f"{args.n} sequential single requests, one client:")
    print(f"  client round trip  p50 {pct(rt, 50):.1f} ms   p95 {pct(rt, 95):.1f} ms")
    print(f"  in-API scoring     p50 {pct(internal, 50):.1f} ms   p95 {pct(internal, 95):.1f} ms")
    print(f"  throughput         ~{1000 / np.mean(rt):.0f} requests/s")
    print(f"20 batches of 100: round trip p50 {pct(batch, 50):.1f} ms "
          f"({pct(batch, 50) / 100:.2f} ms per reading)")


if __name__ == "__main__":
    main()

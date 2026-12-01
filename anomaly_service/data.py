"""Synthetic sensor data for the production line.

Each produced item gets one reading of temperature (°C), humidity (%) and sound
volume (dB). Normal items sit around stable operating values. Faulty items come
from one of four fault types agreed with the shop floor team.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Normal operating point of the line
NORMAL = {"temperature": (70.0, 1.5), "humidity": (45.0, 3.0), "sound": (72.0, 2.5)}

# Fault types: how far each feature moves away from normal
FAULTS = {
    "overheating":       {"temperature": 9.0,  "humidity": 0.0,   "sound": 3.0},
    "coolant_leak":      {"temperature": -6.0, "humidity": 16.0,  "sound": 0.0},
    "bearing_wear":      {"temperature": 2.0,  "humidity": 0.0,   "sound": 13.0},
    "dry_air_vibration": {"temperature": 0.0,  "humidity": -14.0, "sound": 8.0},
}


def normal_reading(rng: np.random.Generator, drift: float = 0.0) -> dict:
    """One healthy reading. `drift` shifts temperature and sound slowly (sensor wear)."""
    t = rng.normal(*NORMAL["temperature"]) + drift
    h = rng.normal(*NORMAL["humidity"])
    # sound rises a little with temperature: machines run louder when hot
    s = rng.normal(*NORMAL["sound"]) + 0.4 * (t - NORMAL["temperature"][0]) + 0.5 * drift
    return {"temperature": t, "humidity": h, "sound": s}


def faulty_reading(rng: np.random.Generator, drift: float = 0.0) -> tuple[dict, str]:
    """One faulty reading, plus the name of the fault."""
    fault = rng.choice(list(FAULTS))
    r = normal_reading(rng, drift)
    for feature, shift in FAULTS[fault].items():
        r[feature] += shift * rng.uniform(0.8, 1.3)
    return r, str(fault)


def make_dataset(n: int = 10_000, anomaly_rate: float = 0.03, seed: int = 42,
                 drift: float = 0.0) -> pd.DataFrame:
    """Labelled dataset. Labels are only used to evaluate the model, never to train it.
    `drift` shifts every reading as if the sensors had drifted (used for evaluation)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        if rng.random() < anomaly_rate:
            r, fault = faulty_reading(rng, drift)
            r.update(is_anomaly=1, fault=fault)
        else:
            r = normal_reading(rng, drift)
            r.update(is_anomaly=0, fault="none")
        r["item_id"] = f"ITEM-{i:06d}"
        rows.append(r)
    df = pd.DataFrame(rows)
    df[["temperature", "humidity", "sound"]] = df[["temperature", "humidity", "sound"]].round(2)
    return df


if __name__ == "__main__":
    from anomaly_service.config import DATA_DIR

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = make_dataset()
    out = DATA_DIR / "sensor_training_data.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows ({df.is_anomaly.sum()} anomalies) to {out}")

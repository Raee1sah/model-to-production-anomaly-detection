import numpy as np
import pandas as pd

from anomaly_service import registry
from anomaly_service.data import normal_reading
from anomaly_service.monitoring import drift_report


def _live(n: int, drift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame([normal_reading(rng, drift) for _ in range(n)])


def test_no_drift_on_healthy_data(trained_version):
    _, _, reference = registry.load(trained_version[0])
    report = drift_report(_live(300, 0.0, 5), reference)
    assert not any(d["drift"] for d in report.values())


def test_drift_detected_on_shifted_temperature(trained_version):
    _, _, reference = registry.load(trained_version[0])
    report = drift_report(_live(300, 4.0, 6), reference)
    assert report["temperature"]["drift"]
    assert not report["humidity"]["drift"]

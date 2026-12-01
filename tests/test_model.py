import numpy as np

from anomaly_service import registry
from anomaly_service.config import FEATURES
from anomaly_service.data import FAULTS, make_dataset
from anomaly_service.model import score


def test_dataset_shape_and_rate():
    df = make_dataset(n=5000, anomaly_rate=0.03, seed=3)
    assert len(df) == 5000
    assert set(FEATURES) <= set(df.columns)
    assert 0.02 < df.is_anomaly.mean() < 0.04
    assert set(df.loc[df.is_anomaly == 1, "fault"]) <= set(FAULTS)


def test_model_meets_minimum_quality(trained_version):
    _, metrics = trained_version
    assert metrics["roc_auc"] > 0.95
    assert metrics["recall"] > 0.8
    assert metrics["f1"] > 0.7


def test_registry_roundtrip(trained_version):
    version, _ = trained_version
    model, meta, reference = registry.load(version)
    assert meta["version"] == version
    assert list(reference.columns) == FEATURES


def test_scores_are_probability_like(trained_version):
    model, _, _ = registry.load(trained_version[0])
    df = make_dataset(n=500, seed=9)
    s, flag = score(model, df)
    assert np.all((s >= 0) & (s <= 1))
    assert np.array_equal(flag, (s > 0.5).astype(int))

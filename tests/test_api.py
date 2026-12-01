import pytest
from fastapi.testclient import TestClient

from anomaly_service import store
from anomaly_service.api import app

NORMAL = {"item_id": "T-1", "temperature": 70.1, "humidity": 45.2, "sound": 72.3}
OVERHEATED = {"item_id": "T-2", "temperature": 81.0, "humidity": 44.0, "sound": 77.0}


@pytest.fixture(scope="module")
def client(trained_version):
    with TestClient(app) as c:
        yield c


def test_health(client, trained_version):
    r = client.get("/health").json()
    assert r == {"status": "ok", "model_version": trained_version[0]}


def test_normal_item_not_flagged(client):
    r = client.post("/predict", json=NORMAL).json()
    assert r["is_anomaly"] is False and r["anomaly_score"] < 0.5


def test_faulty_item_flagged(client):
    r = client.post("/predict", json=OVERHEATED).json()
    assert r["is_anomaly"] is True and r["anomaly_score"] > 0.5


def test_batch(client):
    r = client.post("/predict/batch", json={"readings": [NORMAL, OVERHEATED]})
    assert r.status_code == 200
    assert [p["is_anomaly"] for p in r.json()] == [False, True]


@pytest.mark.parametrize("bad", [
    {"temperature": 70, "humidity": 150, "sound": 72},   # impossible humidity
    {"temperature": 70, "humidity": 45},                 # missing feature
    {"temperature": "hot", "humidity": 45, "sound": 72},  # wrong type
])
def test_invalid_input_rejected(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_predictions_are_logged(client):
    before = len(store.recent())
    client.post("/predict", json=NORMAL)
    assert len(store.recent()) == before + 1


def test_reload_requires_token(client):
    assert client.post("/reload", headers={"x-admin-token": "wrong"}).status_code == 401
    r = client.post("/reload", headers={"x-admin-token": "test-token"})
    assert r.status_code == 200

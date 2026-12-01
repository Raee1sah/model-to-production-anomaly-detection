"""Point every path at a temporary folder before the package is imported,
so tests never touch real data or models."""
import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="anomaly-tests-"))
os.environ.update({
    "DATA_DIR": str(_tmp / "data"),
    "MODEL_DIR": str(_tmp / "models"),
    "DB_PATH": str(_tmp / "data" / "predictions.db"),
    "MLFLOW_TRACKING_URI": f"sqlite:///{_tmp / 'mlflow.db'}",
    "ADMIN_TOKEN": "test-token",
    "API_URL": "http://127.0.0.1:9",  # nothing listens here: reload calls fail fast
})
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from anomaly_service.data import make_dataset  # noqa: E402
from anomaly_service.train import train  # noqa: E402


@pytest.fixture(scope="session")
def trained_version():
    version, metrics = train(make_dataset(n=4000, seed=1), source="test")
    return version, metrics

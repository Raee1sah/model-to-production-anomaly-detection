"""Central configuration. Every value can be overridden with an environment variable,
so the same code runs locally, in Docker and in CI without edits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "predictions.db"))
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")

API_URL = os.getenv("API_URL", "http://localhost:8000")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me")

FEATURES = ["temperature", "humidity", "sound"]

# Model settings
CONTAMINATION = float(os.getenv("CONTAMINATION", "0.03"))
N_ESTIMATORS = int(os.getenv("N_ESTIMATORS", "200"))
RANDOM_STATE = 42

# Monitoring thresholds
WINDOW = int(os.getenv("MONITOR_WINDOW", "200"))            # last N predictions
MAX_ANOMALY_RATE = float(os.getenv("MAX_ANOMALY_RATE", "0.10"))
DRIFT_P_VALUE = float(os.getenv("DRIFT_P_VALUE", "0.01"))
DRIFT_MIN_STAT = float(os.getenv("DRIFT_MIN_STAT", "0.15"))  # KS statistic
MAX_P95_LATENCY_MS = float(os.getenv("MAX_P95_LATENCY_MS", "100"))

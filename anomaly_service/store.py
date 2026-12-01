"""Prediction store (SQLite). Every prediction is logged so it can be monitored,
audited and reused as training data later."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from anomaly_service.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    received_at   TEXT NOT NULL,
    item_id       TEXT,
    machine_id    TEXT,
    temperature   REAL NOT NULL,
    humidity      REAL NOT NULL,
    sound         REAL NOT NULL,
    anomaly_score REAL NOT NULL,
    is_anomaly    INTEGER NOT NULL,
    model_version INTEGER NOT NULL,
    latency_ms    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_time ON predictions(received_at);
CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    raised_at  TEXT NOT NULL,
    rule       TEXT NOT NULL,
    message    TEXT NOT NULL
);
"""

COLUMNS = ["received_at", "item_id", "machine_id", "temperature", "humidity", "sound",
           "anomaly_score", "is_anomaly", "model_version", "latency_ms"]


@contextmanager
def connect(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")  # lets the dashboard read while the API writes
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init(db_path: Path = DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def log_predictions(rows: list[dict], db_path: Path = DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.executemany(
            f"INSERT INTO predictions ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})",
            [tuple(r[c] for c in COLUMNS) for r in rows],
        )


def recent(n: int | None = None, db_path: Path = DB_PATH) -> pd.DataFrame:
    init(db_path)
    with connect(db_path) as conn:
        q = "SELECT * FROM predictions ORDER BY id DESC"
        df = pd.read_sql_query(q + (f" LIMIT {int(n)}" if n else ""), conn)
    return df.iloc[::-1].reset_index(drop=True)


def log_alert(raised_at: str, rule: str, message: str, db_path: Path = DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.execute("INSERT INTO alerts (raised_at, rule, message) VALUES (?, ?, ?)",
                     (raised_at, rule, message))


def alerts(n: int = 50, db_path: Path = DB_PATH) -> pd.DataFrame:
    init(db_path)
    with connect(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM alerts ORDER BY id DESC LIMIT {int(n)}", conn)

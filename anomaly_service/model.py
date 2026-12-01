"""Model definition and scoring, shared by training and the API so both use the same logic."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from anomaly_service.config import CONTAMINATION, FEATURES, N_ESTIMATORS, RANDOM_STATE


def build_pipeline(contamination: float = CONTAMINATION) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=N_ESTIMATORS, contamination=contamination,
                                    random_state=RANDOM_STATE)),
    ])


def score(model: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (anomaly_score in 0..1, is_anomaly flag).

    IsolationForest's decision_function is negative for outliers and positive for
    inliers, with 0 at the contamination cut-off. A sigmoid turns it into a 0..1
    score where 0.5 is exactly the decision threshold, which is easier to read on
    a dashboard than raw decision values.
    """
    decision = model.decision_function(X[FEATURES])
    anomaly_score = 1.0 / (1.0 + np.exp(10.0 * decision))
    return anomaly_score, (decision < 0).astype(int)

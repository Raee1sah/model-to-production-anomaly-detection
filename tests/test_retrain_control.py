import pytest

from anomaly_service.monitoring import RetrainPolicy
from anomaly_service.retrain import RetrainBusy, retrain_lock

DRIFT = {"alerts": ["data_drift"]}
CLEAN = {"alerts": []}


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_single_drift_check_does_not_retrain():
    p = RetrainPolicy(required_checks=2, cooldown_s=180)
    assert p.decide(DRIFT, {1}, 1)[0] is False


def test_drift_must_be_consecutive():
    p = RetrainPolicy(required_checks=2, cooldown_s=180)
    p.decide(DRIFT, {1}, 1)
    p.decide(CLEAN, {1}, 1)          # drift disappeared: counter resets
    assert p.decide(DRIFT, {1}, 1)[0] is False
    assert p.decide(DRIFT, {1}, 1)[0] is True


def test_cooldown_blocks_then_allows():
    clock = FakeClock()
    p = RetrainPolicy(required_checks=2, cooldown_s=180, clock=clock)
    p.decide(DRIFT, {1}, 1)
    assert p.decide(DRIFT, {1}, 1)[0] is True
    p.retrained()
    clock.t = 60
    p.decide(DRIFT, {2}, 2)
    go, reason = p.decide(DRIFT, {2}, 2)
    assert go is False and "cooldown" in reason
    clock.t = 200
    assert p.decide(DRIFT, {2}, 2)[0] is True


def test_waits_until_window_scored_by_live_model():
    p = RetrainPolicy(required_checks=1, cooldown_s=0)
    go, reason = p.decide(DRIFT, {1, 2}, 2)
    assert go is False and "older model" in reason
    assert p.decide(DRIFT, {2}, 2)[0] is True


def test_lock_prevents_parallel_retraining():
    with retrain_lock():
        with pytest.raises(RetrainBusy):
            with retrain_lock():
                pass
    with retrain_lock():  # released afterwards
        pass


def test_no_retrain_while_drift_is_still_moving():
    p = RetrainPolicy(required_checks=2, cooldown_s=0)
    p.decide(DRIFT, {1}, 1, stable=False)
    go, reason = p.decide(DRIFT, {1}, 1, stable=False)
    assert go is False and "moving" in reason
    assert p.decide(DRIFT, {1}, 1, stable=True)[0] is True


def test_stability_check():
    import numpy as np
    from anomaly_service.data import normal_reading
    from anomaly_service.monitoring import is_stable
    import pandas as pd
    rng = np.random.default_rng(0)
    win = lambda d: pd.DataFrame([normal_reading(rng, d) for _ in range(200)])  # noqa: E731
    assert is_stable(win(5.0), win(5.0))
    assert not is_stable(win(5.0), win(2.0))
    assert not is_stable(win(5.0), None)

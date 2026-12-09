import pytest
import numpy as np
import AaltoAD.pot as pot
from AaltoAD.thresholds import point_adjust, pot_fit
import AaltoAD.constants


@pytest.fixture(autouse=True)
def initialize_constants():
    # Initialize constants for testing
    AaltoAD.constants.initialize(dataset='synthetic', model='TranAD')
    yield


def test_adjust_predicts_basic():
    score = np.array([0.1, 0.8, 0.2, 0.9])
    label = np.array([0, 1, 0, 1])
    pred = point_adjust.adjust_predicts(score, label, threshold=0.5)
    assert isinstance(pred, np.ndarray)
    assert pred.shape == label.shape
    # where score > 0.5 should be predicted True
    assert pred[1] == True
    assert pred[3] == True
    assert pred[0] == False


# Three labelled segments: detected after 1 step, missed, detected at once.
SEGMENT_LABEL = np.array([0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0])
SEGMENT_PRED = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0])


def test_segment_latency_averages_detected_segments_only():
    assert point_adjust.segment_latency(SEGMENT_PRED, SEGMENT_LABEL) == 0.5


def test_segment_latency_is_none_without_a_detection():
    assert point_adjust.segment_latency(np.zeros(11), SEGMENT_LABEL) is None


def test_segment_detection_rate_counts_segments_with_an_alarm():
    assert point_adjust.segment_detection_rate(SEGMENT_PRED, SEGMENT_LABEL) == pytest.approx(2 / 3)


def test_segment_detection_rate_is_none_without_segments():
    assert point_adjust.segment_detection_rate(SEGMENT_PRED, np.zeros(11)) is None


def test_pot_eval_with_dummy_spot(monkeypatch):
    # small synthetic arrays
    init_score = np.array([0.1, 0.2, 0.05])
    score = np.array([0.2, 0.6, 0.1])
    label = np.array([0, 1, 0])

    class DummySPOT:
        def __init__(self, q):
            self.q = q

        def fit(self, init_score_, score_):
            self.init = init_score_
            self.score = score_

        def initialize(self, level=None, min_extrema=False, verbose=False):
            self.level = level
            # pot_eval reads the calibration threshold from this attribute
            self.extreme_quantile = 0.6

    # monkeypatch SPOT used by the fit helper pot_eval delegates to
    monkeypatch.setattr(pot_fit, "SPOT", DummySPOT)

    res, preds = pot.pot_eval(init_score, score, label)
    assert isinstance(res, dict)
    # expected keys
    for k in ("F1", "precision", "recall", "TP", "TN", "FP", "FN", "ROC/AUC", "threshold"):
        assert k in res
    assert isinstance(preds, np.ndarray)
    assert preds.shape == score.shape

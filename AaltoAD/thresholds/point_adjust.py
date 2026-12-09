"""Point-wise detection metrics and point-adjusted (segment-expanded) predictions.

Shared by pot.py, thresholds/pot_fit.py and thresholds/oracle.py so that none
of them has to import the others for these primitives.
"""

import numpy as np
from sklearn import metrics


def calc_point2point(predict, actual):
    """
    calculate f1 score by predict and actual.
    Args:
        predict (np.ndarray): the predict label
        actual (np.ndarray): np.ndarray
    """
    TP = np.sum(predict * actual)
    TN = np.sum((1 - predict) * (1 - actual))
    FP = np.sum(predict * (1 - actual))
    FN = np.sum((1 - predict) * actual)
    precision = TP / (TP + FP + 0.00001)
    recall = TP / (TP + FN + 0.00001)
    f1 = 2 * precision * recall / (precision + recall + 0.00001)
    try:
        roc_auc = metrics.roc_auc_score(actual, predict)
    except:
        roc_auc = 0
    return f1, precision, recall, TP, TN, FP, FN, roc_auc


# the below function is taken from OmniAnomaly code base directly
def adjust_predicts(score, label, threshold=None, pred=None, calc_latency=False):
    """
    Calculate adjusted predict labels using given `score`, `threshold` (or given `pred`) and `label`.
    Args:
        score (np.ndarray): The anomaly score
        label (np.ndarray): The ground-truth label
        threshold (float): The threshold of anomaly score.
            A point is labeled as "anomaly" if its score is lower than the threshold.
        pred (np.ndarray or None): if not None, adjust `pred` and ignore `score` and `threshold`,
        calc_latency (bool):
    Returns:
        np.ndarray: predict labels
    """
    if len(score) != len(label):
        raise ValueError("score and label must have the same length")
    score = np.asarray(score)
    label = np.asarray(label)
    latency = 0
    if pred is None:
        predict = score > threshold
    else:
        predict = pred
    actual = label > 0.1
    anomaly_state = False
    anomaly_count = 0
    for i in range(len(score)):
        if actual[i] and predict[i] and not anomaly_state:
            anomaly_state = True
            anomaly_count += 1
            for j in range(i, 0, -1):
                if not actual[j]:
                    break
                else:
                    if not predict[j]:
                        predict[j] = True
                        latency += 1
        elif not actual[i]:
            anomaly_state = False
        if anomaly_state:
            predict[i] = True
    if calc_latency:
        return predict, latency / (anomaly_count + 1e-4)
    else:
        return predict


def _first_alarms(pred, label):
    """Offset of the first alarm in each labeled anomaly segment.

    Args:
        pred: Binary alarms per step.
        label: Binary ground truth per step; each contiguous run of 1s is a segment.

    Returns:
        One entry per segment, in order: the offset from the segment start to
        its first pred==1, or None when the segment has no alarm.

    Raises:
        ValueError: If `pred` and `label` differ in length.
    """
    pred = np.asarray(pred).astype(bool)
    label = np.asarray(label).astype(bool)
    if len(pred) != len(label):
        raise ValueError("pred and label must have the same length")
    padded = np.concatenate(([False], label, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]  # exclusive
    return [
        int(np.argmax(pred[s:e])) if pred[s:e].any() else None
        for s, e in zip(starts, ends)
    ]


def segment_latency(pred, label):
    """Average latency to first alarm over the detected anomaly segments.

    For each contiguous run of label==1 with an alarm in it, latency is the
    offset from the segment start to the first pred==1 inside it. Segments
    without an alarm are left out (see `segment_detection_rate`). Returns None
    if no segment is detected.
    """
    latencies = [a for a in _first_alarms(pred, label) if a is not None]
    if not latencies:
        return None
    return float(np.mean(latencies))


def segment_detection_rate(pred, label):
    """Fraction of labeled anomaly segments with at least one alarm.

    Returns None if there are no segments.
    """
    alarms = _first_alarms(pred, label)
    if not alarms:
        return None
    return sum(a is not None for a in alarms) / len(alarms)

"""Metric lookup, formatting, and comparison for sweep results.

Public API: hyperparameter_key, best_result, rank_key,
value, column_value, is_unlabeled, detected, detection_rate, format_metric,
format_number, table_sort_metric. Underscore-prefixed helpers are internal.
"""

import json
import math

from AaltoAD.report import cli

LOWER_IS_BETTER = {"P_latency", "FPR", "threshold", "calibration_loss"}


TOP_LEVEL_METRICS = {
    "calibration_loss",
    "eval_time",
}  # metrics that are not in the method block


SUMMARY_SORT_METRIC = "pot.F1"


def _metric_path(name, method):
    """Full lookup path for a bare metric name: 'F1' -> '<method>.F1'."""
    if "." in name or name in TOP_LEVEL_METRICS:
        return name
    return f"{method}.{name}"


def _no_detection(result, method):
    """True when `result`'s `method` block has no true positives.

    `segment_latency` charges an undetected segment its full length, so such a
    latency records how long the segment was, not how long detection took. It
    must not be ranked or printed as a detection time — and its value varies
    with the model's warm-up, which makes it look faster the more rows a model
    drops before scoring.
    """
    counts = _confusion_counts(result, method) if result else None
    return counts is not None and counts[0] == 0


def format_metric(result, path, method):
    """Format one metric cell, as an em dash for a latency that is really a non-detection."""
    if (
        isinstance(path, str)
        and path.endswith(".P_latency")
        and _no_detection(result, method)
    ):
        return "---"
    return format_number(column_value(result, path))


def rank_key(result, metric, method):
    """Sort key ranking one result by `metric`, best first.

    `metric` is a tuple of bare names (see `cli.metric_list`) read from the `method`
    block, each in its natural direction. A missing value sorts last within its
    own term, and so does the latency of a model that never fired (see
    `_no_detection`), so a model that never fires cannot outrank one that does.
    """
    key = []
    for name in cli.metric_list(metric):
        value = _metric_value(result, _metric_path(name, method)) if result else None
        if name == "P_latency" and _no_detection(result, method):
            value = None
        if value is None:
            key.append(float("inf"))
        else:
            key.append(value if name in LOWER_IS_BETTER else -value)
    return tuple(key)


def value(d, dotted_key):
    """Look up a possibly-dotted key like 'pot.F1' in a nested dict, returning None if absent."""
    cur = d
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _metric_value(result, metric):
    """Return the metric as a float, or None if absent/non-numeric/NaN."""
    try:
        v = float(value(result, metric))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def hyperparameter_key(result):
    """Canonical key identifying a hyperparameter configuration."""
    return json.dumps(result.get("applied_hyperparameters", {}), sort_keys=True)


def _confusion_counts(result, method):
    """Return (TP, FP, FN) for a method block, or None if any is absent.

    POT blocks store upper-case keys, oracle blocks lower-case ones.
    """
    block = result.get(method)
    if not isinstance(block, dict):
        return None
    out = []
    for name in ("TP", "FP", "FN"):
        v = block.get(name, block.get(name.lower()))
        if v is None:
            return None
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            return None
    return tuple(out)


def best_result(results, selection_metric, method=None):
    """Return the best of `results` by `selection_metric`, read from the `method` block.

    Ranking is `rank_key`, so a multi-part metric such as ('P_latency', 'FPR',
    'F1') is resolved term by term. A result missing every term ranks last but
    is still returned when it is all there is, so its other columns render
    instead of blanking the row to N/A.
    """
    if not results:
        return None
    method = method or cli.THRESHOLD_METHOD
    return min(results, key=lambda r: rank_key(r, selection_metric, method))


def format_number(value):
    """Format a numeric value for display (scientific notation below 1e-3)."""
    if value is None:
        return "N/A"
    try:
        v = float(value)
        if math.isnan(v):
            return "NaN"
        if v == int(v) and abs(v) < 1e15:
            return str(int(v))
        if abs(v) < 1e-3:
            return f"{v:.3e}"
        return f"{v:.4f}"
    except (TypeError, ValueError):
        return str(value)


def is_unlabeled(result):
    """Return True when a result has no positive labels (pot.TP + pot.FN == 0).

    Returns False if the pot section or the required keys are absent.
    """
    pot = result.get("pot")
    if not isinstance(pot, dict):
        return False
    tp = pot.get("TP")
    fn = pot.get("FN")
    if tp is None or fn is None:
        return False
    try:
        return float(tp) + float(fn) == 0
    except (TypeError, ValueError):
        return False


def detected(result):
    """Return detected count (pot.TP + pot.FP), or None if keys absent."""
    pot = result.get("pot")
    if not isinstance(pot, dict):
        return None
    tp = pot.get("TP")
    fp = pot.get("FP")
    if tp is None or fp is None:
        return None
    try:
        return float(tp) + float(fp)
    except (TypeError, ValueError):
        return None


def detection_rate(result):
    """Return detected / total (TP+FP+TN+FN), or None if keys absent or denominator zero."""
    pot = result.get("pot")
    if not isinstance(pot, dict):
        return None
    tp = pot.get("TP")
    fp = pot.get("FP")
    tn = pot.get("TN")
    fn = pot.get("FN")
    if any(v is None for v in (tp, fp, tn, fn)):
        return None
    try:
        total = float(tp) + float(fp) + float(tn) + float(fn)
        if total == 0:
            return None
        return (float(tp) + float(fp)) / total
    except (TypeError, ValueError):
        return None


def column_value(result, path_or_fn):
    """Return a column value from a result dict.

    `path_or_fn` may be a dotted path string or a callable taking the result dict.
    """
    if callable(path_or_fn):
        return path_or_fn(result)
    return value(result, path_or_fn)


def table_sort_metric(selection_metric):
    """Fallback single metric for the unlabeled tables, which cannot rank by detections."""
    selection_metric = selection_metric if isinstance(selection_metric, str) else ",".join(selection_metric)
    return selection_metric if "." in selection_metric else SUMMARY_SORT_METRIC

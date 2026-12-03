"""Fit the conformal, POT and oracle thresholds of one run and evaluate their metric blocks."""

import numpy as np

from AaltoAD.metrics import common_metrics
from AaltoAD.thresholds import conformal, oracle, pot_fit

# The metric blocks the report fits, one per threshold method and variant.
METHOD_BLOCKS = (
    "conformal",
    "conformal_expanded",
    "pot",
    "pot_expanded",
    "oracle",
    "oracle_expanded",
)


def _to_jsonable(value):
    """Recursively convert numpy scalar/array values inside `value` to native Python types."""
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def fit_blocks(calib, test, labels, q, level, conformal_q=None, methods=METHOD_BLOCKS):
    """Fit thresholds on one run's prediction errors and evaluate the requested blocks.

    Args:
        calib: Calibration prediction errors; the POT and conformal thresholds
            are fitted on them.
        test: Test prediction errors the blocks are evaluated on.
        labels: Test ground truth; the oracle threshold is searched on it.
        q: Risk of the POT fit (``pot_fit.fit_pot_threshold``).
        level: Initial quantile level of the POT fit.
        conformal_q: False alarm rate of the conformal threshold; `q` when None.
        methods: Names from `METHOD_BLOCKS` to evaluate. Only the thresholds
            these blocks need are fitted.

    Returns:
        ``{name: block}`` for each name in `methods`, with plain,
        JSON-serialisable Python numeric types.
    """
    blocks = {}
    if {"conformal", "conformal_expanded"} & set(methods):
        thr = conformal.conformal_threshold(calib, q if conformal_q is None else conformal_q)
        for name, expand in (("conformal", False), ("conformal_expanded", True)):
            if name in methods:
                blocks[name] = conformal.conformal_metrics(test, labels, thr, expand)
    if {"pot", "pot_expanded"} & set(methods):
        thr = pot_fit.fit_pot_threshold(calib, test, q, level)
        for name, expand in (("pot", False), ("pot_expanded", True)):
            if name in methods:
                blocks[name] = common_metrics(test, labels, thr, expand)
    for name, expand in (("oracle", False), ("oracle_expanded", True)):
        if name in methods:
            thr = oracle.oracle_threshold(test, labels, expand_segments=expand)
            blocks[name] = common_metrics(test, labels, thr, expand)
    return _to_jsonable(blocks)

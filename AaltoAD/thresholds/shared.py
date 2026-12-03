"""Fit POT/oracle thresholds shared across datasets for one configuration."""

import numpy as np

from AaltoAD.metrics import common_metrics
from AaltoAD.thresholds import conformal, oracle, pot_fit, scores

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


def shared_threshold_blocks(results_by_dataset, q, level, conformal_q=None):
    """Fit and evaluate shared thresholds for one model/hyperparameter configuration.

    `results_by_dataset` is ``{dataset: result_dict}``, one result per
    dataset for the same configuration. Loads each dataset's calibration/test
    scores and labels, pools calibration scores to fit one POT threshold
    (``fit_pot_threshold``, at the run's swept risk `q`) and one conformal
    threshold (``conformal_threshold`` at `conformal_q`, defaulting to `q` when
    it is None), and concatenates test
    scores/labels to search one raw and one segment-expanded oracle threshold
    (``shared_oracle_threshold``). Per dataset, evaluates every block at the
    shared thresholds.

    Returns ``{dataset: {'conformal': ..., 'conformal_expanded': ..., 'pot':
    ..., 'pot_expanded': ..., 'oracle': ..., 'oracle_expanded': ...}}`` with
    plain, JSON-serialisable Python numeric types, or ``None`` if any dataset's
    score CSVs could not be loaded.
    """
    per_dataset_scores = {}
    for ds, result in results_by_dataset.items():
        loaded = scores.load_run_scores(result)
        if loaded is None:
            return None
        per_dataset_scores[ds] = loaded

    pooled_calib = np.concatenate(
        [calib for calib, _, _ in per_dataset_scores.values()]
    )
    pooled_test = np.concatenate([test for _, test, _ in per_dataset_scores.values()])
    pot_threshold = pot_fit.fit_pot_threshold(pooled_calib, pooled_test, q, level)
    conformal_thr = conformal.conformal_threshold(
        pooled_calib, q if conformal_q is None else conformal_q
    )

    test_list = [test for _, test, _ in per_dataset_scores.values()]
    label_list = [labels for _, _, labels in per_dataset_scores.values()]
    oracle_threshold_raw = oracle.shared_oracle_threshold(
        test_list, label_list, expand_segments=False
    )
    oracle_threshold_expanded = oracle.shared_oracle_threshold(
        test_list, label_list, expand_segments=True
    )

    blocks = {}
    for ds, (_, test, labels) in per_dataset_scores.items():
        blocks[ds] = {
            "conformal": conformal.conformal_metrics(
                test, labels, conformal_thr, False
            ),
            "conformal_expanded": conformal.conformal_metrics(
                test, labels, conformal_thr, True
            ),
            "pot": common_metrics(test, labels, pot_threshold, False),
            "pot_expanded": common_metrics(test, labels, pot_threshold, True),
            "oracle": common_metrics(test, labels, oracle_threshold_raw, False),
            "oracle_expanded": common_metrics(
                test, labels, oracle_threshold_expanded, True
            ),
        }
    return _to_jsonable(blocks)


def group_configurations(by_dataset, hp_key, pick_best):
    """Group results by (model, hyperparameter key) across datasets.

    `by_dataset` is ``{dataset: {model: [result, ...]}}`` as loaded by the
    report. `hp_key(result)` returns the configuration key; when a dataset has
    several results with the same key, `pick_best(results)` chooses one.
    Returns ``{(model, key): {dataset: result}}``.
    """
    groups = {}
    for ds, by_model in by_dataset.items():
        for model, results in by_model.items():
            by_hp = {}
            for r in results:
                by_hp.setdefault(hp_key(r), []).append(r)
            for key, candidates in by_hp.items():
                chosen = (
                    candidates[0] if len(candidates) == 1 else pick_best(candidates)
                )
                groups.setdefault((model, key), {})[ds] = chosen
    return groups


METHOD_BLOCKS = (
    "conformal",
    "conformal_expanded",
    "pot",
    "pot_expanded",
    "oracle",
    "oracle_expanded",
)

# A conformal threshold is defined by the calibration sample it is fitted on,
# and the report fits it on the pooled calibration of every dataset it covers.
# There is therefore no meaningful per-dataset conformal block to preserve: the
# shared fit *is* the conformal result, so it is also written to the top level,
# where --threshold-method conformal reads it.
SHARED_ONLY_BLOCKS = ("conformal", "conformal_expanded")


def apply_blocks(results_by_dataset, blocks):
    """Store the shared blocks under ``result["shared"]`` and mark the result.

    The local (per-dataset) pot/oracle blocks stay in place;
    ``with_blocks(result, "shared")`` yields a view where the shared ones
    replace them. `SHARED_ONLY_BLOCKS` are additionally written to the top
    level, since they have no local counterpart.
    """
    for ds, r in results_by_dataset.items():
        r["shared"] = {
            name: blocks[ds][name] for name in METHOD_BLOCKS if name in blocks[ds]
        }
        r["shared_threshold"] = True
        for name in SHARED_ONLY_BLOCKS:
            if name in blocks[ds]:
                r[name] = blocks[ds][name]


def with_blocks(result, key):
    """Shallow copy of `result` with its four method blocks taken from ``result[key]``.

    Returns ``None`` if `result` has no ``key`` entry.
    """
    alt = result.get(key)
    if not isinstance(alt, dict):
        return None
    view = dict(result)
    for name in METHOD_BLOCKS:
        if name in alt:
            view[name] = alt[name]
    return view

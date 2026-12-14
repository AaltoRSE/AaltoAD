"""Loading of one dataset's sweep results for the report pipeline.

`load_model_runs` reads every ``*_results.json`` of a dataset together with
the prediction errors and labels in its score CSVs, once, and optionally
smooths the prediction errors, so that model selection, metric calculation
and plotting all work on the same values.
"""

import json
import os
from glob import glob

import numpy as np

from AaltoAD.thresholds import scores, fit


def _rolling_mean(values, window):
    """Centred rolling mean of `values`, keeping only full windows.

    The result is ``window - 1`` steps shorter than `values`: ``(window-1)//2``
    steps are lost at the start and ``window//2`` at the end.
    """
    return np.convolve(values, np.ones(window) / window, mode="valid")


def _smooth_scores(sc, window):
    """Smooth the prediction errors of one run's scores dict.

    `calib` and `test` are replaced by their rolling means (`_rolling_mean`).
    `labels` become the maximum over the same windows, so a smoothed step is
    anomalous when its window contains any anomalous step, and `timestamps`
    are trimmed to match the smoothed test errors. Segment boundaries are
    ignored: the window runs across them.

    Args:
        sc: The dict returned by `scores.load_run_scores`.
        window: Rolling-mean window in steps; 1 leaves the scores unchanged.

    Returns:
        The smoothed scores dict, or None when the test series, or a
        non-empty calibration series, is shorter than the window. An empty
        calibration series (no calibration data) stays empty.
    """
    if window <= 1:
        return sc
    if 0 < len(sc["calib"]) < window or len(sc["test"]) < window:
        return None
    start, end = (window - 1) // 2, len(sc["test"]) - window // 2
    timestamps = sc["timestamps"]
    return {
        "calib": _rolling_mean(sc["calib"], window) if len(sc["calib"]) else sc["calib"],
        "test": _rolling_mean(sc["test"], window),
        "labels": np.lib.stride_tricks.sliding_window_view(sc["labels"], window).max(
            axis=1
        ),
        "timestamps": None if timestamps is None else timestamps[start:end],
    }


def load_model_runs(dataset, results_folder="results", smooth_window=1):
    """Load every run of `dataset`, grouped by model, with its scores attached.

    Each result dict gets ``_source_path`` (its JSON file) and ``_scores``:
    the dict returned by `scores.load_run_scores`, with the prediction errors
    smoothed when `smooth_window` is above 1, or None when the run's labels
    CSV is missing, a score CSV is unreadable, or a series is shorter than
    the window
    (printed as one warning per model).
    The metric blocks in the JSON (`fit.METHOD_BLOCKS`) are removed, since
    the report calculates them.

    Args:
        dataset: Name of the dataset folder under `results_folder`.
        results_folder: Folder holding one subfolder of results per dataset.
        smooth_window: Steps in the centred rolling mean applied to the test
            and calibration prediction errors; the labels and timestamps are
            trimmed by ``(w-1)//2`` steps at the start and ``w//2`` at the end
            to match. 1 means no smoothing.

    Returns:
        ``{model: [result, ...]}``, or ``{}`` (with a message) when the
        dataset has no result files.
    """
    pattern = os.path.join(results_folder, dataset, "*_results.json")
    by_model = {}
    too_short = set()
    for path in glob(pattern):
        with open(path) as f:
            data = json.load(f)
        data["_source_path"] = path
        for name in fit.METHOD_BLOCKS:
            data.pop(name, None)
        model = data.get("model", "unknown")
        sc = scores.load_run_scores(data)
        data["_scores"] = None if sc is None else _smooth_scores(sc, smooth_window)
        if sc is not None and data["_scores"] is None:
            too_short.add(model)
        by_model.setdefault(model, []).append(data)
    for model in sorted(too_short):
        print(
            f"Warning: some {model} runs have fewer prediction errors than the "
            f"smoothing window ({smooth_window}); they are left out."
        )
    if not by_model:
        print(f'No results found for dataset "{dataset}" in {results_folder}/')
    return by_model

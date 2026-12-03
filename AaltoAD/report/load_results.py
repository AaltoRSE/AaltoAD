"""Loading of one dataset's sweep results for the report pipeline.

`load_model_runs` reads every ``*_results.json`` of a dataset together with
the prediction errors and labels in its score CSVs, once, so that model
selection, metric calculation and plotting all work on the same values.
"""

import json
import os
from glob import glob

from AaltoAD.thresholds import scores, fit


def load_model_runs(dataset, results_folder="results"):
    """Load every run of `dataset`, grouped by model, with its scores attached.

    Each result dict gets ``_source_path`` (its JSON file) and ``_scores``:
    the dict returned by `scores.load_run_scores`, or None when the run's
    score CSVs are missing or unreadable. The metric blocks in the JSON
    (`fit.METHOD_BLOCKS`) are removed, since the report calculates them.

    Args:
        dataset: Name of the dataset folder under `results_folder`.
        results_folder: Folder holding one subfolder of results per dataset.

    Returns:
        ``{model: [result, ...]}``, or ``{}`` (with a message) when the
        dataset has no result files.
    """
    pattern = os.path.join(results_folder, dataset, "*_results.json")
    by_model = {}
    for path in glob(pattern):
        with open(path) as f:
            data = json.load(f)
        data["_source_path"] = path
        for name in fit.METHOD_BLOCKS:
            data.pop(name, None)
        data["_scores"] = scores.load_run_scores(data)
        by_model.setdefault(data.get("model", "unknown"), []).append(data)
    if not by_model:
        print(f'No results found for dataset "{dataset}" in {results_folder}/')
    return by_model

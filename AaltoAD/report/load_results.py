"""Loading of sweep result JSON files for the report pipeline.

`load_results` reads one dataset's ``*_results.json`` files into the by-model
mapping the report pipeline works on, and fits/attaches the threshold blocks.
"""

import json
import os
from glob import glob

from tqdm import tqdm

from AaltoAD import constants
from AaltoAD.report import metrics
from AaltoAD.thresholds import shared


def load_results(dataset, results_folder="results", conformal_q=constants.CONFORMAL_Q):
    """Load the result JSONs of one dataset and attach the threshold blocks.

    Returns ``{model: [results]}``, or ``{}`` (with a message) when the dataset
    has no result files. The thresholds are fitted here because the conformal
    threshold is defined by the calibration sample it is fitted on.
    """
    by_model = _load_dataset(dataset, results_folder)
    if not by_model:
        print(f'No results found for dataset "{dataset}" in {results_folder}/')
        return {}
    _fit_threshold_blocks({dataset: by_model}, conformal_q)
    return by_model


def _load_dataset(dataset, results_folder):
    """Load all result JSONs for a dataset, grouped by model."""
    pattern = os.path.join(results_folder, dataset, "*_results.json")
    files = glob(pattern)
    by_model = {}
    for path in files:
        with open(path) as f:
            data = json.load(f)
        # Remember where this result came from so per-model plots can locate the
        # matching *_labels.csv (same path with _results.json -> _labels.csv).
        data["_source_path"] = path
        model = data.get("model", "unknown")
        by_model.setdefault(model, []).append(data)
    return by_model


def _fit_threshold_blocks(by_dataset, conformal_q=constants.CONFORMAL_Q):
    """Fit the threshold blocks of every result and attach them, in place.

    Every metric block is calculated here: the `shared.METHOD_BLOCKS` read
    from the results JSONs are removed first. Only configurations (model +
    hyperparameters) with a run in every dataset are processed; per dataset
    the lowest-``calibration_loss`` run represents the configuration and gets
    the blocks (see ``shared.apply_blocks``). Other results are left without
    blocks. POT uses each configuration's swept ``q``; the conformal threshold
    uses `conformal_q`.
    """
    for by_model in by_dataset.values():
        for results in by_model.values():
            for r in results:
                for name in shared.METHOD_BLOCKS:
                    r.pop(name, None)

    datasets = list(by_dataset)
    groups = shared.group_configurations(
        by_dataset,
        metrics.hyperparameter_key,
        lambda rs: metrics.best_result(rs, "calibration_loss"),
    )
    complete = {k: v for k, v in groups.items() if set(v) == set(datasets)}
    print(
        f"Fitting thresholds for {len(complete)} configurations on the calibration of {datasets}"
    )

    shared_count, skipped_count = {}, {}
    for (model, _), members in groups.items():
        if set(members) != set(datasets):
            skipped_count[model] = skipped_count.get(model, 0) + 1

    for (model, _), results_by_dataset in tqdm(
        complete.items(), desc="shared thresholds", unit="config"
    ):
        q = (
            next(iter(results_by_dataset.values()))
            .get("applied_hyperparameters", {})
            .get("q", 1e-5)
        )
        constants.initialize(datasets[0], model)
        blocks = shared.shared_threshold_blocks(
            results_by_dataset, q, constants.level, conformal_q
        )
        if blocks is None:
            skipped_count[model] = skipped_count.get(model, 0) + 1
            continue
        shared.apply_blocks(results_by_dataset, blocks)
        shared_count[model] = shared_count.get(model, 0) + 1

    for model in sorted(set(shared_count) | set(skipped_count)):
        print(
            f"  {model}: {shared_count.get(model, 0)} configuration(s) shared, "
            f"{skipped_count.get(model, 0)} skipped (missing runs or CSVs)"
        )

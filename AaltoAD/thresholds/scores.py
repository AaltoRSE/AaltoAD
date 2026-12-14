"""Load per-run calibration/test scores and labels from a result's sidecar CSVs."""

import os

import pandas as pd


def load_run_scores(result):
    """Load the prediction errors and labels of one saved result dict.

    Reads ``<...>_labels.csv`` (columns include ``ground_truth`` and
    ``prediction_error``, optionally ``timestamp``) and
    ``<...>_calib_scores.csv`` (column ``prediction_error``), located next to
    ``result["_source_path"]`` by replacing the ``_results.json`` suffix.

    Returns:
        A dict with float numpy arrays ``calib`` (calibration prediction
        errors), ``test`` (test prediction errors) and ``labels`` (test ground
        truth), and ``timestamps``: the test ``timestamp`` column as a numpy
        array, or None when the CSV has none. ``calib`` is empty when the
        calibration CSV does not exist (the run had no calibration data).
        Returns None if the source path is missing, the labels CSV cannot be
        read, the calibration CSV exists but cannot be read, or a required
        column is absent. The calibration CSV may have a different row count
        than the test CSV.
    """
    src = result.get("_source_path")
    if not src:
        return None
    labels_path = src.replace("_results.json", "_labels.csv")
    calib_path = src.replace("_results.json", "_calib_scores.csv")
    try:
        labels_df = pd.read_csv(labels_path)
        calib_df = (
            pd.read_csv(calib_path)
            if os.path.exists(calib_path)
            else pd.DataFrame({"prediction_error": []})
        )
    except (OSError, ValueError):
        return None
    if (
        "prediction_error" not in labels_df.columns
        or "ground_truth" not in labels_df.columns
    ):
        return None
    if "prediction_error" not in calib_df.columns:
        return None
    timestamps = (
        labels_df["timestamp"].to_numpy() if "timestamp" in labels_df.columns else None
    )
    return {
        "calib": calib_df["prediction_error"].to_numpy(dtype=float),
        "test": labels_df["prediction_error"].to_numpy(dtype=float),
        "labels": labels_df["ground_truth"].to_numpy(dtype=float),
        "timestamps": timestamps,
    }

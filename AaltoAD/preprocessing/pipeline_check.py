"""Small generated dataset for running the full pipeline as a check.

Not a benchmark: it is a few hundred rows of noisy sine waves with segmented
train, calibration and test partitions and one labelled anomaly in each test
segment, so that every model, the thresholds and the report can be run end to
end in seconds with the data types and layout real datasets have.
"""

import os

import numpy as np

from AaltoAD.preprocessing.utils import normalize

# Name of the processed dataset folder.
NAME = "pipeline_check"
N_FEATURES = 4
# Rows per segment of each partition.
SEGMENTS = {"train": [150, 150], "calib": [80], "test": [100, 100]}
# Anomaly in every test segment: start row within the segment, length, and
# the offset added to the anomalous features.
ANOMALY_START, ANOMALY_LENGTH, ANOMALY_OFFSET = 50, 10, 0.8
ANOMALY_FEATURES = [0, 2]


def _segment(rng, rows, start):
    """Noisy sine waves of `rows` steps from time step `start`, one per feature."""
    t = np.arange(start, start + rows)[:, None]
    periods = np.arange(1, N_FEATURES + 1) * 12.0
    return np.sin(2 * np.pi * t / periods) + rng.normal(0, 0.1, (rows, N_FEATURES))


def load_pipeline_check(folder, seed=0):
    """Generate the dataset and write it to `folder` as processed .npy files.

    Writes train, calib, test and labels (per row and feature, 1 in the
    anomalous rows of `ANOMALY_FEATURES`) and {partition}_lengths.npy with
    the rows of each segment (`SEGMENTS`). Data is normalized with the train
    minimum and maximum.

    Args:
        folder: Output folder, e.g. ``processed/pipeline_check``.
        seed: Seed of the noise.
    """
    rng = np.random.default_rng(seed)
    data, start = {}, 0
    for partition, lengths in SEGMENTS.items():
        parts = []
        for rows in lengths:
            parts.append(_segment(rng, rows, start))
            start += rows
        data[partition] = np.concatenate(parts)

    labels = np.zeros_like(data["test"])
    segment_start = 0
    for rows in SEGMENTS["test"]:
        first = segment_start + ANOMALY_START
        labels[first : first + ANOMALY_LENGTH, ANOMALY_FEATURES] = 1
        segment_start += rows
    data["test"] = data["test"] + ANOMALY_OFFSET * labels

    data["train"], min_a, max_a = normalize(data["train"])
    for partition in ("calib", "test"):
        data[partition], _, _ = normalize(data[partition], min_a, max_a)

    os.makedirs(folder, exist_ok=True)
    for name, array in [*data.items(), ("labels", labels)]:
        np.save(os.path.join(folder, f"{name}.npy"), array.astype("float64"))
    for partition, lengths in SEGMENTS.items():
        np.save(
            os.path.join(folder, f"{partition}_lengths.npy"), np.array(lengths, dtype=int)
        )

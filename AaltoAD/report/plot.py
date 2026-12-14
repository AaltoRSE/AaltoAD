"""Prediction-error plot generation for dataset reports."""

import json
import math
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from AaltoAD import constants
from AaltoAD.report import cli, metrics
from AaltoAD.report.report_figures import downsample, style

# How many models the prediction-error overlay shows. Kept small so the overlay
# stays readable; --plot-models overrides it.
DEFAULT_PLOT_MODELS = constants.PLOT_MODELS


PLOT_VALUE_CLIP = 2.0


# Combined image of every per-model plot, written into the plots folder, how
# many plots it sets per row and how wide each plot is in it (pixels).
MODEL_GRID_FILE = "all_models.png"
MODEL_GRID_COLUMNS = 3
MODEL_GRID_CELL_WIDTH = 1000


PLOT_Y_TOP = 2.2


# Tick label of each test segment on the overlay's x axis.
SEGMENT_LABEL = "segment {}"


# Default downsampling of plotted series (--downsample, --downsample-window).
DOWNSAMPLE = constants.DOWNSAMPLE


DOWNSAMPLE_WINDOWS = dict(constants.DOWNSAMPLE_WINDOWS)


DOWNSAMPLERS = {
    "min": downsample.min_in_window,
    "max": downsample.max_in_window,
    "mean": downsample.mean_in_window,
    "nth": downsample.every_nth_step,
}


def _downsample(series, mode=DOWNSAMPLE, window=None, clip=True):
    """Reduce a plotted series, returning ``(low, high)``; `low` is None for a plain line.

    `mode` is one of `DOWNSAMPLERS` or "range" (see
    `AaltoAD.report_figures.downsample`). With `clip`, values are also clipped
    to `PLOT_VALUE_CLIP`, so every threshold-scaled plot is drawn on the same
    scale; raw prediction errors are not clipped.
    """
    window = DOWNSAMPLE_WINDOWS.get(mode, 10) if window is None else window
    finish = _clip_for_plot if clip else (lambda values: values)
    if mode == "range":
        low, high = downsample.min_max_in_window(series, window)
        return finish(low), finish(high)
    reduce = DOWNSAMPLERS.get(mode, downsample.max_in_window)
    return None, finish(reduce(series, window))


# Methods a per-model plot draws a reference line for, when the result has them.
REFERENCE_METHODS = ("conformal", "pot", "oracle")


def _thresholds(result):
    """``{method: threshold}`` for every `REFERENCE_METHODS` block with a usable threshold."""
    found = {}
    for method in REFERENCE_METHODS:
        value = _plot_threshold(result, method)
        if value is not None:
            found[method] = value
    return found


def _plot_threshold(result, method):
    """Threshold used to scale a result's errors in plots, or None if missing/non-positive."""
    block = result.get(method) if isinstance(result, dict) else None
    if not isinstance(block, dict):
        return None
    try:
        value = float(block.get("threshold"))
    except (TypeError, ValueError):
        return None
    return value if value > 0 and not math.isnan(value) else None


def _by_timestamp(values, timestamps):
    """Return `values` as a Series indexed by the integer test `timestamps`.

    Windowed models drop the first rows of every segment, so row numbers do not
    line up between models; the timestamp does. Falls back to the row number
    when `timestamps` is None or not integer.
    """
    if timestamps is not None and np.issubdtype(timestamps.dtype, np.integer):
        return pd.Series(values, index=timestamps)
    return pd.Series(values)


def _test_segment_bounds(dataset):
    """Return the start row of each test segment plus the end, or None.

    Read from ``<output_folder>/<dataset>/test_lengths.npy``. None when the
    file is missing or there is only one segment, so the caller keeps a plain
    numeric axis.
    """
    path = os.path.join(constants.output_folder, dataset, "test_lengths.npy")
    if not os.path.exists(path):
        return None
    lengths = np.load(path).tolist()
    if len(lengths) < 2:
        return None
    return [0] + np.cumsum(lengths).tolist()


def _label_test_segments(ax, bounds):
    """Mark segment boundaries and label each test segment at its centre."""
    for edge in bounds[1:-1]:
        ax.axvline(edge, color="grey", linewidth=0.8)
    centres = [(a + b) / 2 for a, b in zip(bounds[:-1], bounds[1:])]
    ax.set_xticks(centres)
    ax.set_xticklabels([SEGMENT_LABEL.format(i + 1) for i in range(len(centres))])
    ax.set_xlim(bounds[0], bounds[-1])


def _window_anomalies(ground_truth, mode=DOWNSAMPLE, window=None):
    """Mark every row of a downsampling window anomalous if any row in it is.

    Uses the same windows as `_downsample`, which draws each window at its
    first row; shading whole windows keeps the shading on the same grid as the
    plotted series.
    """
    window = DOWNSAMPLE_WINDOWS.get(mode, 10) if window is None else window
    starts = (ground_truth.index // window) * window
    return ground_truth.groupby(starts).transform("max")


def _y_label(threshold_method):
    """Y-axis label: errors scaled by the `threshold_method` threshold, or raw when None."""
    if threshold_method is None:
        return "prediction error"
    return f"prediction error / {threshold_method} threshold"


def _clip_for_plot(values):
    """Clip threshold-scaled values to `PLOT_VALUE_CLIP` so every plot shares one y scale."""
    return values.clip(upper=PLOT_VALUE_CLIP)


def generate_prediction_error_plot(
    dataset,
    selection_metric,
    by_model,
    output_path,
    models=None,
    n_models=DEFAULT_PLOT_MODELS,
    threshold_method=cli.THRESHOLD_METHOD,
    model_order=None,
    downsample_mode=DOWNSAMPLE,
    downsample_window=None,
):
    """Overlay each model's best-result prediction_error for a dataset.

    With `threshold_method` None (a dataset without calibration data, so
    without thresholds) each model's first run is plotted as raw prediction
    errors, unclipped and without a threshold line, and every model is shown
    unless `models` is given.

    `models`, when given, fixes which models are plotted (and their order)
    instead of the top `n_models` by `model_order`; a hand-picked
    ``model-order.json`` is passed that way (see `plot_model_selection`).

    For each model, take its best result (by `selection_metric`) and plot its
    test prediction errors (``result["_scores"]``, see
    `load_results.load_model_runs`) scaled by that model's `threshold_method`
    threshold, so the threshold is 1 for every model. Series are aligned on
    the test timestamps, since windowed
    models drop different rows at each segment start; calibration scores are
    left out because they carry no timestamps. The threshold is drawn once
    (dashed) and anomaly regions are shaded once. The
    series are downsampled to every 10th time step before plotting. The
    figure is saved as a PNG at ``output_path``.
    """
    scaled = threshold_method is not None
    if scaled:
        model_order = cli.metric_list(
            selection_metric if model_order is None else model_order
        )
    series = {}
    ground_truth = None
    best_by_model = {}
    for model, results in by_model.items():
        best = metrics.best_result(results, selection_metric) if scaled else results[0]
        if not best or best.get("_scores") is None:
            continue
        sc = best["_scores"]
        # Scale by the report's threshold, so it maps to 1 for every model.
        threshold = _plot_threshold(best, threshold_method) if scaled else 1.0
        if not threshold:
            print(
                f"No usable {threshold_method} threshold for {model}; skipping in plot."
            )
            continue
        series[model] = _by_timestamp(sc["test"], sc["timestamps"]) / threshold
        best_by_model[model] = best
        # Ground truth is shared across models for a dataset; each windowed
        # model misses some rows, so take the union over the models.
        gt = _by_timestamp(sc["labels"], sc["timestamps"])
        ground_truth = gt if ground_truth is None else ground_truth.combine_first(gt)

    if not series:
        print(f"No prediction_error data found for {dataset}; skipping plot.")
        return

    # Keep only the `n_models` best models (see `metrics.rank_key`) so the overlay
    # stays readable.
    if models is not None:
        series = {m: series[m] for m in models if m in series}
    elif scaled and len(series) > n_models:
        keep = sorted(
            series,
            key=lambda m: metrics.rank_key(
                best_by_model[m], model_order, threshold_method
            ),
        )[:n_models]
        series = {m: series[m] for m in keep}

    # Models drop different rows, so the outer join leaves the union index
    # unsorted; sort it or the lines wrap back to the start.
    combined = pd.concat(series, axis=1).sort_index()

    low, combined = _downsample(
        combined, downsample_mode, downsample_window, clip=scaled
    )

    fig, ax = style.new_figure()
    if low is None:
        style.plot_series(ax, combined)
    else:
        style.plot_bands(ax, low, combined)
    if scaled:
        ax.set_ylim(0, PLOT_Y_TOP)
        # Every series is scaled by its own threshold, so one line at 1 is the
        # threshold for all models.
        style.draw_threshold_line(ax, 1.0, f"{threshold_method} threshold")
    if ground_truth is not None:
        style.shade_anomalies(
            ax, _window_anomalies(ground_truth, downsample_mode, downsample_window)
        )
    bounds = _test_segment_bounds(dataset)
    if bounds:
        _label_test_segments(ax, bounds)
        ax.set_xlabel("test segment")
    else:
        ax.set_xlabel("time step")
    ax.set_ylabel(_y_label(threshold_method))
    style.legend_below(ax)
    style.save_png(fig, output_path)


def generate_model_plots(
    dataset,
    selection_metric,
    by_model,
    output_dir,
    threshold_method=cli.THRESHOLD_METHOD,
    downsample_mode=DOWNSAMPLE,
    downsample_window=None,
):
    """Plot the best result per model as prediction error vs. threshold.

    For each model, take its best result (by `selection_metric`) and plot its
    calibration and test prediction errors (``result["_scores"]``, see
    `load_results.load_model_runs`; downsampled to every 10th time step)
    against the POT and oracle thresholds (scaled by the metric's own
    threshold) with ground-truth anomaly regions shaded.
    With `threshold_method` None (no calibration data, so no thresholds) the
    first run of each model is plotted as raw test prediction errors,
    unclipped and without threshold lines.
    Each model is written to ``output_dir`` (typically
    ``reports/<dataset>/plots/``) as a PNG.
    """
    os.makedirs(output_dir, exist_ok=True)
    scaled = threshold_method is not None
    for model, results in by_model.items():
        best = metrics.best_result(results, selection_metric) if scaled else results[0]
        if not best:
            continue
        sc = best.get("_scores")
        if sc is None:
            print(f"No scores for {model} best result; skipping plot.")
            continue

        reference = _thresholds(best) if scaled else {}
        threshold = _plot_threshold(best, threshold_method) if scaled else 1.0
        if not threshold:
            print(f"No usable {threshold_method} threshold for {model}; skipping plot.")
            continue

        # Scale by the threshold of the method the metric names so it maps to 1.
        series = pd.Series(sc["test"]) / threshold

        # Prepend the calibration scores at negative steps.
        n_calib = len(sc["calib"])
        if n_calib:
            series = pd.concat(
                [pd.Series(sc["calib"] / threshold, index=range(-n_calib, 0)), series]
            )

        low, series = _downsample(
            series, downsample_mode, downsample_window, clip=scaled
        )
        series = series.rename("prediction_error")

        fig, ax = style.new_figure()
        if low is None:
            style.plot_series(ax, series)
        else:
            style.plot_bands(ax, low.rename("prediction_error"), series)
        if scaled:
            ax.set_ylim(0, PLOT_Y_TOP)
        # Every method the result carries is drawn for comparison; the one the
        # report is generated for is the red line the series is scaled by.
        for name, value in reference.items():
            color = "tab:red" if name == threshold_method else "grey"
            style.draw_threshold_line(
                ax, value / threshold, f"{name} threshold", color=color
            )
        style.shade_anomalies(ax, pd.Series(sc["labels"]))
        if n_calib:
            style.mark_calibration_end(ax)
        ax.set_xlabel("time step")
        ax.set_ylabel(_y_label(threshold_method))
        ax.set_title(f"{model} — {dataset}")
        style.legend_below(ax)
        out_path = os.path.join(output_dir, f"{model}.png")
        style.save_png(fig, out_path)


def generate_model_grid(output_dir, models, ncols=MODEL_GRID_COLUMNS,
                        cell_width=MODEL_GRID_CELL_WIDTH):
    """Combine the per-model PNGs in `output_dir` into one grid image.

    Each PNG is read, shrunk to `cell_width` pixels wide and pasted into the
    grid one at a time, so only one full-size plot is in memory at once.

    Args:
        output_dir: Folder holding ``<model>.png`` files from
            `generate_model_plots`; the grid is written there as
            ``all_models.png``.
        models: Model names in the order the grid shows them, row by row;
            names without a PNG are skipped.
        ncols: Number of plots per grid row.
        cell_width: Width in pixels of each plot in the grid.
    """
    from PIL import Image

    paths = [os.path.join(output_dir, f"{m}.png") for m in models]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return
    # Opening reads only the header, which is enough to size the grid.
    heights = []
    for p in paths:
        with Image.open(p) as image:
            heights.append(round(image.height * cell_width / image.width))
    ncols = min(ncols, len(paths))
    nrows = math.ceil(len(paths) / ncols)
    row_heights = [max(heights[r * ncols:(r + 1) * ncols]) for r in range(nrows)]
    grid = Image.new("RGB", (cell_width * ncols, sum(row_heights)), "white")
    for i, (p, h) in enumerate(zip(paths, heights)):
        row, col = divmod(i, ncols)
        with Image.open(p) as image:
            cell = image.convert("RGB").resize((cell_width, h), Image.LANCZOS)
        grid.paste(cell, (col * cell_width, sum(row_heights[:row])))
    out_path = os.path.join(output_dir, MODEL_GRID_FILE)
    grid.save(out_path)
    print(f"Plot written to {out_path}")


def _model_order_path(dataset):
    """Where `dataset`'s hand-picked plot-model file lives, next to its report files."""
    return os.path.join("reports", dataset, "model-order.json")


def _read_model_order_file(path):
    """Load a hand-picked model list from `path`, or None when there is no file.

    The file holds a JSON array of model names, e.g. ["TranAD", "LSTM_AE",
    "USAD"]. Anything else raises ValueError: a malformed hand-picked list
    should stop the report rather than silently fall back.
    """
    if not os.path.exists(path):
        return None
    with open(path) as f:
        names = json.load(f)
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path} must contain a JSON array of model names")
    print(f"Using hand-picked plot models from {path}: {', '.join(names)}")
    return names


def plot_model_selection(dataset, by_model):
    """Hand-picked models for `dataset`'s overlay plots, or None to rank as usual.

    Reads ``reports/<dataset>/model-order.json`` (see `_read_model_order_file`).
    When the file exists, the prediction-error overlays show exactly the models it
    names, in its order, instead of the top `n_plot_models` by ranking — and
    nothing else changes: tables and orderings are untouched. A
    name with no results is skipped with a warning, so a typo is visible
    instead of silently thinning the plot. No file means the usual top-`n`
    selection.
    """
    names = _read_model_order_file(_model_order_path(dataset))
    if names is None:
        return None
    kept = []
    for name in names:
        if name in by_model:
            kept.append(name)
        else:
            print(
                f'Warning: model "{name}" in {_model_order_path(dataset)} has no results; skipping.'
            )
    return kept

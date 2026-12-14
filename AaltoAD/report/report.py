"""Generate dataset reports (HTML, PDF, CSV, LaTeX) from sweep results,
selecting each model's run by metric and calculating its metric blocks."""

import os

from AaltoAD import constants
from AaltoAD.report import cli, load_results, loss_curves, metrics, plot, tables
from AaltoAD.thresholds import fit

# Default risk of the POT fit for a run whose hyperparameters set no q.
DEFAULT_POT_Q = 1e-5


def generate_report(args, results_folder="results"):
    """Generate HTML, PDF, CSV, LaTeX and hyperparameter-markdown reports (--report mode).

    `args` is the namespace parsed by `AaltoAD.parser`; `results_folder` is
    where the per-run result JSONs live.

    `args.dataset` is the name of one dataset; files are saved in
    reports/{dataset}/. When no run of the dataset has calibration data, there
    are no thresholds and the report is only the prediction-error plots (see
    `_generate_loss_report`); otherwise runs without calibration data are left
    out. `args.plot_models` is how many models the
    prediction-error overlay shows; the models are the best `args.plot_models`
    by `args.selection_metric` — unless a hand-picked
    ``reports/<dataset>/model-order.json`` exists (a JSON array of model
    names), in which case the overlay shows exactly those models in that
    order, a name with no results skipped with a warning; tables and orderings
    are unaffected by the file (see `plot.plot_model_selection`).

    `args.threshold` names the threshold method every table quotes and every
    plot is scaled by (normalized with `cli.method_name`). `args.selection_metric` is a
    comma-separated list of metric names inside it (see `cli.metric_list`): it
    selects each model's run (see `_select_run`); all metric blocks are then
    calculated for the selected runs only. `args.model_order`, in the same form, orders the
    models in every table and plot. `args.conformal_q` is the false alarm rate
    the conformal threshold targets. `args.smooth_window` is the rolling-mean
    window applied to the prediction errors when they are loaded (see
    `load_results.load_model_runs`). `args.downsample`/`args.downsample_window`
    decide how plotted series are reduced, `args.table_columns` which columns
    the LaTeX summary shows and `args.table_blocks` how many models it sets
    side by side.
    """
    # Picking each model's run and ordering the models are separate choices.
    selection_metric = cli.metric_list(args.selection_metric)
    model_order = cli.metric_list(args.model_order)
    threshold_method = cli.method_name(args.threshold)
    n_plot_models = args.plot_models
    conformal_q = args.conformal_q
    downsample_mode = args.downsample
    downsample_window = args.downsample_window
    table_columns = args.table_columns
    table_blocks = args.table_blocks

    dataset = args.dataset
    by_model = load_results.load_model_runs(
        dataset, results_folder, smooth_window=args.smooth_window
    )
    if not by_model:
        return
    # No calibration data means no thresholds: only the losses are plotted.
    if not any(_has_calibration(r) for runs in by_model.values() for r in runs):
        _generate_loss_report(
            dataset, by_model, n_plot_models, downsample_mode, downsample_window
        )
        return

    selected = {}
    for model, runs in by_model.items():
        best = _select_run(
            dataset, model, runs, selection_metric, threshold_method, conformal_q
        )
        if best is None:
            print(
                f"No run of {model} has test and calibration scores; leaving it out of the report."
            )
            continue
        _fit(dataset, model, best, conformal_q, fit.METHOD_BLOCKS)
        selected[model] = [best]
    if not selected:
        return
    _generate_dataset_report(
        dataset,
        selection_metric,
        selected,
        plot_models=plot.plot_model_selection(dataset, selected),
        n_plot_models=n_plot_models,
        threshold_method=threshold_method,
        model_order=model_order,
        downsample_mode=downsample_mode,
        downsample_window=downsample_window,
        table_columns=table_columns,
        table_blocks=table_blocks,
    )
    # Loss curves show every run of the dataset, not only the selected one.
    loss_curves.generate_loss_curve_plots(
        dataset,
        by_model,
        os.path.join("reports", dataset, "loss_curves"),
        selected=selected,
    )


def _has_calibration(run):
    """True when `run` has loaded scores that include calibration prediction errors."""
    return run.get("_scores") is not None and len(run["_scores"]["calib"]) > 0


def _generate_loss_report(
    dataset, by_model, n_plot_models, downsample_mode, downsample_window
):
    """Write the report of a dataset without calibration data: loss plots only.

    Without calibration data there are no thresholds, so there are no tables
    or metrics: the overlay (``prediction_errors.png``), one plot per model and
    their grid show the raw test prediction errors, with any anomaly labels
    shaded. Each model's first run with scores is used (a warning names the
    model when it has several); a hand-picked ``model-order.json`` still
    selects and orders the overlay's models, otherwise every model is shown.
    """
    selected = {}
    for model in sorted(by_model):
        runs = sorted(
            (r for r in by_model[model] if r.get("_scores") is not None),
            key=lambda r: r["_source_path"],
        )
        if not runs:
            print(f"No run of {model} has test scores; leaving it out of the report.")
            continue
        if len(runs) > 1:
            print(
                f"Warning: {model} has {len(runs)} runs; plotting only "
                f"{os.path.basename(runs[0]['_source_path'])}."
            )
        selected[model] = runs[:1]
    if not selected:
        return
    dataset_dir = os.path.join("reports", dataset)
    plots_dir = os.path.join(dataset_dir, "plots")
    os.makedirs(dataset_dir, exist_ok=True)
    plot.generate_prediction_error_plot(
        dataset,
        None,
        selected,
        os.path.join(dataset_dir, "prediction_errors.png"),
        models=plot.plot_model_selection(dataset, selected),
        n_models=n_plot_models,
        threshold_method=None,
        downsample_mode=downsample_mode,
        downsample_window=downsample_window,
    )
    plot.generate_model_plots(
        dataset,
        None,
        selected,
        plots_dir,
        threshold_method=None,
        downsample_mode=downsample_mode,
        downsample_window=downsample_window,
    )
    plot.generate_model_grid(plots_dir, list(selected))


def _fit(dataset, model, run, conformal_q, methods):
    """Calculate the `methods` blocks of `run` from its ``_scores`` and attach them."""
    constants.initialize(dataset, model)
    sc = run["_scores"]
    q = run.get("applied_hyperparameters", {}).get("q", DEFAULT_POT_Q)
    run.update(
        fit.fit_blocks(
            sc["calib"], sc["test"], sc["labels"], q, constants.level, conformal_q, methods
        )
    )


def _select_run(dataset, model, runs, selection_metric, threshold_method, conformal_q):
    """Return the best of `model`'s `runs` by `selection_metric`, or None.

    Only runs with scores (``_scores``) that include calibration scores are
    candidates. A selection metric
    made of top-level values such as ``calibration_loss`` needs no
    thresholds; otherwise the `threshold_method` block is calculated for
    every candidate before ranking. The scores of the other runs are dropped
    (``_scores`` set to None), since nothing after the selection uses them.
    """
    candidates = [r for r in runs if _has_calibration(r)]
    if not candidates:
        return None
    if not all(name in metrics.TOP_LEVEL_METRICS for name in selection_metric):
        for run in candidates:
            _fit(dataset, model, run, conformal_q, (threshold_method,))
    best = metrics.best_result(candidates, selection_metric, threshold_method)
    for run in candidates:
        if run is not best:
            run["_scores"] = None
    return best


def _order_models(
    by_model, selection_metric, threshold_method=cli.THRESHOLD_METHOD, model_order=None
):
    """Model names in the report's display order, best first.

    `selection_metric` selects each model's best run (its hyperparameters); the ranking
    across models reads `model_order` from the `threshold_method` block, falling
    back to `selection_metric` when `model_order` is None (see `metrics.rank_key`).
    Every table and plot in a report uses this one order.
    """
    model_order = cli.metric_list(selection_metric if model_order is None else model_order)
    return sorted(
        by_model,
        key=lambda m: metrics.rank_key(
            metrics.best_result(by_model[m], selection_metric, threshold_method),
            model_order,
            threshold_method,
        ),
    )


def _order_rank(
    by_model, selection_metric, threshold_method=cli.THRESHOLD_METHOD, model_order=None
):
    """``{model: position}`` in the display order, for sorting already-built table rows."""
    return {
        m: i
        for i, m in enumerate(
            _order_models(by_model, selection_metric, threshold_method, model_order)
        )
    }


def _top_models(
    by_model,
    selection_metric,
    n=plot.DEFAULT_PLOT_MODELS,
    threshold_method=cli.THRESHOLD_METHOD,
    model_order=None,
):
    """Names of the `n` models a plot should show, in `_order_models` order."""
    return _order_models(by_model, selection_metric, threshold_method, model_order)[:n]


def _generate_dataset_report(
    dataset,
    selection_metric,
    by_model,
    plot_models=None,
    n_plot_models=plot.DEFAULT_PLOT_MODELS,
    threshold_method=cli.THRESHOLD_METHOD,
    model_order=None,
    downsample_mode=plot.DOWNSAMPLE,
    downsample_window=None,
    table_columns=cli.TABLE_COLUMNS,
    table_blocks=cli.TABLE_BLOCKS,
):
    """Write all report files for one dataset from its (pre-selected) results.

    `plot_models` fixes the models shown in the overlay plot (see
    `plot.generate_prediction_error_plot`).
    """
    # Determine unlabeled flag: True when at least one result has a pot confusion
    # matrix AND all results that have one satisfy metrics.is_unlabeled.
    results_with_pot = [
        r
        for results in by_model.values()
        for r in results
        if isinstance(r.get("pot"), dict) and r["pot"].get("TP") is not None
    ]
    unlabeled = bool(results_with_pot) and all(
        metrics.is_unlabeled(r) for r in results_with_pot
    )

    dataset_dir = os.path.join("reports", dataset)

    os.makedirs(dataset_dir, exist_ok=True)
    html_path = os.path.join(dataset_dir, f"report.html")
    pdf_path = os.path.join(dataset_dir, f"report.pdf")
    csv_path = os.path.join(dataset_dir, f"summary.csv")
    hp_path = os.path.join(dataset_dir, f"hyperparams.md")
    tex_path = os.path.join(dataset_dir, f"summary.tex")
    plot_path = os.path.join(dataset_dir, f"prediction_errors.png")
    plots_dir = os.path.join(dataset_dir, "plots")

    # One model order for every table and plot of this dataset. Unlabeled runs
    # have no detections to rank, so they keep their own metric sort.
    order = (
        None
        if unlabeled
        else _order_rank(by_model, selection_metric, threshold_method, model_order)
    )

    tables.generate_html(
        dataset, selection_metric, by_model, html_path, unlabeled=unlabeled, order=order
    )
    tables.generate_pdf(
        dataset, selection_metric, by_model, pdf_path, unlabeled=unlabeled, order=order
    )
    tables.generate_csv(
        dataset,
        selection_metric,
        by_model,
        csv_path,
        unlabeled=unlabeled,
        order=order,
        threshold_method=threshold_method,
    )
    tables.generate_hp_markdown(dataset, selection_metric, by_model, hp_path, order=order)
    tables.generate_latex(
        dataset,
        selection_metric,
        by_model,
        tex_path,
        unlabeled=unlabeled,
        threshold_method=threshold_method,
        order=order,
        columns=table_columns,
        blocks=table_blocks,
    )
    plot.generate_prediction_error_plot(
        dataset,
        selection_metric,
        by_model,
        plot_path,
        models=plot_models,
        n_models=n_plot_models,
        threshold_method=threshold_method,
        model_order=model_order,
        downsample_mode=downsample_mode,
        downsample_window=downsample_window,
    )
    plot.generate_model_plots(
        dataset,
        selection_metric,
        by_model,
        plots_dir,
        threshold_method=threshold_method,
        downsample_mode=downsample_mode,
        downsample_window=downsample_window,
    )
    # The grid follows the metric order that picks the overlay's top models.
    grid_order = _order_models(by_model, selection_metric, threshold_method, model_order)
    plot.generate_model_grid(plots_dir, grid_order)

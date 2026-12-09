import json
import math
import os

import numpy as np
import pytest

import AaltoAD.constants
import AaltoAD.pot as pot
import AaltoAD.report.report as report
from AaltoAD.metrics import common_metrics
from AaltoAD.report import load_results
from AaltoAD.thresholds import conformal
from AaltoAD.thresholds import oracle as oracle_mod
from AaltoAD.thresholds import pot_fit
from AaltoAD.thresholds import fit as fit_mod



@pytest.fixture(autouse=True)
def initialize_constants():
    AaltoAD.constants.initialize(dataset='synthetic', model='TranAD')
    yield


class DummySPOT:
    """Same DummySPOT pattern used in tests/test_pot.py."""

    def __init__(self, q):
        self.q = q

    def fit(self, init_score_, score_):
        self.init = init_score_
        self.score = score_

    def initialize(self, level=None, min_extrema=False, verbose=False):
        self.level = level
        self.extreme_quantile = 0.6


# ---------------------------------------------------------------------------
# 1. fit_pot_threshold / common_metrics reproduce pot.pot_eval
# ---------------------------------------------------------------------------

def test_fit_pot_threshold_and_pot_metrics_match_pot_eval(monkeypatch):
    init_score = np.array([0.1, 0.2, 0.05])
    score = np.array([0.2, 0.6, 0.1])
    label = np.array([0, 1, 0])

    monkeypatch.setattr(pot_fit, "SPOT", DummySPOT)

    expected, expected_preds = pot.pot_eval(init_score, score, label, expand_segments=False)
    expected_exp, expected_preds_exp = pot.pot_eval(init_score, score, label, expand_segments=True)

    threshold = pot_fit.fit_pot_threshold(init_score, score, q=1e-5, level=AaltoAD.constants.level)
    got = common_metrics(score, label, threshold, expand_segments=False)
    got_exp = common_metrics(score, label, threshold, expand_segments=True)

    assert threshold == pytest.approx(0.6)
    for k in expected:
        if k == 'P_latency' and expected[k] is None:
            assert got[k] is None
            continue
        assert got[k] == pytest.approx(expected[k], nan_ok=True)
    for k in expected_exp:
        if k == 'P_latency' and expected_exp[k] is None:
            assert got_exp[k] is None
            continue
        assert got_exp[k] == pytest.approx(expected_exp[k], nan_ok=True)


def test_fit_pot_threshold_nan_input_gives_nan():
    init_score = np.array([0.1, np.nan, 0.05])
    score = np.array([0.2, 0.6, 0.1])
    threshold = pot_fit.fit_pot_threshold(init_score, score, q=1e-5, level=AaltoAD.constants.level)
    assert np.isnan(threshold)


def test_pot_metrics_nan_threshold_gives_all_nan_dict():
    score = np.array([0.2, 0.6, 0.1])
    label = np.array([0, 1, 0])
    result = common_metrics(score, label, float('nan'), expand_segments=False)
    for k in ('F1', 'precision', 'recall', 'FPR', 'TP', 'TN', 'FP', 'FN', 'ROC/AUC', 'threshold'):
        assert np.isnan(result[k])
    assert result['P_latency'] is None


# ---------------------------------------------------------------------------
# 2. oracle_threshold equals a brute-force sweep
# ---------------------------------------------------------------------------

def _brute_force_threshold(scores, labels, expand_segments):
    """Sweep all unique scores and return the best (F1, threshold), ties to the higher threshold."""
    best_f1 = -1.0
    best_thr = None
    for thr in np.unique(scores):
        m = common_metrics(scores, labels, thr, expand_segments=expand_segments)
        denom = 2 * m['TP'] + m['FP'] + m['FN']
        f1 = 0.0 if denom == 0 else 2 * m['TP'] / denom
        if f1 > best_f1 or (f1 == best_f1 and thr > best_thr):
            best_f1 = f1
            best_thr = thr
    return best_f1, best_thr


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("expand_segments", [False, True])
def test_oracle_threshold_matches_brute_force_sweep(expand_segments, seed, synthetic_series):
    scores, labels = synthetic_series(seed)

    expected_f1, expected_thr = _brute_force_threshold(scores, labels, expand_segments)
    got_thr = oracle_mod.oracle_threshold(scores, labels, expand_segments=expand_segments)

    m = common_metrics(scores, labels, got_thr, expand_segments=expand_segments)
    denom = 2 * m['TP'] + m['FP'] + m['FN']
    got_f1 = 0.0 if denom == 0 else 2 * m['TP'] / denom
    assert got_f1 == pytest.approx(expected_f1)
    # tie rule: the returned threshold is the highest among those tied for best F1
    assert got_thr == pytest.approx(expected_thr)


# ---------------------------------------------------------------------------
# 3. fit.fit_blocks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["pot", "oracle", "conformal"])
def test_fit_blocks_fits_each_threshold_on_the_right_data(monkeypatch, method, synthetic_series):
    """POT and conformal are fitted on the calibration scores, oracle on the test labels."""
    monkeypatch.setattr(pot_fit, "SPOT", DummySPOT)
    scores, labels = synthetic_series(1)
    calib = np.random.default_rng(101).random(30)

    blocks = fit_mod.fit_blocks(
        calib, scores, labels, 1e-5, AaltoAD.constants.level, AaltoAD.constants.CONFORMAL_Q
    )

    expected_threshold = {
        "pot": 0.6,  # DummySPOT's constant extreme quantile
        "conformal": conformal.conformal_threshold(calib, AaltoAD.constants.CONFORMAL_Q),
        "oracle": oracle_mod.oracle_threshold(scores, labels, expand_segments=False),
    }[method]
    assert blocks[method]["threshold"] == pytest.approx(expected_threshold)
    assert set(blocks) == set(fit_mod.METHOD_BLOCKS)


def test_fit_blocks_fits_only_the_requested_thresholds(monkeypatch, synthetic_series):
    def fail(*args, **kwargs):
        raise AssertionError("threshold fitted although its block was not requested")

    monkeypatch.setattr(pot_fit, "fit_pot_threshold", fail)
    monkeypatch.setattr(oracle_mod, "oracle_threshold", fail)
    scores, labels = synthetic_series(2)

    blocks = fit_mod.fit_blocks(
        np.random.default_rng(0).random(30), scores, labels, 1e-5, 0.98, 0.01,
        methods=("conformal",),
    )

    assert set(blocks) == {"conformal"}


# ---------------------------------------------------------------------------
# 4. load_results.load_model_runs
# ---------------------------------------------------------------------------

def test_load_model_runs_attaches_scores_and_drops_file_blocks(tmp_path, synthetic_dataset):
    _, scores, labels, calib = synthetic_dataset("ds_a", seed=1)
    path = tmp_path / "ds_a" / "M_exp1.0_results.json"
    data = json.loads(path.read_text())
    data["pot"] = {"threshold": 42.0, "F1": 0.123}
    path.write_text(json.dumps(data))

    run = load_results.load_model_runs("ds_a", results_folder=str(tmp_path))["M"][0]

    assert not any(name in run for name in fit_mod.METHOD_BLOCKS)
    assert run["_scores"]["test"] == pytest.approx(scores)
    assert run["_scores"]["labels"] == pytest.approx(labels)
    assert run["_scores"]["calib"] == pytest.approx(calib)
    assert run["_scores"]["timestamps"].tolist() == list(range(len(scores)))


def test_load_model_runs_keeps_a_run_without_scores(tmp_path, synthetic_dataset):
    synthetic_dataset("ds_a", seed=1)
    os.remove(str(tmp_path / "ds_a" / "M_exp1.0_calib_scores.csv"))

    runs = load_results.load_model_runs("ds_a", results_folder=str(tmp_path))["M"]

    assert len(runs) == 1 and runs[0]["_scores"] is None


@pytest.mark.parametrize("window", [2, 3, 4])
def test_load_model_runs_smooths_errors_and_labels(tmp_path, synthetic_dataset, window):
    _, scores, labels, calib = synthetic_dataset("ds_a", seed=1)
    scores, labels, calib = map(np.asarray, (scores, labels, calib))

    sc = load_results.load_model_runs(
        "ds_a", results_folder=str(tmp_path), smooth_window=window
    )["M"][0]["_scores"]

    # Smoothed step i averages steps i .. i+w-1, centred on step i+(w-1)//2 ...
    start, n = (window - 1) // 2, len(scores) - window + 1
    expected = [scores[i:i + window].mean() for i in range(n)]
    assert sc["test"] == pytest.approx(expected)
    assert sc["calib"] == pytest.approx(
        [calib[i:i + window].mean() for i in range(len(calib) - window + 1)]
    )
    # ... is anomalous when any step in its window is, and keeps the timestamp
    # of the window's centre step.
    assert sc["labels"] == pytest.approx([labels[i:i + window].max() for i in range(n)])
    assert sc["timestamps"].tolist() == list(range(start, start + n))


def test_load_model_runs_drops_scores_shorter_than_the_window(tmp_path, synthetic_dataset, capsys):
    _, scores, _, _ = synthetic_dataset("ds_a", seed=1)

    run = load_results.load_model_runs(
        "ds_a", results_folder=str(tmp_path), smooth_window=len(scores) + 1
    )["M"][0]

    assert run["_scores"] is None
    assert capsys.readouterr().out.count("Warning: some M runs") == 1


def test_load_model_runs_reports_a_dataset_without_results(tmp_path, capsys):
    assert load_results.load_model_runs("missing", results_folder=str(tmp_path)) == {}
    assert "No results found" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 5. report._select_run: thresholds are fitted only where the choice needs them
# ---------------------------------------------------------------------------

def _two_runs(tmp_path, synthetic_dataset):
    """Load two runs of model M with calibration losses 0.5 and 0.1."""
    for suffix, seed, loss in (("M_exp1.0", 1, 0.5), ("M_exp2.0", 2, 0.1)):
        synthetic_dataset("ds_a", seed=seed, hp_suffix=suffix)
        path = tmp_path / "ds_a" / f"{suffix}_results.json"
        data = json.loads(path.read_text())
        data["calibration_loss"] = loss
        path.write_text(json.dumps(data))
    return load_results.load_model_runs("ds_a", results_folder=str(tmp_path))["M"]


def _count_fits(monkeypatch):
    """Record the `methods` of every `fit.fit_blocks` call."""
    calls = []
    real = fit_mod.fit_blocks

    def counting(*args, **kwargs):
        calls.append(kwargs.get("methods", args[6] if len(args) > 6 else None))
        return real(*args, **kwargs)

    monkeypatch.setattr(fit_mod, "fit_blocks", counting)
    return calls


def test_select_run_by_calibration_loss_fits_no_threshold(tmp_path, monkeypatch, synthetic_dataset):
    runs = _two_runs(tmp_path, synthetic_dataset)
    calls = _count_fits(monkeypatch)

    best = report._select_run("ds_a", "M", runs, ("calibration_loss",), "conformal", 0.01)

    assert best["calibration_loss"] == 0.1
    assert calls == []
    # Only the chosen run keeps its scores.
    assert [r["_scores"] is not None for r in runs].count(True) == 1
    assert best["_scores"] is not None


def test_select_run_by_a_threshold_metric_fits_only_that_method(tmp_path, monkeypatch, synthetic_dataset):
    runs = _two_runs(tmp_path, synthetic_dataset)
    calls = _count_fits(monkeypatch)

    best = report._select_run("ds_a", "M", runs, ("F1",), "conformal", 0.01)

    assert best is not None
    assert calls == [("conformal",), ("conformal",)]
    assert all(set(fit_mod.METHOD_BLOCKS) & set(r) == {"conformal"} for r in runs)


def test_select_run_skips_runs_without_scores(tmp_path, synthetic_dataset):
    runs = _two_runs(tmp_path, synthetic_dataset)
    best_by_loss = min(runs, key=lambda r: r["calibration_loss"])
    best_by_loss["_scores"] = None

    best = report._select_run("ds_a", "M", runs, ("calibration_loss",), "conformal", 0.01)

    assert best is not best_by_loss and best["calibration_loss"] == 0.5
    for r in runs:
        r["_scores"] = None
    assert report._select_run("ds_a", "M", runs, ("calibration_loss",), "conformal", 0.01) is None


# ---------------------------------------------------------------------------
# 6. thresholds.conformal
# ---------------------------------------------------------------------------


def test_conformal_threshold_leaves_at_most_q_of_calibration_above():
    calib = np.arange(1, 1001, dtype=float)  # 1..1000
    for q in (0.05, 0.01, 0.001):
        threshold = conformal.conformal_threshold(calib, q)
        above = float(np.mean(calib > threshold))
        assert above <= q


def test_conformal_threshold_uses_the_conformal_rank():
    calib = np.arange(1, 101, dtype=float)  # n = 100
    # rank = ceil((100 + 1) * 0.95) = 96, so the 96th smallest score.
    assert conformal.conformal_threshold(calib, 0.05) == 96.0


def test_conformal_threshold_caps_at_the_largest_calibration_score():
    calib = np.arange(1, 11, dtype=float)
    # q below 1/(n+1) cannot be guaranteed; the largest score is the most
    # conservative threshold the calibration set offers.
    assert conformal.conformal_threshold(calib, 1e-9) == 10.0


def test_conformal_threshold_ignores_nans_and_reports_an_empty_sample():
    calib = np.array([1.0, np.nan, 2.0, 3.0])
    # The NaN leaves n = 3, so rank = ceil(4 * 0.5) = 2: the 2nd smallest score.
    assert conformal.conformal_threshold(calib, 0.5) == 2.0
    assert math.isnan(conformal.conformal_threshold(np.array([np.nan]), 0.1))


def test_conformal_metrics_scores_above_the_threshold():
    scores = np.array([0.0, 2.0, 0.0, 2.0])
    labels = np.array([0, 1, 0, 1])
    block = conformal.conformal_metrics(scores, labels, 1.0, False)
    assert block["TP"] == 2 and block["FP"] == 0
    # calc_point2point adds a small epsilon to keep its divisions finite.
    assert block["F1"] == pytest.approx(1.0, abs=1e-4)
    assert block["threshold"] == 1.0

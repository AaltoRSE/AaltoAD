"""Tests for the One-Class SVM model and the fit-once (optimizer-less) path."""

import numpy as np
import torch

from AaltoAD import run_experiment
from AaltoAD.models import SVM


def _normal_rows(n, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).normal(0.5, 0.05, (n, 3)))


def _fitted(rows):
    model = SVM(3, nu=0.05).double()
    model.train_step(0, rows, 3)
    return model


def test_outlier_scores_higher_and_scores_are_not_negative():
    model = _fitted(_normal_rows(200))
    data = torch.cat([_normal_rows(5, seed=1), torch.full((1, 3), 3.0, dtype=torch.float64)])
    loss, prediction = model.eval_step(data, 3)
    assert loss.shape == (6, 3) and prediction.shape == (6, 3)
    assert (loss >= 0).all()
    assert loss[-1, 0] > loss[:-1, 0].max()


def test_fitted_svm_survives_a_checkpoint_round_trip(tmp_path):
    model = _fitted(_normal_rows(100))
    model.save_checkpoint(tmp_path / "model.ckpt", 0, [])
    restored = SVM(3, nu=0.05).double()
    restored.load_checkpoint(tmp_path / "model.ckpt")
    data = _normal_rows(10, seed=3)
    assert np.allclose(
        restored.eval_step(data, 3)[0],
        model.eval_step(data, 3)[0],
    )


def test_load_model_gives_the_svm_no_optimizer_or_scheduler(tmp_path):
    model, *_ = run_experiment.load_model(
        "SVM", 3, "synthetic", hyperparams_str='{"nu": 0.1, "gamma": 0.5}',
        retrain=True, root_path=str(tmp_path) + "/",
    )
    assert model.nu == 0.1 and model.gamma == 0.5
    assert model.optimizer is None and model.scheduler is None


def test_save_and_load_model_without_optimizer(tmp_path):
    root = str(tmp_path) + "/"
    model = _fitted(_normal_rows(100))
    run_experiment.save_model(model, 0, [(1.0, None)], "SVM", "synthetic",
                              root_path=root)
    loaded, epoch, accuracy_list, *_ = run_experiment.load_model(
        "SVM", 3, "synthetic", root_path=root
    )
    assert loaded.optimizer is None and epoch == 0 and accuracy_list == [(1.0, None)]
    data = _normal_rows(10, seed=3)
    assert np.allclose(loaded(data), model(data))

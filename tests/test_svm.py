"""Tests for the One-Class SVM model."""

import io

import numpy as np
import torch

from AaltoAD import run_experiment
from AaltoAD.models import SVM


def _normal_rows(n, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).normal(0.5, 0.05, (n, 3)))


def _fitted(segments):
    model = SVM(3, nu=0.05).double()
    optimizer = torch.optim.AdamW(model.parameters())
    for segment in segments:
        model.train_step(0, segment, optimizer, None, 3)
    return model, optimizer


def test_outlier_scores_higher_and_scores_are_not_negative():
    model, optimizer = _fitted([_normal_rows(200)])
    data = torch.cat([_normal_rows(5, seed=1), torch.full((1, 3), 3.0, dtype=torch.float64)])
    loss, prediction = model.eval_step(0, data, optimizer, None, 3)
    assert loss.shape == (6, 3) and prediction.shape == (6, 3)
    assert (loss >= 0).all()
    assert loss[-1, 0] > loss[:-1, 0].max()


def test_fit_uses_every_train_segment_of_the_first_epoch():
    first, second = _normal_rows(100), _normal_rows(100, seed=2) + 2.0
    model, optimizer = _fitted([first, second])
    assert model.svm.n_features_in_ == 3
    assert model.svm.fit_status_ == 0
    # Both segments were in the fit, so neither looks like an outlier.
    loss, _ = model.eval_step(0, torch.cat([first[:3], second[:3]]), optimizer, None, 3)
    far, _ = model.eval_step(0, torch.full((1, 3), 10.0, dtype=torch.float64), optimizer, None, 3)
    assert loss[:, 0].max() < far[0, 0]
    # A later epoch does not refit.
    svm = model.svm
    model.train_step(1, first, optimizer, None, 3)
    assert model.svm is svm


def test_fitted_svm_survives_a_checkpoint_round_trip():
    model, optimizer = _fitted([_normal_rows(100)])
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = SVM(3, nu=0.05).double()
    restored.load_state_dict(torch.load(buffer, weights_only=False))
    data = _normal_rows(10, seed=3)
    assert np.allclose(
        restored.eval_step(0, data, optimizer, None, 3)[0],
        model.eval_step(0, data, optimizer, None, 3)[0],
    )


def test_load_model_creates_the_svm_with_its_hyperparameters(tmp_path):
    model, optimizer, *_ = run_experiment.load_model(
        "SVM", 3, "synthetic", hyperparams_str='{"nu": 0.1, "gamma": 0.5}',
        retrain=True, root_path=str(tmp_path) + "/",
    )
    assert model.nu == 0.1 and model.gamma == 0.5

"""One-Class SVM anomaly detector.

An RBF One-Class SVM is fitted to the training rows; a row's anomaly score is
how far it lies outside the learned region of normal data. There is nothing to
predict and no gradient training: the torch model only wraps the scikit-learn
estimator so it runs in the same training, checkpoint and evaluation pipeline
as the other models.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import OneClassSVM
from tqdm import tqdm

from .base import BaseModel


class SVM(BaseModel):
    """One-Class SVM over single rows (no windowing).

    The anomaly score of a row x is ``sum(dual_coef) - score_samples(x)``: it
    orders rows like the SVM's negated decision function, but is never
    negative, as the report's thresholds and plots expect. The SVM's own
    boundary lies at ``sum(dual_coef) - offset``.

    Args:
        feats: Number of features.
        nu: Upper bound on the fraction of training rows outside the boundary
            (scikit-learn's ``nu``).
        gamma: RBF kernel width: "scale", "auto" or a float.
        learning_rate: Unused; accepted so the shared optimizer can be built.
        epochs: Training epochs; the SVM is fitted in the first one only.
        weight_decay: Unused, as `learning_rate`.
    """

    def __init__(self, feats, nu=0.01, gamma="scale", learning_rate=0.002, epochs=1,
                 weight_decay=1e-5):
        super().__init__(
            feats, learning_rate=learning_rate, epochs=epochs, weight_decay=weight_decay
        )
        self.name = "SVM"
        self.nu = nu
        self.gamma = gamma
        self.svm = None
        # The pipeline builds an optimizer over the parameters, which fails on
        # an empty list; this one is never used.
        self._unused = nn.Parameter(torch.zeros(1))
        self._fit_epoch = None
        self._fit_rows = []

    def forward(self, x):
        """Anomaly score of every row of `x`, shape (rows,)."""
        rows = x.detach().cpu().numpy()
        return torch.from_numpy(self.svm.dual_coef_.sum() - self.svm.score_samples(rows))

    def train_step(self, epoch, data, optimizer, scheduler, feats):
        """Fit the SVM on every train segment seen so far in the first epoch.

        The pipeline calls this once per train segment, so each call refits on
        all segments of the epoch collected so far; later epochs only score.

        Returns:
            The mean anomaly score of `data` and the (unused) learning rate.
        """
        if self.svm is None or epoch == self._fit_epoch:
            if epoch != self._fit_epoch:
                self._fit_epoch, self._fit_rows = epoch, []
            self._fit_rows.append(data.detach().cpu().numpy())
            self.svm = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma)
            self.svm.fit(np.concatenate(self._fit_rows))
            if self.svm.fit_status_ != 0:
                raise ValueError("The One-Class SVM fit did not converge")
        loss = float(self(data).mean())
        tqdm.write(f"Epoch {epoch},\tmean anomaly score = {loss}")
        return loss, optimizer.param_groups[0]["lr"]

    def eval_step(self, epoch, data, optimizer, scheduler, feats):
        """Score `data`; the row score is repeated for every feature.

        Returns:
            ``(loss, prediction)``, both of shape (rows, features): the
            anomaly score in every column, and `data` itself as the
            prediction, since the SVM predicts nothing.
        """
        scores = self(data).numpy()
        loss = np.repeat(scores[:, None], data.shape[1], axis=1)
        return loss, data.detach().cpu().numpy()

    def get_extra_state(self):
        """The fitted scikit-learn SVM, saved with the checkpoint's state_dict."""
        return {"svm": self.svm}

    def set_extra_state(self, state):
        """Restore the fitted SVM from a checkpoint's state_dict."""
        self.svm = state["svm"]

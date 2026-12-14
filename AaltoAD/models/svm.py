"""One-Class SVM anomaly detector.

An RBF One-Class SVM is fitted once to the training rows; a row's anomaly
score is how far it lies outside the learned region of normal data. There is
nothing to predict and no gradient training: the torch model only wraps the
scikit-learn estimator so it runs in the same checkpoint and evaluation
pipeline as the other models.
"""

import numpy as np
import torch
from sklearn.svm import OneClassSVM

from .base import BaseModel


class SVM(BaseModel):
    """One-Class SVM over single rows (no windowing), fitted once (no optimizer).

    The anomaly score of a row x is ``sum(dual_coef) - score_samples(x)``: it
    orders rows like the SVM's negated decision function, but is never
    negative, as the report's thresholds and plots expect. The SVM's own
    boundary lies at ``sum(dual_coef) - offset``.

    Args:
        feats: Number of features.
        nu: Upper bound on the fraction of training rows outside the boundary
            (scikit-learn's ``nu``).
        gamma: RBF kernel width: "scale", "auto" or a float.
    """

    optimizer_cls = None

    def __init__(self, feats, nu=0.01, gamma="scale"):
        super().__init__(feats)
        self.name = "SVM"
        self.nu = nu
        self.gamma = gamma
        self.svm = None
        self.build_optimizer()

    def forward(self, x):
        """Anomaly score of every row of `x`, shape (rows,)."""
        rows = x.detach().cpu().numpy()
        return torch.from_numpy(self.svm.dual_coef_.sum() - self.svm.score_samples(rows))

    def train_step(self, epoch, data, feats):
        """Fit the SVM to `data`, all train rows.

        Returns:
            The mean anomaly score of `data`.

        Raises:
            ValueError: If the fit does not converge.
        """
        self.svm = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma)
        self.svm.fit(data.detach().cpu().numpy())
        if self.svm.fit_status_ != 0:
            raise ValueError("The One-Class SVM fit did not converge")
        loss = float(self(data).mean())
        return loss

    def eval_step(self, data, feats):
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

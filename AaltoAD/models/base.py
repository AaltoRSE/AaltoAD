"""Base class of the anomaly detection models."""

import numpy as np
import torch
import torch.nn as nn


class BaseModel(nn.Module):
    """Base of every model: hyperparameters shared by the trained models and no-op steps.

    A model holds its own optimizer and learning-rate scheduler. Each
    subclass calls ``super().__init__``, creates its layers and then calls
    `build_optimizer`, which builds `optimizer_cls` over the parameters. A
    model whose `optimizer_cls` is None (e.g. `SVM`) is fitted once: its
    `optimizer` and `scheduler` stay None, and `train_step` is called a single
    time with all train segments concatenated instead of for `epochs` epochs.
    """

    optimizer_cls = torch.optim.AdamW

    def __init__(self, feats, learning_rate=0.002, epochs=5, weight_decay=1e-5):
        super(BaseModel, self).__init__()
        self.name = "BaseModel"
        self.lr = learning_rate
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.n_feats = feats
        self.optimizer = None
        self.scheduler = None

    def build_optimizer(self):
        """Create `optimizer` and `scheduler` for the model's current parameters.

        Called at the end of each subclass's ``__init__``, after its layers
        exist. The scheduler scales the learning rate by 0.9 every 5 epochs.
        Does nothing when `optimizer_cls` is None.
        """
        if self.optimizer_cls is None:
            return
        self.optimizer = self.optimizer_cls(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 5, 0.9)

    def save_checkpoint(self, path, epoch, accuracy_list):
        """Write the model, optimizer and scheduler states to a checkpoint file.

        The optimizer and scheduler states are saved as None for a model that
        is fitted once (no optimizer).

        Args:
            path: File to write, e.g. ``model.ckpt``.
            epoch: Last trained epoch.
            accuracy_list: ``(loss, learning_rate)`` of every trained epoch.
        """
        optimizer_state = scheduler_state = None
        if self.optimizer is not None:
            optimizer_state = self.optimizer.state_dict()
            scheduler_state = self.scheduler.state_dict()
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": optimizer_state,
                "scheduler_state_dict": scheduler_state,
                "accuracy_list": accuracy_list,
            },
            path,
        )

    def load_checkpoint(self, path):
        """Restore the model, optimizer and scheduler states from a checkpoint file.

        Args:
            path: A ``model.ckpt`` written by `run_experiment.save_model`.

        Returns:
            The checkpoint dict, which also holds ``epoch`` and ``accuracy_list``.
        """
        try:
            checkpoint = torch.load(path, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path)
        self.load_state_dict(checkpoint["model_state_dict"])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        return checkpoint

    def forward(self, x):
        return x

    def train_step(self, epoch, data, feats):
        return 0.0

    def eval_step(self, data, feats):
        return np.zeros_like(data), np.zeros_like(data)

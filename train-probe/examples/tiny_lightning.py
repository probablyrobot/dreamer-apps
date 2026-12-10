#!/usr/bin/env python3
"""A minute of Lightning training from scratch, to try the training apps.

    train-wrap python tiny_lightning.py

Needs torch and lightning. A small network learns a noisy curve.
"""

import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset


class Curve(L.LightningModule):
    def __init__(self, hidden=64, lr=3e-3):
        super().__init__()
        self.save_hyperparameters()
        self.net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.Tanh(), torch.nn.Linear(hidden, 1))

    def training_step(self, batch, _):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.net(x), y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        self.log("val_loss", torch.nn.functional.mse_loss(self.net(x), y))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


def data(n):
    x = torch.rand(n, 1) * 6 - 3
    return TensorDataset(x, torch.sin(2 * x) + 0.05 * torch.randn(n, 1))


if __name__ == "__main__":
    torch.manual_seed(0)
    trainer = L.Trainer(max_epochs=30, log_every_n_steps=10, enable_checkpointing=False, logger=False,
                        enable_progress_bar=True)
    trainer.fit(Curve(), DataLoader(data(8000), batch_size=64, shuffle=True), DataLoader(data(500), batch_size=250))

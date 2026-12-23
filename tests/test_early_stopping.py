from types import SimpleNamespace

import pytest
import torch
from torch import nn

from low_dim_exp.abmil.model import ABMIL
from low_dim_exp.abmil.train import fit
from low_dim_exp.cli.config import RunConfig


def make_bags(n=4, patches=5, dim=4):
    """Tiny fake slides, both classes present (AUC needs that)."""
    return [SimpleNamespace(features=torch.randn(patches, dim), label=i % 2, slide_id=f"s{i}")
            for i in range(n)]


def fit_with_losses(monkeypatch, losses, epochs, patience):
    """Run fit, but make the validation loss follow `losses`, one value per epoch."""
    scripted = iter(losses)
    monkeypatch.setattr("low_dim_exp.abmil.train.mean_loss", lambda probs, labels: next(scripted))
    model = ABMIL(in_dim=4, attn_dim=3, num_classes=2)
    bags = make_bags()
    return fit(model, bags, bags, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters()),
               epochs=epochs, num_classes=2, patience=patience)


def test_stops_after_patience_epochs_without_improvement(monkeypatch):
    # best at epoch 1, then 3 epochs without a lower loss -> stop after epoch 4
    history = fit_with_losses(monkeypatch, [1.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], epochs=7, patience=3)
    assert [row["epoch"] for row in history] == [0, 1, 2, 3, 4]
    assert [row["is_best"] for row in history] == [0, 1, 0, 0, 0]


def test_an_improvement_resets_the_count(monkeypatch):
    # 2 bad epochs, then a new low at epoch 3 resets the count, so it runs to the end
    history = fit_with_losses(monkeypatch, [1.0, 1.1, 1.2, 0.9, 1.0, 1.1], epochs=6, patience=3)
    assert len(history) == 6
    assert history[3]["is_best"] == 1


def test_an_equal_loss_is_not_an_improvement(monkeypatch):
    # min_delta = 0: only a strictly lower loss counts
    history = fit_with_losses(monkeypatch, [0.5, 0.5, 0.5, 0.4], epochs=4, patience=2)
    assert len(history) == 3


def test_patience_zero_trains_every_epoch(monkeypatch):
    history = fit_with_losses(monkeypatch, [0.5, 0.6, 0.7, 0.8, 0.9], epochs=5, patience=0)
    assert len(history) == 5


def test_config_rejects_negative_patience():
    with pytest.raises(ValueError):
        RunConfig(patience=-1)

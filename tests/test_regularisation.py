import pytest
import torch

from low_dim_exp.abmil.model import ABMIL
from low_dim_exp.cli.config import RunConfig


def test_dropout_is_active_only_in_train_mode():
    torch.manual_seed(0)
    model = ABMIL(in_dim=8, attn_dim=16, num_classes=2, dropout=0.5)
    h = torch.randn(20, 8)

    model.train()
    a1, a2 = model(h)[1], model(h)[1]
    assert not torch.equal(a1, a2)          # a different dropout mask each call

    model.eval()
    assert torch.equal(model(h)[1], model(h)[1])   # no dropout: identical


def test_zero_dropout_changes_nothing_in_train_mode():
    model = ABMIL(in_dim=8, attn_dim=16, num_classes=2, dropout=0.0)
    model.train()
    h = torch.randn(20, 8)
    assert torch.equal(model(h)[0], model(h)[0])


def test_dropout_adds_no_weights():
    # so checkpoints from runs without dropout still load
    with_dropout = ABMIL(in_dim=8, dropout=0.25).state_dict().keys()
    without = ABMIL(in_dim=8).state_dict().keys()
    assert with_dropout == without


def test_config_defaults_follow_clam():
    cfg = RunConfig()
    assert cfg.weight_decay == 1e-5 and cfg.dropout == 0.25


@pytest.mark.parametrize("bad", [dict(dropout=-0.1), dict(dropout=1.0), dict(weight_decay=-1e-5)])
def test_config_rejects_bad_regularisation(bad):
    with pytest.raises(ValueError):
        RunConfig(**bad)

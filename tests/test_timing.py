import time
from types import SimpleNamespace

import torch
from torch import nn

from low_dim_exp.abmil.evaluate import predict
from low_dim_exp.abmil.model import ABMIL
from low_dim_exp.abmil.train import fit
from low_dim_exp.cli.timing import Stopwatch, hardware_info, summarise_training


def make_bags(n=4, patches=5, dim=4):
    """Tiny fake slides, both classes present (AUC needs that)."""
    return [SimpleNamespace(features=torch.randn(patches, dim), label=i % 2, slide_id=f"s{i}")
            for i in range(n)]


def test_stopwatch_adds_up_every_use():
    watch = Stopwatch()
    for _ in range(2):
        with watch:
            time.sleep(0.02)
    assert 0.04 <= watch.seconds < 0.5


def test_hardware_info_on_cpu_has_no_gpu_entry():
    info = hardware_info(torch.device("cpu"))
    assert info["device"] == "cpu" and "gpu" not in info


def test_summarise_training():
    history = [
        {"train_seconds": 3.0, "compute_seconds": 1.0, "valid_seconds": 0.5},
        {"train_seconds": 1.0, "compute_seconds": 0.5, "valid_seconds": 0.5},
        {"train_seconds": 2.0, "compute_seconds": 1.0, "valid_seconds": 0.5},
    ]
    s = summarise_training(history, fit_seconds=7.5)
    assert s["epochs"] == 3 and s["fit_seconds"] == 7.5
    assert s["train_seconds"] == 6.0 and s["median_epoch_seconds"] == 2.0
    assert s["compute_seconds"] == 2.5 and s["data_seconds"] == 3.5     # 6.0 - 2.5
    assert s["valid_seconds"] == 1.5


def test_predict_times_only_the_model_calls():
    model = ABMIL(in_dim=4, attn_dim=3, num_classes=2)
    watch = Stopwatch()
    probs, labels, ids = predict(model, make_bags(), watch)
    assert probs.shape == (4, 2) and watch.seconds > 0
    predict(model, make_bags())                              # the watch is optional


def test_fit_records_the_timing_columns():
    model = ABMIL(in_dim=4, attn_dim=3, num_classes=2)
    bags = make_bags()
    history = fit(model, bags, bags, nn.CrossEntropyLoss(),
                  torch.optim.Adam(model.parameters()), epochs=2, num_classes=2)
    for row in history:
        assert row["train_seconds"] > 0 and row["valid_seconds"] > 0
        assert 0 < row["compute_seconds"] <= row["train_seconds"]

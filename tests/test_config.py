from pathlib import Path

import pytest

from low_dim_exp.cli.config import RunConfig, load_config, save_config
from low_dim_exp.cli.paths import run_dir


def test_config_round_trip(tmp_path):
    cfg = RunConfig(task="4class", seed=3, epochs=10, lr=1e-3, projection="pca", dim=128)
    path = tmp_path / "run" / "config.json"   # "run" doesn't exist yet: save must create it
    save_config(cfg, path)
    assert load_config(path) == cfg


def test_invalid_configs_raise():
    with pytest.raises(ValueError):
        RunConfig(projection="pca")                  # pca without a dim
    with pytest.raises(ValueError):
        RunConfig(projection="none", dim=128)        # dim without a projection
    with pytest.raises(ValueError):
        RunConfig(task="binry")                      # typo in the task


def test_run_dir_baseline(monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", "results")
    assert run_dir(RunConfig()) == Path("results/binary/uni/none/seed0")


def test_run_dir_pca(monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", "results")
    cfg = RunConfig(projection="pca", dim=128, seed=1)
    assert run_dir(cfg) == Path("results/binary/uni/pca128/seed1")
import csv
import json

import numpy as np
import pytest
import zarr
from click.testing import CliRunner

from low_dim_exp.__main__ import cli
from low_dim_exp.cli.estimate_id import run_estimators


def make_slide(root, slide_id, n, d=6):
    group = zarr.open_group(root / f"{slide_id}.embeddings.zarr", mode="w")
    group.create_array("coords", data=np.zeros((n, 2), dtype=np.int32))
    data = np.random.default_rng(0).normal(size=(n, d)).astype(np.float16)
    group.create_group("features").create_array("uni", data=data)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Three train slides (400 patches), with the three paths the CLI reads set to tmp_path."""
    for slide_id, n in [("A", 50), ("B", 150), ("C", 200)]:
        make_slide(tmp_path, slide_id, n)
    index = tmp_path / "index.csv"
    with open(index, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide", "category", "subcategory", "split"])
        writer.writerows([(f"{s}.ome.tiff", "normal", "normal", "train") for s in "ABC"])
    monkeypatch.setenv("EMBEDDINGS_ROOT", str(tmp_path))
    monkeypatch.setenv("INDEX_CSV", str(index))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    return tmp_path


def fake_estimator_values(monkeypatch, mles):
    """Replace the estimators: call number i returns MLE mles[i] and TwoNN mles[i] + 1."""
    calls = []
    def fake(sample):
        value = mles[len(calls)]
        calls.append(len(sample))
        return {"mle": value, "twonn": value + 1}
    monkeypatch.setattr("low_dim_exp.cli.estimate_id.run_estimators", fake)
    return calls


def test_estimate_id_one_seed_writes_both_samples_and_the_rounded_mle(env, monkeypatch):
    sizes = fake_estimator_values(monkeypatch, [12.6, 20.0])      # uniform, then per-slide

    result = CliRunner().invoke(cli, ["estimate-id", "--n-samples", "100", "--seed", "4"])
    assert result.exit_code == 0, result.output

    saved = json.loads((env / "results" / "id_uni.json").read_text())
    assert saved["id"] == 13                                       # round(12.6)
    assert (saved["encoder"], saved["split"], saved["seeds"], saved["n_requested"]) == ("uni", "train", [4], 100)
    assert saved["runs"][0]["seed"] == 4
    assert saved["runs"][0]["estimates"]["uniform"] == {"n_patches": 100, "mle": 12.6, "twonn": 13.6}
    assert saved["summary"]["uniform"]["mle"] == {"mean": 12.6, "std": None}   # one seed: no spread
    assert sizes == [100, 100]                                     # per-slide quota 34 -> 102, trimmed to 100


def test_estimate_id_several_seeds_summarises_mean_and_spread(env, monkeypatch):
    # call order: seed 0 uniform, seed 0 per-slide, seed 1 uniform, seed 1 per-slide
    fake_estimator_values(monkeypatch, [10.0, 20.0, 12.0, 24.0])

    result = CliRunner().invoke(cli, ["estimate-id", "--n-samples", "100", "--seed", "0", "--seeds", "2"])
    assert result.exit_code == 0, result.output

    saved = json.loads((env / "results" / "id_uni.json").read_text())
    assert saved["seeds"] == [0, 1]
    assert [run["seed"] for run in saved["runs"]] == [0, 1]
    uniform = saved["summary"]["uniform"]["mle"]
    assert uniform["mean"] == 11.0 and uniform["std"] == pytest.approx(2 ** 0.5)
    assert saved["summary"]["per_slide"]["mle"]["mean"] == 22.0
    assert saved["summary"]["uniform"]["twonn"]["mean"] == 12.0
    assert saved["id"] == 11                                       # round(mean uniform MLE)


def test_estimate_id_rejects_an_unknown_encoder(env):
    result = CliRunner().invoke(cli, ["estimate-id", "--encoder", "nope"])
    assert result.exit_code != 0


def test_estimators_recover_the_dimension_of_a_flat_cloud():
    pytest.importorskip("skdim")
    rng = np.random.default_rng(0)
    flat = rng.normal(size=(2000, 3)) @ rng.normal(size=(3, 30))     # 3-D plane inside 30-D
    estimates = run_estimators(flat + 1e-3 * rng.normal(size=flat.shape))
    assert 2.0 < estimates["mle"] < 4.5
    assert 2.0 < estimates["twonn"] < 4.5

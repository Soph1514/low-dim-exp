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


def test_estimate_id_writes_both_samples_and_the_rounded_mle(env, monkeypatch):
    sizes = []
    def fake_estimators(sample):
        sizes.append(len(sample))
        return {"mle": 12.6, "twonn": 13.1}
    monkeypatch.setattr("low_dim_exp.cli.estimate_id.run_estimators", fake_estimators)

    result = CliRunner().invoke(cli, ["estimate-id", "--n-samples", "100", "--seed", "4"])
    assert result.exit_code == 0, result.output

    saved = json.loads((env / "results" / "id_uni.json").read_text())
    assert saved["id"] == 13                                    # round(12.6)
    assert (saved["encoder"], saved["split"], saved["seed"], saved["n_requested"]) == ("uni", "train", 4, 100)
    assert set(saved["estimates"]) == {"uniform", "per_slide"}
    assert saved["estimates"]["uniform"] == {"n_patches": 100, "mle": 12.6, "twonn": 13.1}
    assert sizes[0] == 100 and sizes[1] <= 100                  # per-slide: quota 34 -> 34 + 34 + 34, trimmed to 100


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

import csv
import json

import numpy as np
import pytest
import torch
import zarr
from click.testing import CliRunner
from sklearn.decomposition import PCA as SklearnPCA

from low_dim_exp.__main__ import cli
from low_dim_exp.projectors.pca import PCA, fit_pca


@pytest.fixture
def slides():
    """Three slides of different sizes, 1024 features driven by 12 directions, mean far from zero."""
    rng = np.random.default_rng(0)
    mixing = rng.normal(size=(12, 1024))
    return [torch.from_numpy(rng.normal(size=(n, 12)) @ mixing + 0.1 * rng.normal(size=(n, 1024)) + 5).float()
            for n in (40, 7, 200)]


@pytest.fixture
def patches(slides):
    """A small point cloud with 12 features, float64 so comparisons can be tight."""
    return torch.cat(slides)[:, :12].double()


@pytest.mark.parametrize("k", [1, 3, 8, 12])
def test_first_k_columns_match_a_separate_fit_for_that_k(patches, k):
    # fit once and truncate must equal refitting for k, here with sklearn's other exact solver
    reference = SklearnPCA(n_components=k, svd_solver="full").fit(patches.numpy())
    ours = fit_pca(patches.numpy())

    expected = torch.from_numpy(reference.transform(patches.numpy()))
    projected = ours.transform(patches, k)
    signs = (projected * expected).sum(dim=0).sign()        # a component may point either way
    assert torch.allclose(projected * signs, expected, atol=1e-6)
    assert np.allclose(ours.explained_variance()[k - 1], reference.explained_variance_ratio_.sum())


def test_keeping_every_component_preserves_distances(patches):
    projected = fit_pca(patches.numpy()).transform(patches, 12)
    assert torch.allclose(projected.norm(dim=1), (patches - patches.mean(dim=0)).norm(dim=1))


def test_transform_keeps_the_dtype_and_rejects_a_bad_k(patches):
    fitted = fit_pca(patches.numpy())
    projected = fitted.transform(patches[:7].float(), 3)
    assert projected.shape == (7, 3) and projected.dtype == torch.float32
    for k in (0, 13):
        with pytest.raises(ValueError, match="between 1 and 12"):
            fitted.transform(patches, k)


def test_dims_for_picks_the_smallest_dimension():
    fitted = PCA(torch.zeros(4), torch.eye(4), torch.tensor([8.0, 4.0, 2.0, 2.0]), 10)  # 0.5, 0.75, 0.875, 1
    assert [fitted.dims_for(s) for s in (0.5, 0.6, 0.75, 0.8, 1.0)] == [1, 2, 2, 3, 4]


@pytest.mark.parametrize("variances, expected", [
    ([3.0, 3.0, 3.0, 3.0], 4.0),        # spread equally: every component counts
    ([5.0, 0.0, 0.0, 0.0], 1.0),        # all in one component
    ([2.0, 1.0, 1.0, 0.0], 16 / 6),
])
def test_participation_ratio(variances, expected):
    fitted = PCA(torch.zeros(4), torch.eye(4), torch.tensor(variances), 10)
    assert fitted.participation_ratio() == pytest.approx(expected)


def test_save_and_load_round_trip(patches, tmp_path):
    fitted = fit_pca(patches.numpy())
    fitted.save(tmp_path / "pca.pt")
    loaded = PCA.load(tmp_path / "pca.pt")
    assert loaded.n_patches == 247
    assert torch.equal(loaded.transform(patches, 5), fitted.transform(patches, 5))


def test_fit_pca_command_uses_only_train_slides(slides, tmp_path, monkeypatch):
    names = [("A", "train"), ("B", "train"), ("V", "valid")]
    for (name, _), x in zip(names, slides):
        group = zarr.open_group(tmp_path / f"{name}.embeddings.zarr", mode="w")
        group.create_array("coords", data=np.zeros((len(x), 2), dtype=np.int32))
        group.create_group("features").create_array("uni", data=x.numpy())
    with open(tmp_path / "index.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide", "category", "subcategory", "split"])
        writer.writerows([(f"{name}.ome.tiff", "normal", "normal", split) for name, split in names])
    monkeypatch.setenv("EMBEDDINGS_ROOT", str(tmp_path))
    monkeypatch.setenv("INDEX_CSV", str(tmp_path / "index.csv"))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))

    result = CliRunner().invoke(cli, ["fit-pca"])
    assert result.exit_code == 0, result.output

    saved = PCA.load(tmp_path / "results" / "pca_uni.pt")
    assert saved.n_patches == 47                                    # 40 + 7, without the valid slide
    assert torch.allclose(saved.mean, torch.cat(slides[:2]).mean(dim=0), atol=1e-4)
    summary = json.loads((tmp_path / "results" / "pca_uni.json").read_text())
    assert (summary["n_slides"], summary["n_patches"]) == (2, 47)
    assert summary["participation_ratio"] == pytest.approx(saved.participation_ratio())
    assert len(summary["explained_variance"]) == 47                 # never more components than patches
    with pytest.raises(ValueError, match="between 1 and 47"):
        saved.transform(slides[0], 48)

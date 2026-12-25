import csv

import numpy as np
import pytest
import torch
import zarr

from low_dim_exp.cli.config import RunConfig
from low_dim_exp.datasets import icaird
from low_dim_exp.datasets.icaird import load_bag, load_split, make_loader, read_index
from low_dim_exp.projectors.pca import PCA


def make_slide(root, slide_id, n=5, d=8, fill=1.0):
    """Write a tiny fake slide store with the same layout as the real ones."""
    group = zarr.open_group(root / f"{slide_id}.embeddings.zarr", mode="w")
    group.create_array("coords", data=np.zeros((n, 2), dtype=np.int32))
    features = group.create_group("features")
    features.create_array("uni", data=np.full((n, d), fill, dtype=np.float16))


def write_index(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide", "category", "subcategory", "split"])
        writer.writerows(rows)


def test_read_index_filters_split_and_missing_slides(tmp_path):
    make_slide(tmp_path, "A")
    make_slide(tmp_path, "B")
    index = tmp_path / "index.csv"
    write_index(index, [
        ("A.ome.tiff", "malignant", "adenocarcinoma", "train"),
        ("B.ome.tiff", "low_grade", "hpv", "valid"),
        ("C.ome.tiff", "low_grade", "hpv", "train"),  # no zarr store on disk
    ])

    with_root = read_index(index, "train", root=tmp_path)
    assert [r.slide_id for r in with_root] == ["A"]

    without_root = read_index(index, "train")
    assert [r.slide_id for r in without_root] == ["A", "C"]


def test_load_bag_shapes_dtype_and_labels(tmp_path):
    make_slide(tmp_path, "A", n=5, d=8)
    index = tmp_path / "index.csv"
    write_index(index, [("A.ome.tiff", "malignant", "adenocarcinoma", "train")])
    record = read_index(index, "train", root=tmp_path)[0]

    bag = load_bag(tmp_path, record, "uni", "binary")
    assert bag.slide_id == "A"
    assert bag.features.shape == (5, 8)
    assert bag.features.dtype == torch.float32
    assert bag.coords.shape == (5, 2)

    assert bag.label == 1
    assert load_bag(tmp_path, record, "uni", "4class").label == 3
    assert load_bag(tmp_path, record, "uni", "9class").label == 6


@pytest.fixture(autouse=True)
def empty_cache():
    """Start every test with an empty load_split cache, so no test sees another's slides."""
    load_split.cache_clear()
    yield
    load_split.cache_clear()


def three_slides(tmp_path, monkeypatch):
    """Two train slides and one valid slide on disk, with the env pointing at them."""
    make_slide(tmp_path, "A", n=3, fill=0.5)
    make_slide(tmp_path, "B", n=4, fill=2.0)
    make_slide(tmp_path, "C", n=2, fill=-1.0)
    index = tmp_path / "index.csv"
    write_index(index, [
        ("A.ome.tiff", "malignant", "cgin", "train"),
        ("B.ome.tiff", "low_grade", "hpv", "train"),
        ("C.ome.tiff", "high_grade", "cin3", "valid"),
    ])
    monkeypatch.setenv("EMBEDDINGS_ROOT", str(tmp_path))
    monkeypatch.setenv("INDEX_CSV", str(index))
    return index


def test_loader_bags_match_bags_read_from_disk(tmp_path, monkeypatch):
    index = three_slides(tmp_path, monkeypatch)
    loader = make_loader(RunConfig(), "train", shuffle=False)

    records = read_index(index, "train", tmp_path)
    assert len(loader) == len(records) == 2
    for bag, record in zip(loader, records):
        from_disk = load_bag(tmp_path, record, "uni", "binary")
        assert bag.slide_id == from_disk.slide_id
        assert bag.label == from_disk.label
        assert bag.features.dtype == torch.float32
        assert torch.equal(bag.features, from_disk.features)
        assert torch.equal(bag.coords, from_disk.coords)


def test_each_split_is_read_from_disk_only_once(tmp_path, monkeypatch):
    three_slides(tmp_path, monkeypatch)
    reads = []
    real_read_slide = icaird.read_slide          # keep the real one before replacing it

    def counting_read_slide(root, slide_id, encoder):
        reads.append(slide_id)
        return real_read_slide(root, slide_id, encoder)

    monkeypatch.setattr(icaird, "read_slide", counting_read_slide)

    make_loader(RunConfig(), "train", shuffle=True)
    make_loader(RunConfig(seed=1), "train", shuffle=True)    # e.g. the next seed
    make_loader(RunConfig(), "valid", shuffle=False)

    assert sorted(reads) == ["A", "B", "C"]    # every slide read exactly once


def test_a_different_index_is_not_served_from_the_cache(tmp_path, monkeypatch):
    three_slides(tmp_path, monkeypatch)
    assert len(make_loader(RunConfig(), "train", shuffle=False).dataset) == 2

    subset = tmp_path / "subset.csv"
    write_index(subset, [("A.ome.tiff", "malignant", "cgin", "train")])
    monkeypatch.setenv("INDEX_CSV", str(subset))
    assert len(make_loader(RunConfig(), "train", shuffle=False).dataset) == 1


def save_pca(tmp_path, monkeypatch, d=8):
    """A PCA file with a random mean and random right-angled directions, where the loader looks for it."""
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    generator = torch.Generator().manual_seed(0)
    directions = torch.linalg.qr(torch.randn(d, d, generator=generator)).Q
    pca = PCA(torch.randn(d, generator=generator), directions, torch.ones(d), 100)
    pca.save(tmp_path / "results" / "pca_uni.pt")
    return pca


@pytest.mark.parametrize("split", ["train", "valid"])
def test_pca_loader_projects_every_slide(tmp_path, monkeypatch, split):
    three_slides(tmp_path, monkeypatch)
    pca = save_pca(tmp_path, monkeypatch)
    plain = make_loader(RunConfig(), split, shuffle=False)
    projected = make_loader(RunConfig(projection="pca", dim=3), split, shuffle=False)

    assert len(projected) == len(plain) > 0
    for small, full in zip(projected, plain):
        assert small.features.shape == (len(full.features), 3)
        assert small.features.dtype == torch.float32
        assert torch.allclose(small.features, (full.features - pca.mean) @ pca.components[:, :3])
        assert (small.slide_id, small.label) == (full.slide_id, full.label)
        assert torch.equal(small.coords, full.coords)       # same patches, same order


def test_each_pca_dimension_has_its_own_cache_entry(tmp_path, monkeypatch):
    three_slides(tmp_path, monkeypatch)
    save_pca(tmp_path, monkeypatch)
    for cfg, width in [(RunConfig(), 8), (RunConfig(projection="pca", dim=2), 2),
                       (RunConfig(projection="pca", dim=5), 5), (RunConfig(projection="pca", dim=2, seed=1), 2)]:
        assert next(iter(make_loader(cfg, "train", shuffle=False))).features.shape[1] == width
    assert load_split.cache_info().misses == 3              # seed 1 reuses the dim-2 slides


def test_pca_run_without_a_fitted_pca_says_what_to_do(tmp_path, monkeypatch):
    three_slides(tmp_path, monkeypatch)
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    with pytest.raises(FileNotFoundError, match="fit-pca"):
        make_loader(RunConfig(projection="pca", dim=3), "train", shuffle=False)

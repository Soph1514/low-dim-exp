import csv

import numpy as np
import torch
import zarr

from low_dim_exp.datasets.icaird import load_bag, read_index


def make_slide(root, slide_id, n=5, d=8):
    """Write a tiny fake slide store with the same layout as the real ones."""
    group = zarr.open_group(root / f"{slide_id}.embeddings.zarr", mode="w")
    group.create_array("coords", data=np.zeros((n, 2), dtype=np.int32))
    features = group.create_group("features")
    features.create_array("uni", data=np.ones((n, d), dtype=np.float16))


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
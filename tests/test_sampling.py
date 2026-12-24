import csv

import numpy as np
import pytest
import zarr

from low_dim_exp.datasets.sampling import sample_per_slide, sample_uniform


def write_index(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide", "category", "subcategory", "split"])
        writer.writerows(rows)


def make_numbered_slide(root, slide_id, start, n, d=4):
    """Fake slide whose patches are numbered start .. start+n-1 in column 0 (exact in float16 below 2048)."""
    group = zarr.open_group(root / f"{slide_id}.embeddings.zarr", mode="w")
    group.create_array("coords", data=np.zeros((n, 2), dtype=np.int32))
    numbers = np.arange(start, start + n, dtype=np.float16)
    data = np.zeros((n, d), dtype=np.float16)
    data[:, 0] = numbers
    group.create_group("features").create_array("uni", data=data)


@pytest.fixture
def dataset(tmp_path):
    """Three train slides of 10, 40 and 200 patches (numbered 0..249) and one valid slide."""
    make_numbered_slide(tmp_path, "A", 0, 10)
    make_numbered_slide(tmp_path, "B", 10, 40)
    make_numbered_slide(tmp_path, "C", 50, 200)
    make_numbered_slide(tmp_path, "V", 1000, 30)
    index = tmp_path / "index.csv"
    write_index(index, [
        ("A.ome.tiff", "normal", "normal", "train"),
        ("B.ome.tiff", "malignant", "scc", "train"),
        ("C.ome.tiff", "normal", "normal", "train"),
        ("V.ome.tiff", "normal", "normal", "valid"),
    ])
    return index, tmp_path


def numbers(sample):
    return sample[:, 0].astype(int)


def test_uniform_shape_dtype_and_no_repeats(dataset):
    index, root = dataset
    sample = sample_uniform(index, root, n_total=60, seed=0)
    assert sample.shape == (60, 4)
    assert sample.dtype == np.float32
    assert len(set(numbers(sample))) == 60           # each patch picked at most once


def test_uniform_only_uses_the_requested_split(dataset):
    index, root = dataset
    assert numbers(sample_uniform(index, root, n_total=100, seed=0)).max() < 250   # valid slide is 1000+
    valid = sample_uniform(index, root, n_total=30, seed=0, split="valid")
    assert sorted(numbers(valid)) == list(range(1000, 1030))


def test_uniform_is_reproducible_and_seed_dependent(dataset):
    index, root = dataset
    first = sample_uniform(index, root, n_total=50, seed=1)
    assert np.array_equal(first, sample_uniform(index, root, n_total=50, seed=1))
    assert not np.array_equal(first, sample_uniform(index, root, n_total=50, seed=2))


def test_uniform_picks_in_proportion_to_slide_size(dataset):
    index, root = dataset
    picked = numbers(sample_uniform(index, root, n_total=125, seed=0))   # half of the 250 patches
    from_c = (picked >= 50).sum()
    assert from_c > 70                                # C holds 80% of the patches; far more than A and B together


def test_uniform_every_patch_when_asking_for_all(dataset):
    index, root = dataset
    assert sorted(numbers(sample_uniform(index, root, n_total=250, seed=0))) == list(range(250))


def test_uniform_too_many_patches_raises(dataset):
    index, root = dataset
    with pytest.raises(ValueError, match="only has 250"):
        sample_uniform(index, root, n_total=251)


def test_per_slide_gives_every_slide_its_quota(dataset):
    index, root = dataset
    picked = numbers(sample_per_slide(index, root, n_total=60, seed=0))   # quota 20 per slide
    from_a = (picked < 10).sum()
    from_b = ((picked >= 10) & (picked < 50)).sum()
    from_c = (picked >= 50).sum()
    assert from_a == 10                               # slide A has fewer than 20, so it gives all
    assert from_b == 20 and from_c == 20 and len(picked) == 50   # no trim: 10 + 20 + 20 is under 60


def test_per_slide_is_reproducible_without_repeats(dataset):
    index, root = dataset
    first = sample_per_slide(index, root, n_total=30, seed=3)         # quota 10 -> 10 + 10 + 10
    assert len(first) == 30 and len(set(numbers(first))) == 30
    assert np.array_equal(first, sample_per_slide(index, root, n_total=30, seed=3))
    assert not np.array_equal(first, sample_per_slide(index, root, n_total=30, seed=4))


def test_per_slide_trims_when_rounding_overshoots(dataset):
    index, root = dataset
    sample = sample_per_slide(index, root, n_total=25, seed=0)        # quota 9 -> 9 + 9 + 9 = 27, trimmed to 25
    assert len(sample) == 25 and len(set(numbers(sample))) == 25

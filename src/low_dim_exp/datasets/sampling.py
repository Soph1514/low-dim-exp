"""Patch samples for the intrinsic-dimension estimate."""

from pathlib import Path

import numpy as np
import zarr

from low_dim_exp.datasets.icaird import read_index, read_slide


def _patch_counts(root: Path, records, encoder: str) -> list[int]:
    """Patches per slide. Only the array shape is read, not the data."""
    return [
        zarr.open_group(root / f"{r.slide_id}.embeddings.zarr", mode="r")[f"features/{encoder}"].shape[0]
        for r in records
    ]


def sample_uniform(index: Path, root: Path, encoder: str = "uni", n_total: int = 10_000,
                   seed: int = 0, split: str = "train") -> np.ndarray:
    """n_total patches drawn uniformly from ALL patches of a split, shape (n_total, d) float32.

    Every patch has the same chance, so big slides contribute more. This matches the data PCA is fitted on.
    """
    records = read_index(index, split, root)
    sizes = _patch_counts(root, records, encoder)
    # slide i owns the global patch numbers offsets[i] .. offsets[i+1] - 1
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    total = int(offsets[-1])
    if n_total > total:
        raise ValueError(f"asked for {n_total} patches but the {split} split only has {total}")

    rng = np.random.default_rng(seed)
    # sorted, so each slide's picks form one contiguous block that searchsorted can find
    pick = np.sort(rng.choice(total, size=n_total, replace=False))

    rows = []
    for i, record in enumerate(records):
        lo, hi = np.searchsorted(pick, [offsets[i], offsets[i + 1]])
        if lo == hi:
            continue                                    # no picks here, don't read the slide
        features, _ = read_slide(root, record.slide_id, encoder)
        rows.append(features[pick[lo:hi] - offsets[i]].numpy())   # global number -> row in this slide
    return np.concatenate(rows)


def sample_per_slide(index: Path, root: Path, encoder: str = "uni", n_total: int = 10_000,
                     seed: int = 0, split: str = "train") -> np.ndarray:
    """About n_total patches with the same quota from every slide (sensitivity check).

    Small slides count as much as big ones, which over-represents them compared with all patches.
    """
    records = read_index(index, split, root)
    per_slide = -(-n_total // len(records))             # ceiling division
    rows = []
    for i, record in enumerate(records):
        features, _ = read_slide(root, record.slide_id, encoder)
        rng = np.random.default_rng([seed, i])          # own fixed stream per slide
        k = min(per_slide, len(features))               # a slide smaller than the quota gives all it has
        rows.append(features[rng.choice(len(features), size=k, replace=False)].numpy())

    sample = np.concatenate(rows)
    if len(sample) > n_total:                           # trim the overshoot from rounding up
        keep = np.random.default_rng([seed, len(records)]).choice(len(sample), size=n_total, replace=False)
        sample = sample[keep]
    return sample

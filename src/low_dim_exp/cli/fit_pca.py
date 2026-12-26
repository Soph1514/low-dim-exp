"""Fits PCA on the training patches."""

import json
from pathlib import Path

import click
import numpy as np

from low_dim_exp.cli.config import ENCODER_DIMS
from low_dim_exp.cli.paths import embeddings_root, index_csv, pca_path
from low_dim_exp.cli.timing import Stopwatch
from low_dim_exp.datasets.icaird import read_index, read_slide
from low_dim_exp.datasets.sampling import patch_counts
from low_dim_exp.projectors import pca


def load_patches(root: Path, records, encoder: str) -> np.ndarray:
    """Every patch of these slides in one float32 array, shape (n_patches, d)."""
    # create the full array first and fill it: joining a list of slides would need twice the RAM
    patches = np.empty((sum(patch_counts(root, records, encoder)), ENCODER_DIMS[encoder]), dtype=np.float32)
    start = 0
    for record in records:
        features, _ = read_slide(root, record.slide_id, encoder)
        patches[start:start + len(features)] = features.numpy()
        start += len(features)
    return patches


def fit_pca_run(encoder: str) -> Path:
    """Fit PCA on every train patch. Writes pca_<encoder>.pt (the projection) and
    pca_<encoder>.json (explained variance and timing). Returns the .pt file.
    """
    root = embeddings_root()
    # load training slides
    records = read_index(index_csv(), "train", root)
    if not records:
        raise click.ClickException(f"no train slides found under {root}")

    click.echo(f"loading {len(records)} train slides ...")
    with Stopwatch() as load_watch:
        patches = load_patches(root, records, encoder)
    click.echo(f"fitting PCA on {len(patches)} patches ({patches.nbytes / 1e9:.1f} GB) ...")
    with Stopwatch() as fit_watch:
        fitted = pca.fit_pca(patches)

    path = pca_path(encoder)
    fitted.save(path)
    summary = {
        "encoder": encoder,
        "split": "train",
        "n_slides": len(records),
        "n_patches": fitted.n_patches,
        "load_seconds": load_watch.seconds,
        "fit_seconds": fit_watch.seconds,
        # minimum components needed to retain 90%, 95%, 99% of variance
        "dims_for_variance": {str(share): fitted.dims_for(share) for share in (0.90, 0.95, 0.99)},
        "participation_ratio": fitted.participation_ratio(),
        "explained_variance": fitted.explained_variance().tolist(),     # entry k-1 = first k components
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return path


@click.command()
@click.option("--encoder", type=click.Choice(list(ENCODER_DIMS)), default="uni", show_default=True)
def fit_pca(encoder):
    """Fit PCA once on all training patches (used for every PCA dimension)."""
    path = fit_pca_run(encoder)
    summary = json.loads(path.with_suffix(".json").read_text())
    click.echo(f"loaded in {summary['load_seconds']:.0f} s, fitted in {summary['fit_seconds']:.1f} s")
    for share, dims in summary["dims_for_variance"].items():
        click.echo(f"{float(share):.0%} of the variance: {dims} components")
    click.echo(f"participation ratio: {summary['participation_ratio']:.1f}")
    click.echo(f"saved {path}")

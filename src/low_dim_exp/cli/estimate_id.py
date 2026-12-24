"""Estimates the intrinsic dimension of the training patches."""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import click
import numpy as np

from low_dim_exp.cli.config import ENCODER_DIMS
from low_dim_exp.cli.paths import embeddings_root, index_csv, results_root
from low_dim_exp.datasets.sampling import sample_per_slide, sample_uniform


def run_estimators(sample: np.ndarray) -> dict:
    """MLE (Levina & Bickel 2004) and TwoNN (Facco et al. 2017) on one sample, with default settings."""
    try:
        from skdim.id import MLE, TwoNN
    except ImportError as error:
        raise click.ClickException("scikit-dimension is missing, install it with: uv sync --extra analysis") from error
    sample = np.asarray(sample, dtype=np.float64)       # float64 for the neighbour distances
    # fit_transform gives one number for the whole point cloud
    return {"mle": float(MLE().fit_transform(sample)), "twonn": float(TwoNN().fit_transform(sample))}


def estimate_id_run(encoder: str, n_samples: int, seed: int) -> Path:
    """Estimate the ID on two samples of train patches and write id_<encoder>.json. Returns the file.

    Uniform over all patches is the main sample (it matches what PCA is fitted on).
    Equal patches per slide is the sensitivity check.
    """
    index, root = index_csv(), embeddings_root()
    samplers = {"uniform": sample_uniform, "per_slide": sample_per_slide}

    estimates = {}
    for name, sampler in samplers.items():
        click.echo(f"sampling ({name}) ...")
        sample = sampler(index, root, encoder=encoder, n_total=n_samples, seed=seed, split="train")
        click.echo(f"estimating on {len(sample)} patches ...")
        estimates[name] = {"n_patches": len(sample), **run_estimators(sample)}

    try:
        skdim_version = version("scikit-dimension")
    except PackageNotFoundError:
        skdim_version = None

    result = {
        "encoder": encoder,
        "split": "train",
        "seed": seed,
        "n_requested": n_samples,
        "scikit_dimension": skdim_version,
        "primary": "uniform sample, MLE",
        "id": round(estimates["uniform"]["mle"]),       # the value --dim id will use
        "estimates": estimates,
    }
    path = results_root() / f"id_{encoder}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return path


@click.command()
@click.option("--encoder", type=click.Choice(list(ENCODER_DIMS)), default="uni", show_default=True)
@click.option("--n-samples", type=click.IntRange(min=100), default=10_000, show_default=True,
              help="Train patches in each sample.")
@click.option("--seed", type=int, default=0, show_default=True)
def estimate_id(encoder, n_samples, seed):
    """Estimate the intrinsic dimension (MLE and TwoNN) of the training patches."""
    path = estimate_id_run(encoder, n_samples, seed)
    result = json.loads(path.read_text())
    for name, values in result["estimates"].items():
        click.echo(f"{name:>9}: MLE {values['mle']:.2f}, TwoNN {values['twonn']:.2f}  ({values['n_patches']} patches)")
    click.echo(f"ID = {result['id']}  ->  {path}")

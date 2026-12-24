"""Estimates the intrinsic dimension of the training patches."""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean, stdev

import click
import numpy as np

from low_dim_exp.cli.config import ENCODER_DIMS
from low_dim_exp.cli.paths import embeddings_root, index_csv, results_root
from low_dim_exp.datasets.sampling import sample_per_slide, sample_uniform

SAMPLERS = {"uniform": sample_uniform, "per_slide": sample_per_slide}


def run_estimators(sample: np.ndarray) -> dict:
    """MLE (Levina & Bickel 2004) and TwoNN (Facco et al. 2017) on one sample, with default settings."""
    try:
        from skdim.id import MLE, TwoNN
    except ImportError as error:
        raise click.ClickException("scikit-dimension is missing, install it with: uv sync --extra analysis") from error
    sample = np.asarray(sample, dtype=np.float64)       # float64 for the neighbour distances
    # fit_transform gives one number for the whole point cloud
    return {"mle": float(MLE().fit_transform(sample)), "twonn": float(TwoNN().fit_transform(sample))}


def estimate_one_seed(encoder: str, n_samples: int, seed: int) -> dict:
    """Both samples drawn with this seed, each with its MLE and TwoNN estimate."""
    index, root = index_csv(), embeddings_root()
    estimates = {}
    for name, sampler in SAMPLERS.items():
        click.echo(f"seed {seed}: sampling ({name}) ...")
        sample = sampler(index, root, encoder=encoder, n_total=n_samples, seed=seed, split="train")
        click.echo(f"seed {seed}: estimating on {len(sample)} patches ...")
        estimates[name] = {"n_patches": len(sample), **run_estimators(sample)}
    return estimates


def summarise(runs: list[dict]) -> dict:
    """Mean and standard deviation over the seeds of every estimate (std is None for a single seed)."""
    summary = {}
    for name in SAMPLERS:
        summary[name] = {}
        for estimator in ("mle", "twonn"):
            values = [run["estimates"][name][estimator] for run in runs]
            summary[name][estimator] = {
                "mean": mean(values),
                "std": stdev(values) if len(values) > 1 else None,
            }
    return summary


def estimate_id_run(encoder: str, n_samples: int, seeds: list[int]) -> Path:
    """Estimate the ID for every seed and write id_<encoder>.json. Returns the file.

    Uniform over all patches is the main sample (it matches what PCA is fitted on).
    Equal patches per slide is the sensitivity check.
    """
    runs = [{"seed": seed, "estimates": estimate_one_seed(encoder, n_samples, seed)} for seed in seeds]
    summary = summarise(runs)

    try:
        skdim_version = version("scikit-dimension")
    except PackageNotFoundError:
        skdim_version = None

    result = {
        "encoder": encoder,
        "split": "train",
        "n_requested": n_samples,
        "seeds": seeds,
        "scikit_dimension": skdim_version,
        "primary": "uniform sample, MLE, mean over seeds",
        "id": round(summary["uniform"]["mle"]["mean"]),     # the value --dim id will use
        "summary": summary,
        "runs": runs,
    }
    path = results_root() / f"id_{encoder}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return path


@click.command()
@click.option("--encoder", type=click.Choice(list(ENCODER_DIMS)), default="uni", show_default=True)
@click.option("--n-samples", type=click.IntRange(min=100), default=10_000, show_default=True,
              help="Train patches in each sample.")
@click.option("--seed", type=int, default=0, show_default=True, help="First seed.")
@click.option("--seeds", type=click.IntRange(min=1), default=1, show_default=True,
              help="How many seeds to run, starting at --seed.")
def estimate_id(encoder, n_samples, seed, seeds):
    """Estimate the intrinsic dimension (MLE and TwoNN) of the training patches."""
    path = estimate_id_run(encoder, n_samples, list(range(seed, seed + seeds)))
    result = json.loads(path.read_text())
    for run in result["runs"]:
        for name, values in run["estimates"].items():
            click.echo(f"seed {run['seed']} {name:>9}: MLE {values['mle']:.2f}, TwoNN {values['twonn']:.2f}")
    for name, estimators in result["summary"].items():
        parts = []
        for estimator, stats in estimators.items():
            spread = "" if stats["std"] is None else f" ± {stats['std']:.2f}"
            parts.append(f"{estimator.upper()} {stats['mean']:.2f}{spread}")
        click.echo(f"mean {name:>9}: " + ", ".join(parts))
    click.echo(f"ID = {result['id']}  ->  {path}")

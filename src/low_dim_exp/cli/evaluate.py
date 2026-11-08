"""Evaluates a trained run on its valid and test slides."""

from pathlib import Path

import click

from low_dim_exp.pipeline import evaluate_run


@click.command()
@click.option("--run-dir", required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Folder written by `train`.")
def evaluate(run_dir):
    """Score a run's best checkpoint: writes predictions and metrics.json."""
    click.echo(f"metrics: {evaluate_run(run_dir)}")

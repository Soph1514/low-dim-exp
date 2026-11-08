"""Trains one ABMIL run."""

import click

from low_dim_exp.cli.options import make_config, run_options
from low_dim_exp.pipeline import train_run


@click.command()
@run_options
def train(**kwargs):
    """Train one ABMIL run: saves its config, splits, history and best checkpoint."""
    run_path = train_run(make_config(**kwargs))
    click.echo(f"trained: {run_path}")

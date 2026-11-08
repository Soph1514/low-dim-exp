"""Trains, evaluates and reports one ABMIL run."""

import click

from low_dim_exp.cli.options import make_config, run_options
from low_dim_exp.pipeline import evaluate_run, train_run
from low_dim_exp.report import report_run


@click.command()
@run_options
def run(**kwargs):
    """Train, evaluate and report one run (train -> evaluate -> report)."""
    run_path = train_run(make_config(**kwargs))
    click.echo(f"trained: {run_path}")
    click.echo(f"metrics: {evaluate_run(run_path)}")
    click.echo(f"report:  {report_run(run_path)}")

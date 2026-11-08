"""Makes the plots and tables for an evaluated run."""

from pathlib import Path

import click

from low_dim_exp.report import report_run


@click.command()
@click.option("--run-dir", required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Folder written by `train` and `evaluate`.")
def report(run_dir):
    """Write the learning curve, ROC, confusion matrix and metrics table."""
    click.echo(f"report: {report_run(run_dir)}")

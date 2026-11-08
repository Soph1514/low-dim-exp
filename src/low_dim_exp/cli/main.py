import click
from .run import run
from .train import train
from .evaluate import evaluate
from .report import report
from .fit_pca import fit_pca
from .estimate_id import estimate_id

@click.group()
def cli():
    pass

cli.add_command(run)
cli.add_command(train)
cli.add_command(evaluate)
cli.add_command(report)
cli.add_command(fit_pca)
cli.add_command(estimate_id)

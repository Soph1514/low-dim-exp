import click
from .run import run
from .fit_pca import fit_pca
from .estimate_id import estimate_id

@click.group()
def cli():
    pass

cli.add_command(run)
cli.add_command(fit_pca)
cli.add_command(estimate_id)
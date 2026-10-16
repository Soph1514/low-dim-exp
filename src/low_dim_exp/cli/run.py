"Trains and evaluates one ABMIL run"

import click
from low_dim_exp.config import RunConfig

@click.command()
@click.option("--projection", type=click.Choice(["none", "pca"]), default="none")
@click.option("--dim", default=None)
@click.option("--task", default="binary")
@click.option("--seed", default=0)

def run(projection, dim, task, seed):
    cfg = RunConfig(projection=projection, dim=dim, task=task, seed=seed)
    
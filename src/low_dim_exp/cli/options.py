"""Options shared by the commands that train a model."""

import click

from low_dim_exp.config import RunConfig


def parse_dim(ctx, param, value):
    """--dim is a number of components, or the word 'id' (the estimated intrinsic dimension)."""
    if value is None or value == "id":
        return value
    try:
        return int(value)
    except ValueError:
        raise click.BadParameter("must be a whole number or 'id'")


def run_options(func):
    """Decorator that adds one click option per RunConfig field to a command."""
    options = [
        click.option("--task", type=click.Choice(["binary", "4class", "9class"]),
                     default="binary", show_default=True),
        click.option("--encoder", default="uni", show_default=True),
        click.option("--seed", type=int, default=0, show_default=True),
        click.option("--epochs", type=int, default=50, show_default=True),
        click.option("--lr", type=float, default=1e-4, show_default=True),
        click.option("--attn-dim", type=int, default=128, show_default=True),
        click.option("--projection", type=click.Choice(["none", "pca"]),
                     default="none", show_default=True),
        click.option("--dim", default=None, callback=parse_dim,
                     help="PCA components: a whole number, or 'id' for the intrinsic dimension."),
    ]
    for option in reversed(options):       
        func = option(func)
    return func


def make_config(**kwargs) -> RunConfig:
    """Build a RunConfig from the options, turning a bad combination into a usage error."""
    try:
        return RunConfig(**kwargs)
    except ValueError as error:
        raise click.UsageError(str(error))

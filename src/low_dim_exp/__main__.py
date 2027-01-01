import click

from low_dim_exp.cli.aggregate import aggregate
from low_dim_exp.cli.estimate_id import estimate_id
from low_dim_exp.cli.fit_pca import fit_pca
from low_dim_exp.cli.pipeline import evaluate, run, train
from low_dim_exp.cli.report import report
from low_dim_exp.cli.tune import tune


@click.group()
def cli():
    """Dimensionality reduction of foundation-model embeddings in attention-based MIL."""


cli.add_command(run)
cli.add_command(train)
cli.add_command(evaluate)
cli.add_command(report)
cli.add_command(aggregate)
cli.add_command(fit_pca)
cli.add_command(estimate_id)
cli.add_command(tune)


def main():
    cli(prog_name="low-dim-exp")


if __name__ == "__main__":
    main()

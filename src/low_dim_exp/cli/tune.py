"""Grid search over learning rate, weight decay and dropout, ranked by validation loss."""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import click

from low_dim_exp.cli.config import RunConfig
from low_dim_exp.cli.paths import tuning_dir
from low_dim_exp.cli.pipeline import evaluate_run, make_config, train_run

# the values searched: 4 x 4 x 3 = 48 combinations
LEARNING_RATES = (3e-5, 1e-4, 2e-4, 5e-4)
WEIGHT_DECAYS = (0.0, 1e-5, 1e-4, 1e-3)
DROPOUTS = (0.0, 0.25, 0.5)
N_SEEDS = 3
MAX_EPOCHS = 500      # a safety limit; early stopping ends nearly every run first


def setting_name(cfg: RunConfig) -> str:
    """Folder name of one combination"""
    return f"lr{cfg.lr:g}_wd{cfg.weight_decay:g}_drop{cfg.dropout:g}"


def best_epoch_row(run: Path) -> dict:
    """The row of history.csv for the epoch `fit` kept."""
    with open(run / "history.csv") as f:
        return next(row for row in csv.DictReader(f) if row["is_best"] == "1")


def summarise_setting(cfg: RunConfig, runs: list[Path]) -> dict:
    """Average one combination over its seeds, each taken at its best epoch."""
    best = [best_epoch_row(run) for run in runs]
    valid = [json.loads((run / "metrics.json").read_text())["valid"] for run in runs]
    losses = [float(row["valid_loss"]) for row in best]
    return {
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "dropout": cfg.dropout,
        "seeds": len(runs),
        "valid_loss": mean(losses),
        "valid_loss_sd": stdev(losses) if len(losses) > 1 else 0.0,
        "train_loss": mean(float(row["train_loss"]) for row in best),
        "auc": mean(m["auc"] for m in valid),
        "balanced_accuracy": mean(m["balanced_accuracy"] for m in valid),
        "best_epoch": mean(int(row["epoch"]) for row in best),
    }


def write_ranking(rows: list[dict], folder: Path) -> Path:
    """Write tuning.csv and tuning.md, lowest mean validation loss first."""
    rows = sorted(rows, key=lambda row: row["valid_loss"])
    with open(folder / "tuning.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| rank | learning rate | weight decay | dropout | seeds | valid loss | train loss "
             "| AUC | balanced accuracy | best epoch |",
             "|" + "---|" * 10]
    for rank, r in enumerate(rows, start=1):
        lines.append(f"| {rank} | {r['lr']:g} | {r['weight_decay']:g} | {r['dropout']:g} | {r['seeds']} "
                     f"| {r['valid_loss']:.4f} ± {r['valid_loss_sd']:.4f} | {r['train_loss']:.4f} "
                     f"| {r['auc']:.4f} | {r['balanced_accuracy']:.4f} | {r['best_epoch']:.1f} |")
    output = folder / "tuning.md"
    output.write_text("\n".join(lines) + "\n")
    return output


@click.command()
@click.option("--dim", type=int, default=None, help="PCA components. Leave out for the uncompressed model.")
@click.option("--lr", "lrs", type=float, multiple=True, default=LEARNING_RATES, show_default=True)
@click.option("--weight-decay", "weight_decays", type=float, multiple=True, default=WEIGHT_DECAYS,
              show_default=True)
@click.option("--dropout", "dropouts", type=float, multiple=True, default=DROPOUTS, show_default=True)
def tune(dim, lrs, weight_decays, dropouts):
    """Train every combination of the given settings and rank them by mean validation loss.

    Finished runs are skipped, so an interrupted search can be submitted again.
    """
    projection = "none" if dim is None else "pca"
    # list every possible combianation, checking that options are correct
    settings = [
        [make_config(projection=projection, dim=dim, epochs=MAX_EPOCHS,
                     lr=lr, weight_decay=weight_decay, dropout=dropout, seed=seed)
         for seed in range(N_SEEDS)]
        for lr, weight_decay, dropout in product(lrs, weight_decays, dropouts)
    ]
    folder = tuning_dir(settings[0][0])

    rows = []
    for number, configs in enumerate(settings, start=1):
        name = setting_name(configs[0])
        runs = [folder / name / f"seed{cfg.seed}" for cfg in configs]
        for cfg, run in zip(configs, runs):
            if (run / "metrics.json").exists():     
                click.echo(f"=== {number}/{len(settings)} {name} seed {cfg.seed}: already done ===")
                continue
            click.echo(f"=== {number}/{len(settings)} {name} seed {cfg.seed} ===")
            train_run(cfg, run)
            evaluate_run(run)
        rows.append(summarise_setting(configs[0], runs))
        ranking = write_ranking(rows, folder)       # updated after every combination

    click.echo(ranking.read_text())
    click.echo(f"ranking: {ranking}")

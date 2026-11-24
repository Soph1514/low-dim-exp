"""Collects every run's metrics into one results.csv, with one row per run."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import click

from low_dim_exp.cli.config import load_config
from low_dim_exp.cli.paths import results_root

SPLITS = ("valid", "test")
KEY_COLUMNS =["task", "encoder", "projection", "dim", "seed", "best_epoch"]
NOT_SCALARS = {"per_class_recall", "confusion_matrix"}      # lists, so not one cell each
SUMMARY_METRICS = [("auc", "AUC"), ("balanced_accuracy", "Balanced accuracy"),
                   ("sensitivity", "Sensitivity"), ("specificity", "Specificity")]
# timing columns of results.csv: (column, heading, factor to multiply by). {split} is filled in
# per section, since inference is timed per split. Inference is shown in ms: it is only ~0.01 s.
TIMING_SUMMARY = [("fit_seconds", "Train time (s)", 1),
                  ("median_epoch_seconds", "Median epoch (s)", 1),
                  ("{split}_seconds_per_slide", "Inference (ms/slide)", 1000)]


def best_epoch(run: Path) -> int | None:
    """The epoch `fit` kept, read from the is_best column of history.csv."""
    with open(run / "history.csv") as f:
        for row in csv.DictReader(f):
            if row.get("is_best") == "1":
                return int(row["epoch"])
    return None


def timing_columns(run: Path) -> dict:
    """The headline numbers of timing.json as flat columns (none if the run has no timing)."""
    path = run / "timing.json"
    if not path.exists():
        return {}
    timing = json.loads(path.read_text())
    columns = {key: value for key, value in timing.get("train", {}).items()
               if key in ("fit_seconds", "median_epoch_seconds", "compute_seconds", "data_seconds")}
    for split in SPLITS:
        if f"inference_{split}" in timing:
            columns[f"{split}_seconds_per_slide"] = timing[f"inference_{split}"]["seconds_per_slide"]
    return columns


def run_row(run: Path) -> dict:
    """One row for a finished run: its settings, then every valid_* (and test_*, if scored) number."""
    cfg = load_config(run / "config.json")
    row = {
        "task": cfg.task,
        "encoder": cfg.encoder,
        "projection": cfg.projection,
        "dim": cfg.dim,
        "seed": cfg.seed,
        "best_epoch": best_epoch(run),
    }
    row.update(timing_columns(run))
    metrics = json.loads((run / "metrics.json").read_text())
    for split in SPLITS:
        if split not in metrics:                # this split was never scored for the run
            continue
        for name, value in metrics[split].items():
            if name not in NOT_SCALARS:
                row[f"{split}_{name}"] = value
    return row


def sort_key(row: dict):
    dim = row["dim"] if isinstance(row["dim"], int) else -1       # uncompressed runs first
    return (row["task"], row["encoder"], row["projection"], dim, row["seed"])


def aggregate_results(root: Path | None = None, output: Path | None = None) -> Path:
    """Write results.csv with one row per evaluated run found under `root`.

    Runs that have no metrics.json (trained but not evaluated) are skipped.
    Missing values (e.g. an AUC that was undefined) are left empty.

    Returns the path of the CSV.
    """
    root = root or results_root()
    output = output or root / "results.csv"

    rows = sorted((run_row(m.parent) for m in root.rglob("metrics.json")), key=sort_key)
    if not rows:
        raise click.ClickException(f"no evaluated runs found under {root}")

    columns = list(KEY_COLUMNS)
    for row in rows:
        columns += [c for c in row if c not in columns]

    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return output


def mean_sd(values: list[str], factor: float = 1) -> str:
    """'0.74 ± 0.15' over the seeds, or just the value for one seed, or '–' if there is none.

    `factor` rescales the values first (e.g. 1000 to show seconds as milliseconds).
    """
    numbers = [float(v) * factor for v in values if v != ""]
    if not numbers:
        return "–"
    if len(numbers) == 1:
        return f"{numbers[0]:.2f}"
    return f"{mean(numbers):.2f} ± {stdev(numbers):.2f}"


def has_split(row: dict, split: str) -> bool:
    """True if this run was scored on `split` (n_slides is always written when it was)."""
    return row.get(f"{split}_n_slides", "") != ""


def summary_markdown(csv_path: Path) -> str:
    """Markdown tables of results.csv, averaged over seeds, for every split that was scored.

    For each split (valid first, then test, if any run has it): one section per task
    and encoder, with one row per configuration (uncompressed, pca 64, ...) and the
    metrics as columns, written as mean ± standard deviation across the seeds.
    The seeds column counts only the runs scored on that split.
    """
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    lines = []
    for split in SPLITS:
        sections = defaultdict(lambda: defaultdict(list))    # (task, encoder) -> configuration -> rows
        for row in rows:
            if not has_split(row, split):
                continue
            config = "uncompressed" if row["projection"] == "none" else f"{row['projection']} {row['dim']}"
            sections[(row["task"], row["encoder"])][config].append(row)

        for (task, encoder), configs in sections.items():
            # (csv column, heading, factor) for the quality metrics, then the timings
            candidates = [(f"{split}_{key}", name, 1) for key, name in SUMMARY_METRICS]
            candidates += [(column.format(split=split), name, factor)
                           for column, name, factor in TIMING_SUMMARY]
            # only the columns this task has (sensitivity and specificity are binary only,
            # and runs made before timing existed have no timing columns)
            metrics = [(column, name, factor) for column, name, factor in candidates
                       if any(r.get(column) for rs in configs.values() for r in rs)]
            lines += [f"## {task} / {encoder} ({split})", "",
                      "| configuration | seeds | " + " | ".join(name for _, name, _ in metrics) + " |",
                      "|---|---|" + "---|" * len(metrics)]
            for config, config_rows in configs.items():
                cells = [mean_sd([r.get(column, "") for r in config_rows], factor)
                         for column, _, factor in metrics]
                lines.append(f"| {config} | {len(config_rows)} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"


def write_summary(csv_path: Path) -> Path:
    """Write the markdown tables next to the CSV (results.csv -> results.md)."""
    output = csv_path.with_suffix(".md")
    output.write_text(summary_markdown(csv_path))
    return output


@click.command()
@click.option("--results-root", "root", default=None,
              type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Folder holding the runs. Defaults to RESULTS_ROOT.")
@click.option("--output", default=None, type=click.Path(dir_okay=False, path_type=Path),
              help="CSV to write. Defaults to <results root>/results.csv.")
def aggregate(root, output):
    """Collect every run's metrics into results.csv (one row per run) and results.md (mean over seeds)."""
    csv_path = aggregate_results(root, output)
    click.echo(f"results: {csv_path}")
    click.echo(f"summary: {write_summary(csv_path)}")

import csv
import json
import shutil
from pathlib import Path

import click
import torch
from torch import nn
from low_dim_exp.abmil.model import ABMIL
from low_dim_exp.abmil.evaluate import predict
from low_dim_exp.abmil.train import fit
from low_dim_exp.cli.config import RunConfig, load_config, save_config
from low_dim_exp.cli.report import plot_learning_curve, report_run
from low_dim_exp.cli.timing import Stopwatch, hardware_info, summarise_training
from low_dim_exp.datasets.icaird import load_split, make_loader, read_index
from low_dim_exp.datasets.tasks import num_classes
from low_dim_exp.metrics.metrics import compute_metrics
from low_dim_exp.cli.paths import embeddings_root, index_csv, run_dir
from low_dim_exp.device import get_device
from low_dim_exp.seeds import set_seed
from low_dim_exp.datasets.tasks import label_names, num_classes


def clear_stale_outputs(run: Path) -> None:
    """Delete what a previous run left in this folder (metrics, predictions, report).

    A newly trained checkpoint makes them wrong, so evaluate and report must rebuild them.
    """
    (run / "metrics.json").unlink(missing_ok=True)
    for predictions in run.glob("predictions_*.csv"):
        predictions.unlink()
    shutil.rmtree(run / "report", ignore_errors=True)


def train_run(cfg: RunConfig, out: Path | None = None) -> Path:
    """Train one ABMIL run and save everything evaluate and report need.
    Saves to `out` if given (used by `tune`), otherwise to the usual run_dir.
    Returns the run folder.
    """
    set_seed(cfg.seed)
    
    # load train and valid into RAM: from disk the first time in this process, from the cache after
    misses_before = load_split.cache_info().misses
    with Stopwatch() as load_watch:
        train_loader = make_loader(cfg, "train", True)
        valid_loader = make_loader(cfg, "valid", False)
    read_from_disk = load_split.cache_info().misses - misses_before    # should be 2 for the first seed, 0 after
    print(f"loaded train+valid in {load_watch.seconds:.1f} s "
          f"({read_from_disk} split(s) read from disk)", flush=True)

    device = get_device()
    print(f"device: {device}", flush=True)
    model = ABMIL(in_dim=cfg.input_dim, attn_dim=cfg.attn_dim,
                  num_classes=num_classes(cfg.task), dropout=cfg.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    # Adam with L2 weight decay, as in CLAM (after .to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    with Stopwatch(device) as fit_watch:
        history = fit(model, train_loader, valid_loader, loss_fn, optimizer, cfg.epochs,
                      num_classes(cfg.task), cfg.patience)

    out = out or run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    clear_stale_outputs(out)
    save_config(cfg, out / "config.json")
    save_splits(out / "splits.json")
    save_history(history, out / "history.csv")
    torch.save(model.state_dict(), out / "best.pt")
    # write timing.json
    timing = {"hardware": hardware_info(device),
              "load": {"seconds": load_watch.seconds, "splits_read_from_disk": read_from_disk},
              "train": summarise_training(history, fit_watch.seconds)}
    (out / "timing.json").write_text(json.dumps(timing, indent=2))

    # plot the learning curves (train/validation loss and auc/accuracy/balanced accuracy)
    report = out / "report"
    report.mkdir(exist_ok=True)
    plot_learning_curve(out, report / "learning_curve.png")

    return out

def evaluate_run(run: Path, splits: tuple[str, ...] = ("valid",)) -> Path:
    """Score a finished run's best checkpoint on the named splits (valid by default).

    Results are merged into metrics.json, so scoring test later keeps the valid numbers.
    """
    cfg = load_config(run / "config.json")
    n_classes = num_classes(cfg.task)
    names = label_names(cfg.task)

    model = ABMIL(in_dim=cfg.input_dim, attn_dim=cfg.attn_dim, num_classes=n_classes,
                  dropout=cfg.dropout)    # dropout is off in eval mode anyway
    # load the saved best model back 
    # map_location="cpu" loads the tensors via CPU 
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    device = get_device()
    model.to(device) # moves all the weights to the CPU or GPU

    # one throwaway forward pass, so GPU start-up cost doesn't land on the first slide
    with torch.no_grad():
        model.eval()
        model(torch.zeros(10, cfg.input_dim, device=device))

    saved_splits = json.loads((run / "splits.json").read_text())

    metrics_path = run / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    timing_path = run / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}

    for split in splits:
        loader = make_loader(cfg, split, False)
        # the slides on disk must be exactly the ones the run was trained with
        if [r.slide_id for r in loader.dataset.records] != saved_splits[split]:
            raise RuntimeError(f"{split} slides on disk differ from {run / 'splits.json'}")

        model_watch = Stopwatch(device)       # model calls only
        with Stopwatch(device) as total_watch:    # everything, slide reading included
            probs, labels, slide_ids = predict(model, loader, model_watch)
        save_predictions(run / f"predictions_{split}.csv", slide_ids, labels, probs, names)
        all_metrics[split] = compute_metrics(probs, labels, n_classes)

        # evaluation times per valid/test split
        timing[f"inference_{split}"] = {
            "n_slides": len(labels),
            "model_seconds": model_watch.seconds, # model calls without disk reads
            "seconds_per_slide": model_watch.seconds / len(labels),
            "total_seconds": total_watch.seconds, # whole scoring pass
        }

    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    timing_path.write_text(json.dumps(timing, indent=2))
    return metrics_path



def save_history(history: list[dict], path: Path) -> None:
    """Write the per-epoch history from `fit` to a CSV, one row per epoch."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def save_splits(path: Path) -> None:
    """ Record which slide IDs belong to the train, valid and test splits"""
    splits = {
        s: [r.slide_id for r in read_index(index_csv(), s, embeddings_root())]
        for s in ("train", "valid", "test")
    }
    train, valid, test = (set(splits[s]) for s in ("train", "valid", "test"))
    assert not (train & valid or train & test or valid & test), "splits overlap"
    path.write_text(json.dumps(splits, indent=2))


def save_predictions(path: Path, slide_ids, labels, probs, names) -> None:
    """One row per slide: its id, true class name and the probability of every class."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "label"] + [f"prob_{n}" for n in names])
        for slide_id, label, row in zip(slide_ids, labels, probs):
            writer.writerow([slide_id, names[label]] + [float(p) for p in row])


# options shared by the commands that train a model 

def parse_dim(_ctx, _param, value):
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
        click.option("--epochs", type=int, default=50, show_default=True,
                     help="Maximum number of epochs."),
        click.option("--patience", type=int, default=20, show_default=True,
                     help="Stop after this many epochs without a lower validation loss (0 = off)."),
        click.option("--lr", type=float, default=1e-4, show_default=True),
        click.option("--attn-dim", type=int, default=128, show_default=True),
        click.option("--weight-decay", type=float, default=1e-5, show_default=True,
                     help="L2 weight decay in Adam."),
        click.option("--dropout", type=float, default=0.25, show_default=True,
                     help="Dropout in the attention branches (0 = off)."),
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


@click.command()
@run_options
def train(**kwargs):
    """Train one ABMIL run: saves its config, splits, history and best checkpoint."""
    click.echo(f"trained: {train_run(make_config(**kwargs))}")


@click.command()
@click.option("--run-dir", required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Folder written by `train`.")
@click.option("--splits", multiple=True, type=click.Choice(["valid", "test"]),
              default=("valid",), show_default=True,
              help="Which split(s) to score. Name `test` only when you are ready to look at it.")
def evaluate(run_dir, splits):
    """Score a run's best checkpoint: writes predictions and metrics.json."""
    click.echo(f"metrics: {evaluate_run(run_dir, tuple(splits))}")


@click.command()
@run_options
@click.option("--seeds", "n_seeds", type=click.IntRange(min=1), default=1, show_default=True,
              help="How many seeds to run, starting at --seed (5 gives seeds 0-4).")
def run(n_seeds, **kwargs):
    """Train, evaluate (valid) and report one run per seed (train -> evaluate -> report)."""
    first = kwargs.pop("seed")
    # build every config first, so a bad option fails before any training starts
    configs = [make_config(seed=seed, **kwargs) for seed in range(first, first + n_seeds)]

    for cfg in configs:
        click.echo(f"--- seed {cfg.seed} ---")
        run_path = train_run(cfg)
        click.echo(f"trained: {run_path}")
        click.echo(f"metrics: {evaluate_run(run_path)}")
        click.echo(f"report:  {report_run(run_path)}")

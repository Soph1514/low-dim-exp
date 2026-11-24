import csv
import json
from pathlib import Path

import click
import matplotlib
import numpy as np
from sklearn.metrics import RocCurveDisplay

from low_dim_exp.cli.config import load_config
from low_dim_exp.datasets.tasks import label_names

matplotlib.use("Agg")           # draw to files only, so it also works on Hypatia
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def read_history(run: Path) -> dict[str, list[float]]:
    """history.csv as {column name: list of numbers}."""
    with open(run / "history.csv") as f:
        rows = list(csv.DictReader(f))
    return {key: [float(r[key]) for r in rows] for key in rows[0]}


def plot_learning_curve(run: Path, out: Path) -> None:
    """Train/valid loss, and valid AUC / accuracy / balanced accuracy, per epoch."""
    h = read_history(run)
    epochs = h["epoch"]
    best = h["is_best"].index(1.0)      # the epoch fit kept (lowest valid loss)

    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(10, 4))

    # Plot 1 - training and validation loss
    ax_loss.plot(epochs, h["train_loss"], label="train")
    ax_loss.plot(epochs, h["valid_loss"], label="valid")
    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")

    # Plot 2 - Validation metrics
    # draws one line per metric 
    for key, label in (("valid_auc", "AUC"),
                       ("valid_accuracy", "Accuracy"),
                       ("valid_balanced_accuracy", "Balanced accuracy")):
        ax_val.plot(epochs, h[key], label=label)
    ax_val.set(xlabel="epoch", ylabel="score", ylim=(0, 1.02), title="Validation metrics")

    for ax in (ax_loss, ax_val):
        ax.axvline(epochs[best], linestyle="--", color="gray", label="best epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

def scored_splits(metrics: dict) -> list[str]:
    """The splits metrics.json actually holds, in the order valid, test."""
    return [s for s in ("valid", "test") if s in metrics]


def plot_confusion_matrices(run: Path, out: Path) -> None:
    """Confusion matrix for each scored split: counts and % of each true class."""
    names = label_names(load_config(run / "config.json").task)
    metrics = json.loads((run / "metrics.json").read_text())
    splits = scored_splits(metrics)
    k = len(names)

    side = max(4, 0.8 * k)
    # squeeze=False keeps axes 2-D even with one split, so axes[0] is always the row
    fig, axes = plt.subplots(1, len(splits), figsize=(len(splits) * side + 2, side + 1),
                             squeeze=False)
    for ax, split in zip(axes[0], splits):
        cm = np.array(metrics[split]["confusion_matrix"])
        totals = cm.sum(axis=1, keepdims=True)
        share = np.divide(cm, totals, out=np.zeros(cm.shape), where=totals > 0)

        ax.imshow(share, vmin=0, vmax=1, cmap="Blues")

        # class names: horizontal when they fit, tilted when there are many classes
        tilt = k > 4
        ax.set_xticks(range(k), names, rotation=45 if tilt else 0, ha="right" if tilt else "center")
        ax.set_yticks(range(k), names)
        ax.tick_params(length=0, labelsize=11)

        # axis titles: bold and larger, so they stand out from the class names
        ax.set_xlabel("Predicted label", fontsize=13, fontweight="bold", labelpad=10)
        ax.set_ylabel("True label", fontsize=13, fontweight="bold", labelpad=10)
        ax.set_title(split.capitalize(), fontsize=14, pad=10)

        # a thin white gap between the cells, no frame
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.tick_params(which="minor", length=0)

        for i in range(k):
            for j in range(k):
                colour = "white" if share[i, j] > 0.5 else "#111827"
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}",
                        ha="center", va="center", color=colour, fontsize=13)

    fig.tight_layout(w_pad=5)        
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_per_class_recall(run: Path, out: Path) -> None:
    """Recall of every class, the scored splits side by side."""
    names = label_names(load_config(run / "config.json").task)
    metrics = json.loads((run / "metrics.json").read_text())
    splits = scored_splits(metrics)

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(names)), 4))
    for k, split in enumerate(splits):
        recall = [np.nan if r is None else r for r in metrics[split]["per_class_recall"]]
        # centre the group of bars on the tick: one split sits at 0, two at -/+ half a gap
        offset = (k - (len(splits) - 1) / 2) * (width + 0.05)
        bars = ax.bar(x + offset, recall, width, label=split)
        ax.bar_label(bars, labels=["–" if np.isnan(r) else f"{r:.2f}" for r in recall])
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set(ylim=(0, 1.1), ylabel="recall", title="Per-class recall")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_metrics_table(run: Path, out: Path) -> None:
    """Headline numbers for each scored split as a markdown table."""
    names = label_names(load_config(run / "config.json").task)
    metrics = json.loads((run / "metrics.json").read_text())
    splits = scored_splits(metrics)

    def fmt(v):
        if v is None:
            return "–"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = ["| metric | " + " | ".join(splits) + " |",
             "|---|" + "---|" * len(splits)]
    for key in ("n_slides", "auc", "average_precision", "accuracy",
                "balanced_accuracy", "sensitivity", "specificity"):
        if key in metrics[splits[0]]:         # binary-only keys are absent otherwise
            lines.append(f"| {key} | " + " | ".join(fmt(metrics[s][key]) for s in splits) + " |")
    for i, name in enumerate(names):
        cells = " | ".join(fmt(metrics[s]["per_class_recall"][i]) for s in splits)
        lines.append(f"| recall: {name} | {cells} |")
    out.write_text("\n".join(lines) + "\n")


def read_predictions(path: Path, names: list[str]):
    """A predictions CSV as (true labels as class indices, probabilities of shape (n, C))."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    labels = np.array([names.index(r["label"]) for r in rows])
    probs = np.array([[float(r[f"prob_{n}"]) for n in names] for r in rows])
    return labels, probs


def plot_roc_curves(run: Path, out: Path) -> None:
    """ROC curves for each scored split: malignant for binary, one-vs-rest per class otherwise."""
    names = label_names(load_config(run / "config.json").task)
    classes = [1] if len(names) == 2 else range(len(names))
    splits = scored_splits(json.loads((run / "metrics.json").read_text()))

    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 5), squeeze=False)
    for ax, split in zip(axes[0], splits):
        labels, probs = read_predictions(run / f"predictions_{split}.csv", names)
        drawn = 0
        for c in classes:
            is_class = labels == c
            if is_class.all() or not is_class.any():
                continue                    # a ROC curve needs positives and negatives
            RocCurveDisplay.from_predictions(
                is_class, probs[:, c], name=names[c], ax=ax,
                plot_chance_level=(drawn == 0),     # draw the chance line once
            )
            drawn += 1
        ax.set(xlabel="false positive rate", ylabel="true positive rate", title=split)
        ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def report_run(run: Path) -> Path:
    """Write every plot and table for a finished run into run/report/."""
    out = run / "report"
    out.mkdir(exist_ok=True)
    plot_learning_curve(run, out / "learning_curve.png")
    plot_roc_curves(run, out / "roc.png")
    plot_confusion_matrices(run, out / "confusion_matrix.png")
    plot_per_class_recall(run, out / "per_class_recall.png")
    write_metrics_table(run, out / "metrics.md")
    return out


@click.command()
@click.option("--run-dir", required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Folder written by `train` and `evaluate`.")
def report(run_dir):
    """Write the learning curve, ROC, confusion matrix and metrics table."""
    click.echo(f"report: {report_run(run_dir)}")

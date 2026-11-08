import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import RocCurveDisplay

from low_dim_exp.config import load_config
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
    """Train/valid loss and valid AUC per epoch, with the best epoch marked."""
    h = read_history(run)
    epochs = h["epoch"]
    # same rule as fit: the first epoch with the highest valid AUC
    best = max(range(len(epochs)), key=lambda i: h["valid_auc"][i])

    fig, (ax_loss, ax_auc) = plt.subplots(1, 2, figsize=(10, 4))

    ax_loss.plot(epochs, h["train_loss"], label="train")
    ax_loss.plot(epochs, h["valid_loss"], label="valid")
    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")

    ax_auc.plot(epochs, h["valid_auc"], color="tab:green")
    ax_auc.set(xlabel="epoch", ylabel="AUC", title="Validation AUC")

    for ax in (ax_loss, ax_auc):
        ax.axvline(epochs[best], linestyle="--", color="gray", label="best epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_loss.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

def plot_confusion_matrices(run: Path, out: Path) -> None:
    """Confusion matrix for valid and test: counts and % of each true class."""
    names = label_names(load_config(run / "config.json").task)
    metrics = json.loads((run / "metrics.json").read_text())

    side = max(4, 0.8 * len(names))
    fig, axes = plt.subplots(1, 2, figsize=(2 * side + 1, side + 1))
    for ax, split in zip(axes, ("valid", "test")):
        cm = np.array(metrics[split]["confusion_matrix"])
        totals = cm.sum(axis=1, keepdims=True)
        share = np.divide(cm, totals, out=np.zeros(cm.shape), where=totals > 0)

        ax.imshow(share, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="predicted", ylabel="true", title=split)
        for i in range(len(names)):
            for j in range(len(names)):
                colour = "white" if share[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}",
                        ha="center", va="center", color=colour)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_per_class_recall(run: Path, out: Path) -> None:
    """Recall of every class, valid and test side by side."""
    names = label_names(load_config(run / "config.json").task)
    metrics = json.loads((run / "metrics.json").read_text())

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(names)), 4))
    for k, split in enumerate(("valid", "test")):
        recall = [np.nan if r is None else r for r in metrics[split]["per_class_recall"]]
        bars = ax.bar(x + (k - 0.5) * (width + 0.05), recall, width, label=split)
        ax.bar_label(bars, labels=["–" if np.isnan(r) else f"{r:.2f}" for r in recall])
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set(ylim=(0, 1.1), ylabel="recall", title="Per-class recall")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_metrics_table(run: Path, out: Path) -> None:
    """Headline numbers for valid and test as a markdown table."""
    names = label_names(load_config(run / "config.json").task)
    metrics = json.loads((run / "metrics.json").read_text())
    valid, test = metrics["valid"], metrics["test"]

    def fmt(v):
        if v is None:
            return "–"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = ["| metric | valid | test |", "|---|---|---|"]
    for key in ("n_slides", "auc", "average_precision", "accuracy",
                "balanced_accuracy", "sensitivity", "specificity"):
        if key in valid:                      # binary-only keys are absent otherwise
            lines.append(f"| {key} | {fmt(valid[key])} | {fmt(test[key])} |")
    for name, rv, rt in zip(names, valid["per_class_recall"], test["per_class_recall"]):
        lines.append(f"| recall: {name} | {fmt(rv)} | {fmt(rt)} |")
    out.write_text("\n".join(lines) + "\n")


def read_predictions(path: Path, names: list[str]):
    """A predictions CSV as (true labels as class indices, probabilities of shape (n, C))."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    labels = np.array([names.index(r["label"]) for r in rows])
    probs = np.array([[float(r[f"prob_{n}"]) for n in names] for r in rows])
    return labels, probs


def plot_roc_curves(run: Path, out: Path) -> None:
    """ROC curves for valid and test: malignant for binary, one-vs-rest per class otherwise."""
    names = label_names(load_config(run / "config.json").task)
    classes = [1] if len(names) == 2 else range(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, split in zip(axes, ("valid", "test")):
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
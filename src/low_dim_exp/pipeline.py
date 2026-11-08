import csv
import json
from pathlib import Path

import torch
from torch import nn
from low_dim_exp.abmil.model import ABMIL
from low_dim_exp.abmil.evaluate import predict
from low_dim_exp.abmil.train import fit
from low_dim_exp.config import RunConfig, load_config, save_config
from low_dim_exp.datasets.icaird import make_loader, read_index
from low_dim_exp.datasets.tasks import num_classes
from low_dim_exp.metrics.classification import compute_metrics
from low_dim_exp.paths import embeddings_root, index_csv, run_dir
from low_dim_exp.seeds import set_seed
from low_dim_exp.datasets.tasks import label_names, num_classes


def train_run(cfg: RunConfig):
    set_seed(cfg.seed)
    train_loader = make_loader(cfg, "train", True)
    valid_loader = make_loader(cfg, "valid", False)

    model = ABMIL(in_dim=cfg.input_dim, attn_dim=cfg.attn_dim, num_classes=num_classes(cfg.task))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    history = fit(model, train_loader, valid_loader, loss_fn, optimizer, cfg.epochs)

    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.json")
    save_splits(out / "splits.json")
    save_history(history, out / "history.csv")
    torch.save(model.state_dict(), out / "best.pt")
    
    return out


def save_history(history: list[dict], path: Path) -> None:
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


def evaluate_run(run: Path) -> Path:
    """Score a finished run's best checkpoint on its valid and test slides."""
    cfg = load_config(run / "config.json")
    n_classes = num_classes(cfg.task)
    names = label_names(cfg.task)

    model = ABMIL(in_dim=cfg.input_dim, attn_dim=cfg.attn_dim, num_classes=n_classes)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))

    saved_splits = json.loads((run / "splits.json").read_text())

    all_metrics = {}
    for split in ("valid", "test"):
        loader = make_loader(cfg, split, False)
        # the slides on disk must be exactly the ones the run was trained with
        if [r.slide_id for r in loader.dataset.records] != saved_splits[split]:
            raise RuntimeError(f"{split} slides on disk differ from {run / 'splits.json'}")

        probs, labels, slide_ids = predict(model, loader)
        save_predictions(run / f"predictions_{split}.csv", slide_ids, labels, probs, names)
        all_metrics[split] = compute_metrics(probs, labels, n_classes)

    metrics_path = run / "metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    return metrics_path

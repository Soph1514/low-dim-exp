import csv
import json
from pathlib import Path

import torch
from torch import nn
from low_dim_exp.abmil.model import ABMIL
from low_dim_exp.abmil.train import fit
from low_dim_exp.config import RunConfig, save_config
from low_dim_exp.datasets.icaird import make_loader, read_index
from low_dim_exp.datasets.tasks import num_classes
from low_dim_exp.paths import embeddings_root, index_csv, run_dir
from low_dim_exp.seeds import set_seed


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




    
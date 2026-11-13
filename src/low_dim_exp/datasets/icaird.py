from pathlib import Path
import torch, zarr, csv 
from dataclasses import dataclass
from low_dim_exp.datasets.base import Bag
from low_dim_exp.datasets.tasks import label_index
from torch.utils.data import Dataset, DataLoader
from low_dim_exp.cli.config import RunConfig
from low_dim_exp.cli.paths import embeddings_root, index_csv


def read_slide(root: Path, slide_id: str, encoder: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one slide's embeddings (n_patches, d) and patch coords (n_patches, 2)."""
    
    # open one slide 
    slide_group = zarr.open_group(root / f"{slide_id}.embeddings.zarr", mode="r")
    # turn the numpy array into tensor, convert to float32
    features = torch.from_numpy(slide_group[f"features/{encoder}"][:]).float()
    # get the coordinates 
    coords = torch.from_numpy(slide_group["coords"][:])
    return features, coords


@dataclass(frozen=True)
class SlideRecord:
    slide_id: str
    category: str
    subcategory: str


def read_index(index_csv: Path, split: str, root: Path | None = None) -> list[SlideRecord]:
    """List the slides in one split ("train", "valid" or "test") of the index."""
    records = []
    with open(index_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            slide_id = row["slide"].removesuffix(".ome.tiff")
            # skip if the slide folder doesn't exist 
            if root is not None and not (root / f"{slide_id}.embeddings.zarr").exists():
                continue
            records.append(SlideRecord(slide_id, row["category"], row["subcategory"]))
    return records


def load_bag(root: Path, record: SlideRecord, encoder: str, task: str) -> Bag:
    """Load one slide as a labelled Bag for the given encoder and task."""
    features, coords = read_slide(root, record.slide_id, encoder)
    label = label_index(task, record.category, record.subcategory)
    return Bag(slide_id=record.slide_id, features=features, label=label, coords=coords)

def make_loader(cfg: RunConfig, split: str, shuffle) -> DataLoader:
    root = embeddings_root()
    records = read_index(index_csv(), split, root)

    if not records: 
        raise ValueError(f"no slides found for split {split!r} under {root}")
    ds = IcairdDataset(embeddings_root(), records, cfg.encoder, cfg.task)
    loader = DataLoader(ds, batch_size=None, shuffle=shuffle)

    return loader


class IcairdDataset(Dataset):
    """One bag per slide, loaded from disk."""

    def __init__(self, root: Path, records: list[SlideRecord], encoder: str, task: str):
        self.root = root
        self.records = records
        self.encoder = encoder
        self.task = task

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> Bag:
        return load_bag(self.root, self.records[i], self.encoder, self.task)
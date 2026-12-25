from pathlib import Path
import torch, zarr, csv 
from dataclasses import dataclass
from low_dim_exp.datasets.base import Bag
from low_dim_exp.datasets.tasks import label_index
from torch.utils.data import Dataset, DataLoader
from low_dim_exp.cli.config import RunConfig
from low_dim_exp.cli.paths import embeddings_root, index_csv, pca_path
from low_dim_exp.projectors.pca import PCA
from functools import lru_cache

@lru_cache(maxsize=None) # remove the disk -> RAM for every epoch
def load_split(index: Path, root: Path, split: str, encoder: str,
               pca_file: Path | None = None, k: int | None = None):
    """Read every slide of a split into RAM (float32), once per process.

    Caching allows to return the stored tuples instantly for any later call
    with the same arguments/

    With a pca_file, each slide is projected to k dimensions as soon as it is read, so only
    the small version stays in RAM.
    """
    records = read_index(index, split, root)
    pca = PCA.load(pca_file) if pca_file is not None else None
    features, coords = [], []
    for record in records:
        # zarr -> float32 tensor 
        f, c = read_slide(root, record.slide_id, encoder)
        if pca is not None:
            f = pca.transform(f, k)     # (n_patches, 1024) -> (n_patches, k)
        features.append(f)
        coords.append(c)
    return tuple(records), tuple(features), tuple(coords)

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

# old - used to compare disk reads vs ram
def load_bag(root: Path, record: SlideRecord, encoder: str, task: str) -> Bag:
    """Load one slide as a labelled Bag for the given encoder and task."""
    features, coords = read_slide(root, record.slide_id, encoder)
    label = label_index(task, record.category, record.subcategory)
    return Bag(slide_id=record.slide_id, features=features, label=label, coords=coords)

def make_loader(cfg: RunConfig, split: str, shuffle) -> DataLoader:
    """A loader over one split. The first call per split reads it from disk; later calls reuse it."""
    root = embeddings_root()
    # load the whole split into RAM (cached)
    if cfg.projection == "pca":
        pca_file = pca_path(cfg.encoder)
        if not pca_file.exists():
            raise FileNotFoundError(f"{pca_file} not found, run `low-dim-exp fit-pca` first")
        records, features, coords = load_split(index_csv(), root, split, cfg.encoder,
                                               pca_file, cfg.input_dim)
    else:
        records, features, coords = load_split(index_csv(), root, split, cfg.encoder)

    if not records:
        raise ValueError(f"no slides found for split {split!r} under {root}")

    # wrap cached tuples into a Python object, ds[i] returns a Bag
    ds = IcairdDataset(records, features, coords, cfg.task)
    # turns the dataset into something you can looped over 
    return DataLoader(ds, batch_size=None, shuffle=shuffle)

class IcairdDataset(Dataset):
    """One bag per slide, served from features already loaded into RAM by `load_split`."""

    def __init__(self, records, features, coords, task: str):
        self.records = records
        self.features = features
        self.coords = coords
        # convert string labels to integers 
        self.labels = [label_index(task, r.category, r.subcategory) for r in records]

    def __len__(self) -> int:
        return len(self.records)

    # get a bag of patches per slides each with labels and coordinates, reads from RAM
    def __getitem__(self, i: int) -> Bag:
        return Bag(slide_id=self.records[i].slide_id, features=self.features[i],
                   label=self.labels[i], coords=self.coords[i])
    
import os
from pathlib import Path
from low_dim_exp.cli.config import RunConfig
from dotenv import load_dotenv

load_dotenv()


def embeddings_root() -> Path:
    value = os.environ.get("EMBEDDINGS_ROOT")
    if not value:
        raise RuntimeError("EMBEDDINGS_ROOT is not set. Add it to .env")
    return Path(value)

def index_csv() -> Path:
    value = os.environ.get("INDEX_CSV")
    if not value:
        raise RuntimeError("INDEX_CSV is not set. Add it to .env")
    return Path(value)

def results_root() -> Path:
    value = os.environ.get("RESULTS_ROOT")
    if not value: 
        raise RuntimeError("RESULTS_ROOT is not set. Add it to .env")
    return Path(value)

def pca_path(encoder: str) -> Path:
    """The PCA written by `fit-pca`, shared by every PCA dimension."""
    return results_root() / f"pca_{encoder}.pt"

def run_dir(cfg: RunConfig) -> Path:
    """Folder holding every output of one run."""
    if cfg.projection == "none":
        projection = "none"
    else:
        projection = f"{cfg.projection}{cfg.dim}"   # e.g. pca128
    return results_root() / cfg.task / cfg.encoder / projection / f"seed{cfg.seed}"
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

def projection_name(cfg: RunConfig) -> str:
    """Folder name of the projection: 'none', or e.g. 'pca128'."""
    return "none" if cfg.projection == "none" else f"{cfg.projection}{cfg.dim}"

def run_dir(cfg: RunConfig) -> Path:
    """Folder holding every output of one run."""
    return results_root() / cfg.task / cfg.encoder / projection_name(cfg) / f"seed{cfg.seed}"

def tuning_dir(cfg: RunConfig) -> Path:
    """Folder of one hyperparameter search, e.g. results_tuning/binary/uni/none.
    """
    root = results_root()
    return root.with_name(f"{root.name}_tuning") / cfg.task / cfg.encoder / projection_name(cfg)

import csv
from dataclasses import dataclass, asdict
import json
from pathlib import Path

ENCODER_DIMS = {"uni": 1024} 

@dataclass(frozen=True)
class RunConfig:
    dataset: str = "icaird"
    encoder: str = "uni"
    task: str = "binary"       
    seed: int = 0
    projection: str = "none"  
    epochs: int = 50
    lr: float = 1e-4
    attn_dim: int = 128
    dim: int | str | None = None
    patience: int = 20          # early stopping; 0 = train for all epochs (CLAM uses 20)
    weight_decay: float = 1e-5  # L2 penalty in Adam (CLAM: 1e-5)
    dropout: float = 0.25       # in the attention branches (CLAM: 0.25)

    def __post_init__(self):
        if self.projection == "pca" and self.dim is None:
            raise ValueError("projection 'pca' needs --dim")
        if self.projection == "none" and self.dim is not None:
            raise ValueError("--dim only makes sense with a projection")
        if not 0 <= self.dropout < 1:
            raise ValueError("--dropout must be in [0, 1)")
        if self.weight_decay < 0:
            raise ValueError("--weight-decay must be 0 or positive")
        if self.patience < 0:
            raise ValueError("--patience must be 0 (off) or a positive number of epochs")
        if self.task not in ("binary", "4class", "9class"):
            raise ValueError(f"unknown task {self.task!r}, expected binary, 4class or 9class")

    @property
    def input_dim(self) -> int:
        """Width of the patch embeddings the model will see."""
        if self.projection == "none":
            return ENCODER_DIMS[self.encoder]
        if isinstance(self.dim, int):
            return self.dim
        raise NotImplementedError("dim='id' needs the intrinsic-dimension result")


def save_config(cfg: RunConfig, path: Path) -> None:
    """Write the config as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2))


def load_config(path: Path) -> RunConfig:
    """Read a config back."""
    return RunConfig(**json.loads(path.read_text()))

from __future__ import annotations

from pathlib import Path

from ..config import RunConfig


def evaluate(cfg: RunConfig, dim: int, out: Path) -> None:
    raise NotImplementedError

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Bag:
    """One slide"""

    slide_id: str
    features: torch.Tensor  # (n_patches, d)
    label: int  
    coords: torch.Tensor | None = None  

def collate_single(batch: list[Bag]) -> Bag:
    """Collate for batch_size=1: return the lone Bag as is."""
    (bag,) = batch
    return bag
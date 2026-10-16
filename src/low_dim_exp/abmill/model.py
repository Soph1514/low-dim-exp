"""Attention-based MIL (Ilse et al., 2018)"""

from __future__ import annotations

import torch
from torch import nn


class ABMIL(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden_dim: int = 128) -> None:
        raise NotImplementedError
    
    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError
    

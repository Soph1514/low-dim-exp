"""Attention-based MIL (Ilse et al., 2018)"""

from __future__ import annotations

import torch
from torch import nn


class ABMIL(nn.Module):
    def __init__(self, in_dim: int, attn_dim: int = 128):
        super().__init__()
        self.V = nn.Linear(in_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(in_dim, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # h: (n, in_dim), one row per patch

        projected = self.V(h)                         # (n, attn_dim)   step 2: V h
        squashed = torch.tanh(projected)              # (n, attn_dim)   step 3: tanh
        scores = self.w(squashed)                     # (n, 1)          step 4: one score per patch

        a = torch.softmax(scores, dim=0)              # (n, 1)          step 5: weights add up to 1

        weighted = a * h                              # (n, in_dim)     each patch row scaled by its weight
        z = weighted.sum(dim=0, keepdim=True)         # (1, in_dim)     step 6: add the rows up

        logit = self.classifier(z)                    # (1, 1)          step 7: slide score
        return logit, a


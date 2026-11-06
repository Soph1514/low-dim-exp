"""Attention-based MIL (Ilse et al., 2018)"""

from __future__ import annotations

import torch
from torch import nn


class ABMIL(nn.Module):
    def __init__(self, in_dim: int, attn_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.V = nn.Linear(in_dim, attn_dim)
        self.U = nn.Linear(in_dim, attn_dim)  # gate branch    
        self.w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, h):
        content = torch.tanh(self.V(h))               # (n, L)
        gate = torch.sigmoid(self.U(h))               # (n, L)
        scores = self.w(content * gate)               # (n, 1) 
        a = torch.softmax(scores, dim=0)              # (n, 1) - attention scores 
        z = (a * h).sum(dim=0, keepdim=True)          # (1, M) - slide embedding, patch embeddings weighted by a
        logits = self.classifier(z)                   # (1, num_classes) - raw class scores 

        return logits, a


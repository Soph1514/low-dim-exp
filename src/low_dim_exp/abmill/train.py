import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Run one pass over the loader, updating the model. Returns the mean loss."""
    model.train()
    total = 0.0
    for bag in loader:
        optimizer.zero_grad()
        logit, _ = model(bag.features)
        label = torch.tensor([[bag.label]], dtype=torch.float32)
        loss = loss_fn(logit, label)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)
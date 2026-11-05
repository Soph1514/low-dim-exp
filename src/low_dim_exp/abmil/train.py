import torch, copy
from torch import nn
from torch.utils.data import DataLoader
from low_dim_exp.abmil.evaluate import auc_score, predict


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


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
) -> list[dict]:
    """Train for `epochs`, track valid AUC, and restore the best epoch's weights."""
    best_auc = -1.0
    best_state = None
    history = []

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        probs, labels = predict(model, valid_loader)
        valid_auc = auc_score(probs, labels)

        history.append({"epoch": epoch, "train_loss": train_loss, "valid_auc": valid_auc})
        print(f"epoch {epoch}  loss {train_loss:.4f}  valid auc {valid_auc:.3f}", flush=True)

        if valid_auc > best_auc:
            best_auc = valid_auc
            # save a snapshot of the model's weights 
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return history
import torch, copy
from torch import nn
from torch.utils.data import DataLoader
from low_dim_exp.abmil.evaluate import predict
from low_dim_exp.metrics.classification import auc_score, mean_loss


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
        logits, _ = model(bag.features)
        label = torch.tensor([bag.label])
        loss = loss_fn(logits, label)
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
    """Train for `epochs`, track valid loss and AUC, and restore the best epoch's weights."""
    best_loss = float("inf")   
    best_state = None
    history = []

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        probs, labels, _ = predict(model, valid_loader)
        valid_auc = auc_score(probs, labels)
        valid_loss = mean_loss(probs, labels) 

        history.append({
            "epoch": epoch, 
            "train_loss": train_loss, 
            "valid_loss": valid_loss,
            "valid_auc": valid_auc})
        
        print(
            f"epoch {epoch}  train loss {train_loss:.4f}  "
            f"valid loss {valid_loss:.4f}  valid auc {valid_auc:.3f}",
            flush=True,
        )
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("no epoch had a finite valid loss (epochs=0 or the loss was NaN)")

    for row in history:
        row["is_best"] = int(row["epoch"] == best_epoch)

    model.load_state_dict(best_state)
    return history

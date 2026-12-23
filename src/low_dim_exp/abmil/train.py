import torch, copy
from contextlib import nullcontext
from torch import nn
from torch.utils.data import DataLoader
from low_dim_exp.abmil.evaluate import predict
from low_dim_exp.cli.timing import Stopwatch
from low_dim_exp.metrics.metrics import compute_metrics, mean_loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    watch=None,
) -> float:
    """Run one pass over the loader, updating the model. Returns the mean loss.

    If a Stopwatch is given, it adds up the time of the model work only (copy to the
    device, forward, backward, optimizer step), not the reading of slides from disk.
    """
    model.train()
    # where the model's weights live (cpu, or the GPU on Hypatia)
    device = next(model.parameters()).device
    watch = watch if watch is not None else nullcontext()
    total = 0.0
    for bag in loader:

        with watch: # Python calls watch.__enter__(), clock synchronized 
            optimizer.zero_grad()
            # features are loaded on the cpu, so copy them to the model's device
            logits, _ = model(bag.features.to(device))
            # the label must be on the same device as the logits for the loss
            label = torch.tensor([bag.label], device=device)
            loss = loss_fn(logits, label)
            loss.backward()
            optimizer.step()
        total += loss.item()

        # Python calls watch.__exit__()
    return total / len(loader)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    num_classes: int,
    patience: int = 0,
) -> list[dict]:
    """Train for up to `epochs`, track validation metrics, and restore the best epoch's weights.

    stop once the validation loss has not decreased from its
    lowest value for `patience` epochs in a row.
    """
    best_loss = float("inf")
    best_state = None
    history = []
    epochs_without_improvement = 0

    device = next(model.parameters()).device

    for epoch in range(epochs):
        epoch_watch = Stopwatch(device)       # the whole training pass, disk reads included
        compute_watch = Stopwatch(device)     # only the model work inside it

        with epoch_watch:
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, compute_watch)
        
        valid_watch = Stopwatch(device)       # validation pass, disk reads included
        with valid_watch:
            probs, labels, _ = predict(model, valid_loader)
        valid = compute_metrics(probs, labels, num_classes)
        valid_loss = mean_loss(probs, labels)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "valid_auc": valid["auc"],
            "valid_accuracy": valid["accuracy"],
            "valid_balanced_accuracy": valid["balanced_accuracy"],
            "train_seconds": epoch_watch.seconds,
            "compute_seconds": compute_watch.seconds,
            "valid_seconds": valid_watch.seconds,
        })

        print(
            f"epoch {epoch}  train loss {train_loss:.4f}  valid loss {valid_loss:.4f}  "
            f"auc {valid['auc']:.3f}  acc {valid['accuracy']:.3f}  "
            f"bal acc {valid['balanced_accuracy']:.3f}",
            flush=True,
        )
        # any decrease counts as an improvement
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_epoch = epoch
            # deepcopy model weights
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            print(f"early stopping at epoch {epoch}: no improvement for {patience} epochs "
                  f"(best epoch {best_epoch})", flush=True)
            break

    if best_state is None:
        raise RuntimeError("no epoch had a finite valid loss (epochs=0 or the loss was NaN)")

    for row in history:
        row["is_best"] = int(row["epoch"] == best_epoch)

    # put saved weights back into the model
    model.load_state_dict(best_state)
    return history

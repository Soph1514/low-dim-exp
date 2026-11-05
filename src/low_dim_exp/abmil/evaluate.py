import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score


@torch.no_grad() # doesn't record operations for gradients 
def predict(model: nn.Module, loader: DataLoader) -> tuple[list[float], list[int]]:
    """Run the model over a loader; return each slide's probability and true label."""
    model.eval()
    probs, labels = [], []
    for bag in loader:
        logit, _ = model(bag.features)
        probs.append(torch.sigmoid(logit).item())
        labels.append(bag.label)
    return probs, labels


def auc_score(probs: list[float], labels: list[int]) -> float:
    """Area under the ROC curve for slide probabilities against true labels."""
    return float(roc_auc_score(labels, probs))
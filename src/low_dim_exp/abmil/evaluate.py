import torch
import numpy as np
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, labels, slide_ids = [], [], []
    for bag in loader:
        logits, _ = model(bag.features)
        probs.append(torch.softmax(logits, dim=1).squeeze(0).tolist())  
        labels.append(bag.label)
        slide_ids.append(bag.slide_id)    
    return np.array(probs), np.array(labels), slide_ids

def auc_score(probs, labels):
    # for 2 class classification 
    if probs.shape[1] == 2:
        return roc_auc_score(labels, probs[:, 1])     # P(malignant)
    # for 4, 9 classification
    return roc_auc_score(labels, probs, multi_class="ovr")

def mean_loss(probs, labels):
    """Mean cross-entropy from class probabilities (same as CrossEntropyLoss)."""
    probs = np.clip(probs, 1e-12, 1) # avoids log(0)
    loss = -np.log(probs[np.arange(len(labels)), labels]).mean()

    return float(loss)
import torch
import numpy as np
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, labels = [], []
    for bag in loader:
        logits, _ = model(bag.features)
        probs.append(torch.softmax(logits, dim=1).squeeze(0).tolist())  
        labels.append(bag.label)
    return np.array(probs), np.array(labels)

def auc_score(probs, labels):
    # for 2 class classification 
    if probs.shape[1] == 2:
        return roc_auc_score(labels, probs[:, 1])     # P(malignant)
    # for 4, 9 classification
    return roc_auc_score(labels, probs, multi_class="ovr")
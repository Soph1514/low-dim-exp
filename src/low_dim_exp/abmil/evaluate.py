import torch
import numpy as np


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

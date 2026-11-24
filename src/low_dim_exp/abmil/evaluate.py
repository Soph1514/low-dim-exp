from contextlib import nullcontext

import torch
import numpy as np


@torch.no_grad()
def predict(model, loader, watch=None):
    """Class probabilities for every bag in the loader.

    If a Stopwatch is given, it adds up the time of the model calls only
    (the copy to the device and the forward pass), not the reading of slides from disk.
    """
    model.eval() # switching to evaluation mode
    device = next(model.parameters()).device      # cpu locally, GPU on Hypatia
    watch = watch if watch is not None else nullcontext()
    probs, labels, slide_ids = [], [], []
    for bag in loader:
        with watch:
            # forward pass, returns raw class scores
            logits, _ = model(bag.features.to(device))
            p = torch.softmax(logits, dim=1) # gets class probabilities
        probs.append(p.squeeze(0).tolist())
        labels.append(bag.label)
        slide_ids.append(bag.slide_id)    
    return np.array(probs), np.array(labels), slide_ids

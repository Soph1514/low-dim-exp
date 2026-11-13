import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every random number generator the project uses."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) # seed on CPU 

    # seeds on every GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True # pick the same algorithm for operations 
        torch.backends.cudnn.benchmark = False # do not pick the fastes algorithm 
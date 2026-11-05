import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every random number generator the project uses."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
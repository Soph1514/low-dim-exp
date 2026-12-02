"""Wall-clock timing for a run: a GPU-aware stopwatch and the numbers saved in timing.json."""

import os
import platform
import time
from statistics import median

import torch


class Stopwatch:
    """Adds up how long the code inside `with watch:` takes.

    GPU calls return before the work is finished, so on a GPU we wait for it
    (synchronize) before reading the clock. Without that the times come out far too small.
    """

    def __init__(self, device: torch.device | None = None):
        self.device = device
        self.seconds = 0.0

    def _sync(self) -> None:
        if self.device is not None and self.device.type == "cuda":
            # amkes CPU wait to empty the GPU queue 
            torch.cuda.synchronize(self.device)

    def __enter__(self):
        self._sync() # synchronize before to empty the GPU queue 
        self._start = time.perf_counter() # current time in sec
        return self

    def __exit__(self, *exc) -> None:
        self._sync() # wait until the code block we are measuring is complete
        self.seconds += time.perf_counter() - self._start # passed time


def hardware_info(device: torch.device) -> dict:
    """What the timings were measured on."""
    info = {
        "device": str(device),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def summarise_training(history: list[dict], fit_seconds: float) -> dict:
    """Training times for timing.json, from the per-epoch columns `fit` records."""

    # put all the training times in a list
    train = [row["train_seconds"] for row in history]
    # collect all the model work times (copy to device, forward+backward pass, loss, optimizer)
    compute = sum(row["compute_seconds"] for row in history)
    return {
        "fit_seconds": fit_seconds,   # train_seconds + valid_seconds + a little else (calculations, deepcopy for weights)
        "epochs": len(history),
        "train_seconds": sum(train), # add up all the training times
        "median_epoch_seconds": median(train), # the first epoch is often slower so take median
        "compute_seconds": compute, # model work, training without disk reads = {}
        "data_seconds": sum(train) - compute, # time spent reading slides from disk 
        "valid_seconds": sum(row["valid_seconds"] for row in history), # validation set runs over all epochs
    }

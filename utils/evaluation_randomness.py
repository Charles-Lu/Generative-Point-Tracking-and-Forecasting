"""Replay evaluation randomness without advancing the training random streams."""

from contextlib import contextmanager
import random

import numpy as np
import torch


@contextmanager
def evaluation_rng(seed, device=None):
    if seed is None:
        yield
        return
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = [device.index] if device is not None and device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)

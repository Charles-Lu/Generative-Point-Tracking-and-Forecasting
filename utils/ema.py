"""Exponential moving averages over unique model tensors."""

from itertools import chain

import torch


@torch.no_grad()
def update_ema(model, model_ema, rate=0.9999):
    """Update each parameter and buffer once, including shared submodules."""
    parameters = zip(model_ema.parameters(), model.parameters())
    buffers = zip(model_ema.buffers(), model.buffers())
    for average, value in chain(parameters, buffers):
        if torch.is_floating_point(value):
            average.mul_(rate).add_(value, alpha=1.0 - rate)
        else:
            average.copy_(value)

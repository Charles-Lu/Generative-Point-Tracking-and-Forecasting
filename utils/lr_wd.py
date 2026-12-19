import torch.nn as nn


def param_groups_lr_weight_decay(
        model: nn.Module,
        base_lr,
        weight_decay=0.0,
        no_weight_decay_list=()
):
    no_weight_decay_list = set(no_weight_decay_list)
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # follow weight decay settings in timm, dinov2, and mar
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name or "gamma" in name or "fourier_w" in name or name in no_weight_decay_list:
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {'params': no_decay, 'lr': base_lr, 'weight_decay': 0.},
        {'params': decay, 'lr': base_lr, 'weight_decay': weight_decay},
    ]

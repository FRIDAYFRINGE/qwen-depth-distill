"""layercut: depth-pruned Qwen2.5 recovery via knowledge distillation and CE baselines."""

from layercut.losses import CELoss, KDLoss, ce_loss, kd_losses
from layercut.optim import (
    Muon,
    cosine_lr_multiplier,
    split_adamw_params,
    split_muon_adamw_params,
    zeropower_via_newtonschulz5,
)
from layercut.pruning import DEFAULT_KEPT_LAYERS, count_params, extract_layers

__all__ = [
    "CELoss",
    "DEFAULT_KEPT_LAYERS",
    "KDLoss",
    "Muon",
    "ce_loss",
    "cosine_lr_multiplier",
    "count_params",
    "extract_layers",
    "kd_losses",
    "split_adamw_params",
    "split_muon_adamw_params",
    "zeropower_via_newtonschulz5",
]

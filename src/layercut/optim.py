"""Optimizers, parameter grouping, and learning-rate schedules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(
    grad: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """Approximate the orthogonal polar factor of a 2D gradient via Newton-Schulz."""
    if grad.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if grad.is_cuda else torch.float32
    x = grad.to(work_dtype)
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return x.T if transposed else x


class Muon(torch.optim.Optimizer):
    """Moonlight-style RMS-matched Muon optimizer for 2D transformer projections."""

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.1,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for grp in self.param_groups:
            mom = grp["momentum"]
            lr = grp["lr"]
            wd = grp["weight_decay"]
            for p in grp["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "mom" not in st:
                    st["mom"] = torch.zeros_like(p.grad)
                buf = st["mom"].mul_(mom).add_(p.grad)
                g = p.grad.add(buf, alpha=mom) if grp["nesterov"] else buf
                u = zeropower_via_newtonschulz5(g, steps=grp["ns_steps"])
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                p.mul_(1.0 - lr * wd)
                p.add_(u.to(p.dtype), alpha=-lr * scale)
        return loss


def split_adamw_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split unique trainable parameters into (>=2D weight-decay, <2D no-decay)."""
    decay, no_decay, seen = [], [], set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return decay, no_decay


def split_muon_adamw_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split parameters into (Muon 2D layer matrices, AdamW >=2D, AdamW <2D)."""
    muon_p, adam_2d, adam_1d, seen = [], [], [], set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim == 2 and (".layers." in name or name.startswith("layers.")):
            muon_p.append(p)
        elif p.ndim >= 2:
            adam_2d.append(p)
        else:
            adam_1d.append(p)
    return muon_p, adam_2d, adam_1d


def cosine_lr_multiplier(
    step: int, warmup_steps: int, max_steps: int, lr_floor: float = 0.1
) -> float:
    """Linear warmup followed by cosine decay down to ``lr_floor``."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= max_steps:
        return lr_floor
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    return lr_floor + (1.0 - lr_floor) * 0.5 * (1.0 + math.cos(math.pi * decay_ratio))

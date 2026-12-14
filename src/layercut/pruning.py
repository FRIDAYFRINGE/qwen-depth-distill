"""Depth pruning utilities for transformer decoder stacks."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

DEFAULT_KEPT_LAYERS: tuple[int, ...] = (0, 3, 7, 11, 15, 19, 23)


def extract_layers(model: nn.Module, layer_indices: Sequence[int]) -> nn.Module:
    """Keep only the selected decoder layers in order and update model config.

    Preserves embeddings, final norm, and LM head intact so the student stays
    a drop-in replacement for the teacher's tokenizer and context window.
    """
    indices = list(layer_indices)
    if not indices:
        raise ValueError("layer_indices must be non-empty")

    old_layers = model.model.layers
    n_old = len(old_layers)
    for idx in indices:
        if not (0 <= idx < n_old):
            raise IndexError(f"layer index {idx} out of range for {n_old}-layer model")

    kept = nn.ModuleList([old_layers[i] for i in indices])
    del model.model.layers
    model.model.layers = kept
    model.config.num_hidden_layers = len(indices)

    if hasattr(model.config, "max_window_layers"):
        model.config.max_window_layers = len(indices)
    if hasattr(model.config, "layer_types") and isinstance(model.config.layer_types, list):
        if len(model.config.layer_types) == n_old:
            model.config.layer_types = [model.config.layer_types[i] for i in indices]

    return model


def count_params(model: nn.Module) -> dict[str, int]:
    """Return unique total, embedding, and non-embedding parameter counts."""
    seen: set[int] = set()
    total = 0
    emb = 0
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = p.numel()
        total += n
        if "embed_tokens" in name or "lm_head" in name:
            emb += n
    return {"total": total, "embedding": emb, "non_embedding": total - emb}

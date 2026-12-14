"""Unit tests for depth pruning and parameter counting."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from layercut.pruning import count_params, extract_layers


class _DummyBlock(nn.Module):
    def __init__(self, idx: int):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        nn.init.constant_(self.proj.weight, float(idx))


class _DummyCausalLM(nn.Module):
    def __init__(self, n_layers: int = 8):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, 4)
        self.model.layers = nn.ModuleList([_DummyBlock(i) for i in range(n_layers)])
        self.lm_head = nn.Linear(4, 16, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight  # tied
        self.config = SimpleNamespace(
            num_hidden_layers=n_layers,
            max_window_layers=n_layers,
            layer_types=["full_attention"] * n_layers,
        )


def test_extract_layers_preserves_selected_weights_and_updates_config():
    model = _DummyCausalLM(n_layers=8)
    pruned = extract_layers(model, [0, 3, 7])

    assert len(pruned.model.layers) == 3
    assert pruned.config.num_hidden_layers == 3
    assert pruned.config.max_window_layers == 3
    assert len(pruned.config.layer_types) == 3

    kept_values = [layer.proj.weight[0, 0].item() for layer in pruned.model.layers]
    assert kept_values == [0.0, 3.0, 7.0]


def test_extract_layers_rejects_invalid_indices():
    model = _DummyCausalLM(n_layers=4)
    with pytest.raises(ValueError):
        extract_layers(model, [])
    with pytest.raises(IndexError):
        extract_layers(model, [0, 4])


def test_count_params_handles_tied_embeddings():
    model = _DummyCausalLM(n_layers=4)
    counts = count_params(model)
    assert counts["embedding"] == 16 * 4
    assert counts["non_embedding"] == 4 * 16
    assert counts["total"] == counts["embedding"] + counts["non_embedding"]

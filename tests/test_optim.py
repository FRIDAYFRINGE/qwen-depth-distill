"""Unit tests for Muon, parameter grouping, and cosine LR schedule."""

import pytest
import torch
import torch.nn as nn

from layercut.optim import (
    Muon,
    cosine_lr_multiplier,
    split_adamw_params,
    split_muon_adamw_params,
    zeropower_via_newtonschulz5,
)


@pytest.mark.parametrize("shape", [(8, 8), (12, 6), (6, 12)])
def test_newton_schulz_preserves_shape_and_flattens_spectrum(shape):
    torch.manual_seed(42)
    g = torch.randn(*shape)
    u = zeropower_via_newtonschulz5(g, steps=5)
    assert u.shape == shape
    # Muon's quintic NS polynomial maps singular values into ~[0.5, 1.3] and
    # substantially compresses the condition number vs raw random matrices.
    sv_in = torch.linalg.svdvals(g)
    sv_out = torch.linalg.svdvals(u.float())
    assert sv_out.min() > 0.5 and sv_out.max() < 1.3
    assert (sv_out.max() / sv_out.min()) < (sv_in.max() / sv_in.min())


def test_muon_step_updates_weights_and_tracks_momentum():
    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(8, 6))
    w_before = w.detach().clone()
    opt = Muon([w], lr=1e-2, momentum=0.95, weight_decay=0.1)

    loss = (w**2).sum()
    loss.backward()
    opt.step()

    assert not torch.equal(w.detach(), w_before)
    assert "mom" in opt.state[w]
    assert torch.isfinite(w).all()


def test_param_splitting_deduplicates_tied_embeddings():
    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 8)
            self.lm_head = nn.Linear(8, 32, bias=False)
            self.lm_head.weight = self.embed_tokens.weight  # tied
            self.layers = nn.ModuleList([nn.Linear(8, 8, bias=True)])
            self.norm = nn.LayerNorm(8)

    m = TinyLM()
    decay, no_decay = split_adamw_params(m)
    assert len({id(p) for p in decay + no_decay}) == len(decay) + len(no_decay)
    assert len(decay) == 2  # embed_tokens + layer.weight (lm_head tied)
    assert len(no_decay) == 3  # layer.bias + norm.weight + norm.bias

    muon_p, adam_2d, adam_1d = split_muon_adamw_params(m)
    assert len(muon_p) == 1  # layers.0.weight
    assert len(adam_2d) == 1  # embed_tokens.weight
    assert len(adam_1d) == 3


def test_cosine_lr_multiplier_boundaries():
    assert cosine_lr_multiplier(0, warmup_steps=10, max_steps=100, lr_floor=0.1) == pytest.approx(0.1)
    assert cosine_lr_multiplier(9, warmup_steps=10, max_steps=100, lr_floor=0.1) == pytest.approx(1.0)
    assert cosine_lr_multiplier(10, warmup_steps=10, max_steps=100, lr_floor=0.1) == pytest.approx(1.0)
    mid = cosine_lr_multiplier(55, warmup_steps=10, max_steps=100, lr_floor=0.1)
    assert mid == pytest.approx(0.55)
    assert cosine_lr_multiplier(100, warmup_steps=10, max_steps=100, lr_floor=0.1) == pytest.approx(0.1)
    assert cosine_lr_multiplier(150, warmup_steps=10, max_steps=100, lr_floor=0.1) == pytest.approx(0.1)

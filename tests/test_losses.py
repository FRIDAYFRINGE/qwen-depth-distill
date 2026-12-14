"""Numerical forward and backward verification for chunked KDLoss and CELoss."""

import pytest
import torch
import torch.nn.functional as F

from layercut.losses import ce_loss, kd_losses


def _naive_kd(s_logits: torch.Tensor, t_logits: torch.Tensor, targets: torch.Tensor):
    vocab = s_logits.size(-1)
    s = s_logits.reshape(-1, vocab).float()
    t = t_logits.reshape(-1, vocab).float()
    tgt = targets.reshape(-1)
    lps = F.log_softmax(s, dim=-1)
    lpt = F.log_softmax(t, dim=-1)
    ce = F.nll_loss(lps, tgt, reduction="mean")
    kl = torch.sum(lpt.exp() * (lpt - lps)) / s.size(0)
    return ce, kl


@pytest.mark.parametrize("chunk", [3, 8, 16])
@pytest.mark.parametrize("lam", [0.0, 1.0, 2.5])
def test_kd_loss_matches_naive_forward_and_backward(chunk: int, lam: float):
    torch.manual_seed(0)
    s = torch.randn(2, 5, 37, dtype=torch.float32, requires_grad=True)
    t = torch.randn(2, 5, 37, dtype=torch.float32)
    targets = torch.randint(0, 37, (2, 5))

    s_ref = s.detach().clone().requires_grad_(True)
    ce_ref, kl_ref = _naive_kd(s_ref, t, targets)
    (ce_ref + lam * kl_ref).backward()

    ce, kl = kd_losses(s, t, targets, chunk=chunk)
    (ce + lam * kl).backward()

    assert torch.allclose(ce, ce_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl, kl_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s.grad, s_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("chunk", [3, 10])
def test_ce_loss_matches_naive_forward_and_backward(chunk: int):
    torch.manual_seed(1)
    s = torch.randn(2, 7, 29, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 29, (2, 7))

    s_ref = s.detach().clone().requires_grad_(True)
    ce_ref = F.cross_entropy(s_ref.reshape(-1, 29), targets.reshape(-1))
    ce_ref.backward()

    ce = ce_loss(s, targets, chunk=chunk)
    ce.backward()

    assert torch.allclose(ce, ce_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s.grad, s_ref.grad, atol=1e-5, rtol=1e-5)


def test_kd_loss_bfloat16_accumulates_in_fp32():
    torch.manual_seed(2)
    s = torch.randn(2, 4, 64, dtype=torch.bfloat16, requires_grad=True)
    t = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    targets = torch.randint(0, 64, (2, 4))

    ce, kl = kd_losses(s, t, targets, chunk=3)
    assert ce.dtype == torch.float32
    assert kl.dtype == torch.float32
    (ce + kl).backward()
    assert s.grad is not None and s.grad.dtype == torch.bfloat16
    assert torch.isfinite(s.grad).all()

"""Memory-efficient chunked CE and forward-KL distillation losses.

For large vocabularies (e.g. Qwen2.5's 151,936 rows), materializing full
(N, V) log-softmax tensors plus saved activations for backward causes OOM on
single-GPU setups. These custom autograd Functions stream rows in chunks and
recompute softmaxes analytically in backward so peak memory stays bounded.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_COMPILE = torch.cuda.is_available()


def _maybe_compile(fn):
    return torch.compile(fn, dynamic=False) if _COMPILE else fn


def _acc_dtype(x: torch.Tensor) -> torch.dtype:
    """Use fp32 accumulation for low-precision logits; keep fp32/fp64 unchanged."""
    return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype


@_maybe_compile
def _kd_fwd_chunk(
    s_c: torch.Tensor, t_c: torch.Tensor, tgt_c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    acc = _acc_dtype(s_c)
    lps = F.log_softmax(s_c, dim=-1, dtype=acc)
    lpt = F.log_softmax(t_c, dim=-1, dtype=acc)
    ce = F.nll_loss(lps, tgt_c, reduction="sum")
    kl = torch.sum(lpt.exp() * (lpt - lps))
    return ce, kl


@_maybe_compile
def _kd_bwd_chunk(
    s_c: torch.Tensor,
    t_c: torch.Tensor,
    tgt_c: torch.Tensor,
    g_ce: torch.Tensor,
    g_kl: torch.Tensor,
    n_rows: int,
) -> torch.Tensor:
    acc = _acc_dtype(s_c)
    ps = F.softmax(s_c, dim=-1, dtype=acc)
    pt = F.softmax(t_c, dim=-1, dtype=acc)
    grad = (g_ce + g_kl) * ps - g_kl * pt
    rows = torch.arange(tgt_c.size(0), device=grad.device)
    grad[rows, tgt_c] -= g_ce
    return (grad / n_rows).to(s_c.dtype)


class KDLoss(torch.autograd.Function):
    """Chunked cross-entropy + forward KL(teacher || student) over full vocab."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
        chunk: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(student_logits, teacher_logits, targets)
        ctx.chunk = chunk
        n_rows = student_logits.size(0)
        ce = student_logits.new_zeros((), dtype=_acc_dtype(student_logits))
        kl = student_logits.new_zeros((), dtype=_acc_dtype(student_logits))
        for i in range(0, n_rows, chunk):
            sl = slice(i, i + chunk)
            c, k = _kd_fwd_chunk(student_logits[sl], teacher_logits[sl], targets[sl])
            ce = ce + c
            kl = kl + k
        return ce / n_rows, kl / n_rows

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, g_ce: torch.Tensor, g_kl: torch.Tensor):
        student_logits, teacher_logits, targets = ctx.saved_tensors
        n_rows = student_logits.size(0)
        grad = torch.empty_like(student_logits)
        for i in range(0, n_rows, ctx.chunk):
            sl = slice(i, i + ctx.chunk)
            grad[sl] = _kd_bwd_chunk(
                student_logits[sl], teacher_logits[sl], targets[sl], g_ce, g_kl, n_rows
            )
        return grad, None, None, None


def kd_losses(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (CE, forward KL) with chunked vocabulary softmax."""
    vocab = student_logits.size(-1)
    return KDLoss.apply(
        student_logits.reshape(-1, vocab),
        teacher_logits.reshape(-1, vocab),
        targets.reshape(-1),
        chunk,
    )


@_maybe_compile
def _ce_fwd_chunk(s_c: torch.Tensor, tgt_c: torch.Tensor) -> torch.Tensor:
    lps = F.log_softmax(s_c, dim=-1, dtype=_acc_dtype(s_c))
    return F.nll_loss(lps, tgt_c, reduction="sum")


@_maybe_compile
def _ce_bwd_chunk(
    s_c: torch.Tensor, tgt_c: torch.Tensor, g_ce: torch.Tensor, n_rows: int
) -> torch.Tensor:
    ps = F.softmax(s_c, dim=-1, dtype=_acc_dtype(s_c))
    rows = torch.arange(tgt_c.size(0), device=ps.device)
    ps[rows, tgt_c] -= 1.0
    return (ps * (g_ce / n_rows)).to(s_c.dtype)


class CELoss(torch.autograd.Function):
    """Chunked cross-entropy over full vocabulary without saving (N, V) activations."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        chunk: int = 512,
    ) -> torch.Tensor:
        ctx.save_for_backward(student_logits, targets)
        ctx.chunk = chunk
        n_rows = student_logits.size(0)
        ce = student_logits.new_zeros((), dtype=_acc_dtype(student_logits))
        for i in range(0, n_rows, chunk):
            sl = slice(i, i + chunk)
            ce = ce + _ce_fwd_chunk(student_logits[sl], targets[sl])
        return ce / n_rows

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, g_ce: torch.Tensor):
        student_logits, targets = ctx.saved_tensors
        n_rows = student_logits.size(0)
        grad = torch.empty_like(student_logits)
        for i in range(0, n_rows, ctx.chunk):
            sl = slice(i, i + ctx.chunk)
            grad[sl] = _ce_bwd_chunk(student_logits[sl], targets[sl], g_ce, n_rows)
        return grad, None, None


def ce_loss(
    student_logits: torch.Tensor, targets: torch.Tensor, chunk: int = 512
) -> torch.Tensor:
    """Compute cross-entropy with chunked vocabulary softmax."""
    vocab = student_logits.size(-1)
    return CELoss.apply(student_logits.reshape(-1, vocab), targets.reshape(-1), chunk)

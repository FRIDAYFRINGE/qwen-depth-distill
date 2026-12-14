"""Logits-only knowledge distillation recovery for depth-pruned Qwen2.5-0.5B."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import contextlib
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from layercut.data import get_train_val_files, make_loader
from layercut.losses import kd_losses
from layercut.optim import cosine_lr_multiplier, split_adamw_params
from layercut.pruning import DEFAULT_KEPT_LAYERS, count_params, extract_layers


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Depth-pruned Qwen2.5 KD recovery")
    p.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--layers", default=",".join(map(str, DEFAULT_KEPT_LAYERS)),
                   help="Comma-separated layer indices to keep")
    p.add_argument("--out-dir", default="/workspace/layercut_kd_run")
    p.add_argument("--dataset-name", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--val-shards", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--total-batch-size", type=int, default=131_072)
    p.add_argument("--max-tokens", type=int, default=800_000_000)
    p.add_argument("--max-steps", type=int, default=6100)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--max-lr", type=float, default=1.5e-4)
    p.add_argument("--lr-floor", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=1.0, help="Weight on forward KL term")
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    p.add_argument("--val-batches", type=int, default=5)
    p.add_argument("--val-micro", type=int, default=4)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--gen-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-compile", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    kept_layers = [int(i) for i in args.layers.split(",") if i.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.total_batch_size % (args.batch_size * args.seq_len) != 0:
        raise ValueError(
            f"total_batch_size ({args.total_batch_size}) must be divisible by "
            f"batch_size * seq_len ({args.batch_size * args.seq_len})"
        )
    grad_accum_steps = args.total_batch_size // (args.batch_size * args.seq_len)

    student = AutoModelForCausalLM.from_pretrained(args.model_name, attn_implementation="sdpa")
    student = extract_layers(student, kept_layers)
    teacher = AutoModelForCausalLM.from_pretrained(args.model_name, attn_implementation="sdpa")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    counts = count_params(student)
    print(
        f"student kept layers {kept_layers} | total={counts['total']/1e6:.1f}M "
        f"| non-emb={counts['non_embedding']/1e6:.1f}M | "
        f"B={args.batch_size} accum={grad_accum_steps} tok/step={args.total_batch_size:,}"
    )

    train_files, val_files = get_train_val_files(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        val_shards=args.val_shards,
    )
    train_loader = make_loader(
        "train",
        tokenizer,
        train_files,
        val_files,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_tokens=args.max_tokens,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        dataset_name=args.dataset_name,
    )
    val_loader = make_loader(
        "val",
        tokenizer,
        train_files,
        val_files,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_tokens=args.max_tokens,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        dataset_name=args.dataset_name,
    )
    train_iter = iter(train_loader)

    val_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    _vit = iter(val_loader)
    for _ in range(args.val_batches):
        vx, vy = next(_vit)
        val_cache.append((vx.to(device, non_blocking=True), vy.to(device, non_blocking=True)))
    del _vit

    student.to(device, dtype=torch.float32)
    teacher.to(device, dtype=torch.bfloat16)
    teacher.eval().requires_grad_(False)

    decay_params, non_decay_params = split_adamw_params(student)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": non_decay_params, "weight_decay": 0.0},
        ],
        lr=args.max_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=device.type == "cuda",
    )

    torch.set_float32_matmul_precision("high")
    student_raw = student
    if not args.no_compile and device.type == "cuda":
        student = torch.compile(student)
        teacher = torch.compile(teacher)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_ctx = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if device.type == "cuda"
        else contextlib.nullcontext
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for step in range(args.max_steps):
        if step > 0 and step % args.save_every == 0:
            ckpt = out_dir / f"step{step}"
            student_raw.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)

        if step % args.val_every == 0:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            student.eval()
            val_ce = val_kl = 0.0
            n = 0
            with torch.no_grad(), amp_ctx():
                for vx, vy in val_cache:
                    for j in range(0, vx.size(0), args.val_micro):
                        xb = vx[j : j + args.val_micro]
                        tb = vy[j : j + args.val_micro]
                        ce, kl = kd_losses(student(xb).logits, teacher(xb).logits, tb)
                        val_ce += ce.item()
                        val_kl += kl.item()
                        n += 1
                        del ce, kl
            val_ce /= n
            val_kl /= n
            print(
                f"val ce: {val_ce:.4f} | val kl: {val_kl:.4f} "
                f"| val total: {val_ce + args.lam * val_kl:.4f}"
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.gen_every > 0 and step % args.gen_every == 0:
            student_raw.eval()
            for prompt in ["love", "23*34=", "3+83="]:
                ids = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = student_raw.generate(
                        **ids,
                        max_new_tokens=32,
                        do_sample=True,
                        top_k=50,
                        num_return_sequences=2,
                        use_cache=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                for i, seq in enumerate(out):
                    print(f"[{prompt!r}] sample {i}: {tokenizer.decode(seq, skip_special_tokens=True)}")

        t0 = time.time()
        student.train()
        optimizer.zero_grad(set_to_none=True)
        ce_accum = 0.0
        kl_accum = 0.0

        for _ in range(grad_accum_steps):
            try:
                x, targets = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, targets = next(train_iter)
            x = x.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with amp_ctx():
                logits = student(x).logits
                with torch.no_grad():
                    t_logits = teacher(x).logits
                ce, kl = kd_losses(logits, t_logits, targets)
                loss = (ce + args.lam * kl) / grad_accum_steps

            ce_accum += ce.detach().item() / grad_accum_steps
            kl_accum += kl.detach().item() / grad_accum_steps
            loss.backward()
            del logits, t_logits, ce, kl, loss

        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
        lr = args.max_lr * cosine_lr_multiplier(step, args.warmup_steps, args.max_steps, args.lr_floor)
        for grp in optimizer.param_groups:
            grp["lr"] = lr
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

        dt = (time.time() - t0) * 1000.0
        tok_s = args.total_batch_size / (dt / 1000.0)
        print(
            f"step:{step} | ce: {ce_accum:.4f} | kl: {kl_accum:.4f} "
            f"| total: {ce_accum + args.lam * kl_accum:.4f} | gnorm: {norm:.3f} "
            f"| lr {lr:.4e} | time: {dt:.2f}ms | tok/sec: {tok_s:.2f}"
        )

        if device.type == "cuda" and step % 40 == 0:
            print(
                f"  peak alloc: {torch.cuda.max_memory_allocated()/2**30:.2f} GB | "
                f"reserved: {torch.cuda.max_memory_reserved()/2**30:.2f} GB"
            )
            torch.cuda.reset_peak_memory_stats()

    final_dir = out_dir / "final"
    student_raw.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"saved final checkpoint to {final_dir}")


if __name__ == "__main__":
    main()

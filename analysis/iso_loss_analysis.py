"""Iso-loss token-efficiency analysis: KD (KL to teacher) vs plain CE.

Both runs recover the same pruned model at different batch sizes, so every
comparison here is in TOKENS, not steps. Defaults compare ``ce_muon_460m_partial``
against ``kd_adamw_800m``; pass ``--ce-run ce_muon_800m`` to analyze the full
completed 800M CE+Muon run.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"

DEFAULT_CE_RUN = "ce_muon_460m_partial"
DEFAULT_KD_RUN = "kd_adamw_800m"


def resolve_run_paths(
    ce_run: str = DEFAULT_CE_RUN, kd_run: str = DEFAULT_KD_RUN
) -> tuple[Path, Path, Path, Path]:
    """Return (ce_train, ce_val, kd_train, kd_val) CSV paths for the given run IDs."""
    ce_dir = LOGS_DIR / ce_run
    kd_dir = LOGS_DIR / kd_run
    return (
        ce_dir / "train_logs.csv",
        ce_dir / "val_logs.csv",
        kd_dir / "train_logs.csv",
        kd_dir / "val_logs.csv",
    )


CE_TRAIN, CE_VAL, KD_TRAIN, KD_VAL = resolve_run_paths()


def tokens_per_step(train_csv: Path | str) -> int:
    """Recover tokens/step from time (ms) * tok/sec, taking the modal value."""
    counts: dict[int, int] = {}
    with open(train_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tps = round(float(r["time"]) / 1000.0 * float(r["tok/sec"]))
            tps = int(round(tps / 1024.0) * 1024)
            counts[tps] = counts.get(tps, 0) + 1
    return max(counts, key=counts.get)


def load_val(val_csv: Path | str, tok_per_step: int) -> list[tuple[int, float]]:
    """Return list of (tokens, val_ce), dropping step 0 (no log-x)."""
    out: list[tuple[int, float]] = []
    with open(val_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            step = int(r["step"])
            if step == 0:
                continue
            out.append((step * tok_per_step, float(r["val_ce"])))
    return out


def tokens_at_loss(curve: list[tuple[float, float]], target: float) -> float | None:
    """Tokens needed to first reach ``target`` loss (linear in (loss, log tokens))."""
    prev_t, prev_l = None, None
    for t, l in curve:
        if l <= target:
            if prev_t is None:
                return None
            if prev_l == l:
                return float(t)
            frac = (target - prev_l) / (l - prev_l)
            return math.exp(math.log(prev_t) + frac * (math.log(t) - math.log(prev_t)))
        prev_t, prev_l = t, l
    return None


def loss_at_tokens(curve: list[tuple[float, float]], target_tokens: float) -> float | None:
    """Loss at a given token budget, interpolated linearly in (log tokens, loss)."""
    if target_tokens <= curve[0][0]:
        return None
    for (t0, l0), (t1, l1) in zip(curve, curve[1:]):
        if t0 <= target_tokens <= t1:
            frac = (math.log(target_tokens) - math.log(t0)) / (math.log(t1) - math.log(t0))
            return l0 + frac * (l1 - l0)
    return None


def parse_run_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ce-run", default=DEFAULT_CE_RUN, help="CE run ID under logs/")
    p.add_argument("--kd-run", default=DEFAULT_KD_RUN, help="KD run ID under logs/")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_run_args(argv)
    ce_train, ce_val, kd_train, kd_val = resolve_run_paths(args.ce_run, args.kd_run)

    ce_tps = tokens_per_step(ce_train)
    kd_tps = tokens_per_step(kd_train)
    ce = load_val(ce_val, ce_tps)
    kd = load_val(kd_val, kd_tps)

    print("=" * 72)
    print(f"RUN GEOMETRY   ({args.ce_run} vs {args.kd_run})")
    print("=" * 72)
    for name, tps, c in [("CE", ce_tps, ce), ("KD", kd_tps, kd)]:
        print(
            f"{name}: {tps:,} tok/step | {len(c)} val points | "
            f"{c[-1][0]/1e9:.3f}B tokens total | final val CE {c[-1][1]:.4f}"
        )
    print(
        f"batch-size ratio CE/KD = {ce_tps/kd_tps:.3f}x  "
        f"(a step-matched comparison would be wrong by this factor)"
    )

    hi = min(ce[0][1], kd[0][1])
    lo = max(min(l for _, l in ce), min(l for _, l in kd))
    print()
    print("=" * 72)
    print(f"TASK 1 -- ISO-LOSS TOKEN RATIO, swept over val CE in [{lo:.4f}, {hi:.4f}]")
    print("=" * 72)
    print(f"{'val CE':>8} {'CE tokens':>14} {'KD tokens':>14} {'ratio':>8}")
    print("-" * 72)

    rows = []
    n = 60
    for i in range(n + 1):
        L = hi + (lo - hi) * i / n
        t_ce = tokens_at_loss(ce, L)
        t_kd = tokens_at_loss(kd, L)
        if t_ce is None or t_kd is None:
            continue
        rows.append((L, t_ce, t_kd, t_ce / t_kd))

    for L, t_ce, t_kd, r in rows:
        print(f"{L:8.4f} {t_ce/1e6:13.1f}M {t_kd/1e6:13.1f}M {r:7.2f}x")

    ratios = [r for _, _, _, r in rows]
    print("-" * 72)
    print(
        f"ratio range: {min(ratios):.2f}x -- {max(ratios):.2f}x  "
        f"(mean {sum(ratios)/len(ratios):.2f}x)"
    )

    k = len(rows) // 3
    early = sum(r for *_, r in rows[:k]) / k
    late = sum(r for *_, r in rows[-k:]) / k
    print(f"high-loss third (early training): {early:.2f}x")
    print(f"low-loss third  (late training):  {late:.2f}x")
    print(
        f"drift: {late - early:+.2f}x  -> "
        + (
            "FLAT (single number defensible)"
            if abs(late - early) < 0.15
            else "NOT FLAT -- advantage narrows"
            if late < early
            else "NOT FLAT -- advantage widens"
        )
    )

    print()
    print("At round loss levels:")
    for L in [5.5, 5.0, 4.5, 4.0, 3.8, 3.6, 3.5, 3.4, 3.35, 3.2, 3.15]:
        t_ce, t_kd = tokens_at_loss(ce, L), tokens_at_loss(kd, L)
        if t_ce and t_kd:
            print(
                f"  val CE {L:.2f}: CE {t_ce/1e6:7.1f}M vs KD {t_kd/1e6:6.1f}M "
                f"-> {t_ce/t_kd:.2f}x"
            )

    print()
    print("=" * 72)
    print("TASK 2 -- EARLY PHASE")
    print("=" * 72)
    print("First val checkpoints (raw):")
    print(f"{'':<4} {'KD tokens':>12} {'KD val CE':>10}   {'CE tokens':>12} {'CE val CE':>10}")
    for i in range(5):
        print(
            f"#{i+1:<3} {kd[i][0]/1e6:11.1f}M {kd[i][1]:10.4f}   "
            f"{ce[i][0]/1e6:11.1f}M {ce[i][1]:10.4f}"
        )

    print()
    print("Matched-token comparison (CE interpolated onto KD's token grid):")
    print(f"{'tokens':>10} {'KD val CE':>10} {'CE val CE':>10} {'gap':>8}")
    for t, kd_l in kd[:8]:
        ce_l = loss_at_tokens(ce, t)
        if ce_l is None:
            print(f"{t/1e6:9.1f}M {kd_l:10.4f} {'--':>10} {'(below CE first val pt)':>8}")
        else:
            print(f"{t/1e6:9.1f}M {kd_l:10.4f} {ce_l:10.4f} {ce_l - kd_l:+8.4f}")

    print()
    mid = 4.5
    t_ce_mid, t_kd_mid = tokens_at_loss(ce, mid), tokens_at_loss(kd, mid)
    t_ce_end, t_kd_end = tokens_at_loss(ce, lo), tokens_at_loss(kd, lo)
    if None not in (t_ce_mid, t_kd_mid, t_ce_end, t_kd_end):
        print(
            f"Token surplus CE must spend to reach val CE {mid}:  "
            f"{(t_ce_mid - t_kd_mid)/1e6:.1f}M"
        )
        print(
            f"Token surplus CE must spend to reach val CE {lo:.4f}: "
            f"{(t_ce_end - t_kd_end)/1e6:.1f}M"
        )
        print(
            f"-> {100*(t_ce_mid - t_kd_mid)/(t_ce_end - t_kd_end):.0f}% of the final "
            f"token surplus is already banked by val CE {mid}"
        )

    print()
    print("Marginal (per-band) token ratio -- where the advantage is actually earned:")
    bands = [(hi, 5.0), (5.0, 4.5), (4.5, 4.0), (4.0, 3.7), (3.7, 3.5), (3.5, lo)]
    print(f"{'loss band':>16} {'dCE tokens':>13} {'dKD tokens':>13} {'marginal':>10}")
    for a, b in bands:
        ca, cb = tokens_at_loss(ce, a), tokens_at_loss(ce, b)
        ka, kb = tokens_at_loss(kd, a), tokens_at_loss(kd, b)
        if None in (ca, cb, ka, kb) or kb == ka:
            continue
        print(
            f"{a:6.2f} -> {b:5.2f} {(cb-ca)/1e6:12.1f}M {(kb-ka)/1e6:12.1f}M "
            f"{(cb-ca)/(kb-ka):9.2f}x"
        )

    return ce, kd, rows


if __name__ == "__main__":
    main()

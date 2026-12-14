"""Resolve the early post-pruning recovery phase using per-step train CE."""

from __future__ import annotations

import csv

import numpy as np

from iso_loss_analysis import (
    load_val,
    parse_run_args,
    resolve_run_paths,
    tokens_at_loss,
    tokens_per_step,
)


def load_train_ce(path, tok_per_step):
    T, L = [], []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            step = int(r["step"])
            if step == 0:
                continue
            T.append(step * tok_per_step)
            L.append(float(r["ce"]))
    return np.array(T, float), np.array(L, float)


def rolling_median(x, w):
    out = np.empty_like(x)
    h = w // 2
    for i in range(len(x)):
        out[i] = np.median(x[max(0, i - h) : min(len(x), i + h + 1)])
    return out


def main(argv=None):
    args = parse_run_args(argv)
    ce_train, ce_val, kd_train, kd_val = resolve_run_paths(args.ce_run, args.kd_run)

    ce_tps, kd_tps = tokens_per_step(ce_train), tokens_per_step(kd_train)
    ceT, ceL = load_train_ce(ce_train, ce_tps)
    kdT, kdL = load_train_ce(kd_train, kd_tps)
    ce_val_pts = load_val(ce_val, ce_tps)
    kd_val_pts = load_val(kd_val, kd_tps)

    print("=" * 74)
    print(f"SANITY -- smoothed train CE vs val CE ({args.ce_run} vs {args.kd_run})")
    print("=" * 74)
    ceS, kdS = rolling_median(ceL, 11), rolling_median(kdL, 11)
    print(f"{'tokens':>10} {'CE train':>9} {'CE val':>8} {'  |  '} {'KD train':>9} {'KD val':>8}")
    for i in [0, 1, 3, 7, 15, 30]:
        if i >= len(ce_val_pts) or i >= len(kd_val_pts):
            continue
        ct, cv = ce_val_pts[i]
        kt, kv = kd_val_pts[i]
        ctr = ceS[np.argmin(np.abs(ceT - ct))]
        ktr = kdS[np.argmin(np.abs(kdT - kt))]
        print(f"{ct/1e6:9.1f}M {ctr:9.4f} {cv:8.4f}   |   {ktr:9.4f} {kv:8.4f}   (KD @ {kt/1e6:.1f}M)")

    print()
    print("=" * 74)
    print("INSIDE THE FIRST VAL INTERVAL (smoothed train CE, w=5)")
    print("=" * 74)
    ceS5, kdS5 = rolling_median(ceL, 5), rolling_median(kdL, 5)
    print(f"{'step':>5} {'CE tokens':>11} {'CE ce':>8}   {'KD tokens':>11} {'KD ce':>8}")
    for s in [1, 2, 3, 5, 8, 12, 18, 25, 35, 50]:
        i, j = s - 1, s - 1
        print(
            f"{s:5d} {ceT[i]/1e6:10.2f}M {ceS5[i]:8.4f}   "
            f"{kdT[j]/1e6:10.2f}M {kdS5[j]:8.4f}"
        )

    print()
    print("=" * 74)
    print("ISO-LOSS RATIO FROM TRAIN CE -- resolves the early phase")
    print("=" * 74)
    ce_curve = list(zip(ceT, ceS5))
    kd_curve = list(zip(kdT, kdS5))
    print(f"{'train CE':>9} {'CE tokens':>12} {'KD tokens':>12} {'ratio':>8}")
    print("-" * 74)
    early_rows = []
    for L in [12.0, 10.0, 9.0, 8.0, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.2, 4.0, 3.8, 3.6, 3.45]:
        tc, tk = tokens_at_loss(ce_curve, L), tokens_at_loss(kd_curve, L)
        if tc is None or tk is None:
            continue
        early_rows.append((L, tc, tk, tc / tk))
        print(f"{L:9.2f} {tc/1e6:11.2f}M {tk/1e6:11.2f}M {tc/tk:7.2f}x")

    print("-" * 74)
    very_early = [r for L, _, _, r in early_rows if L >= 7.0]
    later = [r for L, _, _, r in early_rows if L <= 4.5]
    if very_early:
        print(f"very early (train CE >= 7.0):  mean {np.mean(very_early):.2f}x")
    if later:
        print(f"later      (train CE <= 4.5):  mean {np.mean(later):.2f}x")

    print()
    print("=" * 74)
    print("RECOVERY-PHASE COST")
    print("=" * 74)
    for label, curve, tps in [("CE", ce_curve, ce_tps), ("KD", kd_curve, kd_tps)]:
        t8 = tokens_at_loss(curve, 8.0)
        t6 = tokens_at_loss(curve, 6.0)
        print(
            f"{label}: reaches train CE 8.0 at {t8/1e6:6.2f}M tokens "
            f"({t8/tps:5.1f} steps), 6.0 at {t6/1e6:6.2f}M ({t6/tps:5.1f} steps)"
        )

    print()
    print("KD auxiliary KL term (teacher-student divergence):")
    with open(kd_val, encoding="utf-8") as f:
        vr = list(csv.DictReader(f))
    for i in [0, 1, 2, 3, 5, 10, 20, 60, 120]:
        if i < len(vr):
            r = vr[i]
            print(
                f"  step {int(r['step']):5d} "
                f"({int(r['step'])*kd_tps/1e6:7.1f}M tok): "
                f"val_kl {float(r['val_kl']):7.4f}  val_ce {float(r['val_ce']):7.4f}"
            )


if __name__ == "__main__":
    main()

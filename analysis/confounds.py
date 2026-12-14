"""Audit of recipe differences and LR schedule positions between CE and KD runs."""

from __future__ import annotations

import csv

from iso_loss_analysis import (
    load_val,
    parse_run_args,
    resolve_run_paths,
    tokens_at_loss,
    tokens_per_step,
)

CE_PEAK_MUON, KD_PEAK = 2e-3, 1.5e-4


def lr_at_step(train_csv, col, step):
    with open(train_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["step"]) >= step:
                return float(r[col])
    return None


def main(argv=None):
    args = parse_run_args(argv)
    ce_train, ce_val, kd_train, kd_val = resolve_run_paths(args.ce_run, args.kd_run)

    ce_tps, kd_tps = tokens_per_step(ce_train), tokens_per_step(kd_train)
    ce, kd = load_val(ce_val, ce_tps), load_val(kd_val, kd_tps)

    with open(ce_train, encoding="utf-8") as f:
        ce_rows = list(csv.DictReader(f))
    with open(kd_train, encoding="utf-8") as f:
        kd_rows = list(csv.DictReader(f))

    ce_last_step = int(ce_rows[-1]["step"])
    kd_last_step = int(kd_rows[-1]["step"])
    ce_lr_col = "lr_muon" if "lr_muon" in ce_rows[0] else "lr"
    ce_peak = max(float(r[ce_lr_col]) for r in ce_rows)
    kd_peak = max(float(r["lr"]) for r in kd_rows)
    ce_end_frac = float(ce_rows[-1][ce_lr_col]) / ce_peak
    kd_end_frac = float(kd_rows[-1]["lr"]) / kd_peak

    print("=" * 78)
    print(f"RECIPE DIFFERENCES   ({args.ce_run} vs {args.kd_run})")
    print("=" * 78)
    rows = [
        ("objective", "CE", "CE + KL to teacher"),
        ("tokens/step", f"{ce_tps:,}", f"{kd_tps:,}"),
        ("optimizer", "Muon (2e-3) + AdamW (1.5e-4)" if ce_lr_col == "lr_muon" else "AdamW", "AdamW only (1.5e-4)"),
        ("last logged step", f"{ce_last_step:,}", f"{kd_last_step:,}"),
        ("LR at last step", f"{100*ce_end_frac:.0f}% of peak", f"{100*kd_end_frac:.0f}% of peak"),
        ("total tokens", f"{(ce_last_step+1)*ce_tps/1e6:.1f}M", f"{(kd_last_step+1)*kd_tps/1e6:.1f}M"),
        ("final val CE", f"{ce[-1][1]:.4f}", f"{kd[-1][1]:.4f}"),
    ]
    w = max(len(a) for a, _, _ in rows)
    print(f"{'':<{w}}   {'CE run':<30} {'KD run'}")
    print("-" * 78)
    for a, b, c in rows:
        print(f"{a:<{w}}   {b:<30} {c}")

    print()
    print("=" * 78)
    print("SCHEDULE POSITION AT EACH ISO-LOSS COMPARISON POINT")
    print("=" * 78)
    print(f"{'val CE':>7} | {'CE step':>8} {'lr/peak':>8} | {'KD step':>8} {'lr/peak':>8} | {'ratio':>6}")
    print("-" * 78)
    for L in [5.5, 5.0, 4.5, 4.0, 3.7, 3.5, 3.4, 3.35, 3.2]:
        a, c = tokens_at_loss(ce, L), tokens_at_loss(kd, L)
        if not (a and c):
            continue
        s_ce, s_kd = int(a / ce_tps), int(c / kd_tps)
        ce_lr = lr_at_step(ce_train, ce_lr_col, s_ce)
        kd_lr = lr_at_step(kd_train, "lr", s_kd)
        if ce_lr is None or kd_lr is None:
            continue
        print(f"{L:7.2f} | {s_ce:8d} {ce_lr/ce_peak:8.2f} | {s_kd:8d} {kd_lr/kd_peak:8.2f} | {a/c:5.2f}x")

    print()
    print("=" * 78)
    print("NET EFFECT ON THE RATIO -- direction of each confound")
    print("=" * 78)
    print(
        f"  batch size  : KD's batch is {ce_tps/kd_tps:.2f}x SMALLER -> more optimizer steps/token.\n"
        f"                Below critical batch size this raises token efficiency => INFLATES KD."
    )
    print(
        "  optimizer   : CE run gets Muon on every transformer matrix; KD run is AdamW-only.\n"
        "                Muon is the stronger optimizer here                     => DEFLATES KD."
    )
    print(
        "  annealing   : Affects points where the two runs sit at different cosine fractions.\n"
        "  Because batch size and optimizer oppose, this compares two recipes, not KL alone."
    )


if __name__ == "__main__":
    main()

"""Smooth-fit cross-check for the iso-loss ratio.

Fits L(T) = E + A * T^(-alpha) to each run and checks whether grid-interpolation
bias explains the sawtooth in the raw iso-loss ratio.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from iso_loss_analysis import (
    load_val,
    parse_run_args,
    resolve_run_paths,
    tokens_at_loss,
    tokens_per_step,
)


def law(T, E, A, alpha):
    return E + A * np.power(T, -alpha)


def fit(curve, label):
    T = np.array([t for t, _ in curve], dtype=float)
    L = np.array([l for _, l in curve], dtype=float)
    Tm = T / 1e6
    best, best_sse = None, np.inf
    for E0 in [0.0, 1.0, 2.0, 2.5, 3.0]:
        for a0 in [0.2, 0.35, 0.5, 0.8]:
            try:
                p, _ = curve_fit(
                    law,
                    Tm,
                    L,
                    p0=[E0, 10.0, a0],
                    bounds=([0.0, 1e-6, 0.01], [min(L) - 1e-6, 1e6, 3.0]),
                    maxfev=200000,
                )
            except Exception:
                continue
            sse = float(np.sum((law(Tm, *p) - L) ** 2))
            if sse < best_sse:
                best, best_sse = p, sse
    E, A, alpha = best
    resid = law(Tm, *best) - L
    rmse = float(np.sqrt(np.mean(resid**2)))
    print(
        f"{label}: E={E:.4f}  A={A:.4f}  alpha={alpha:.4f}   "
        f"RMSE={rmse:.5f} nats  max|resid|={np.max(np.abs(resid)):.5f}"
    )
    return E, A, alpha


def tokens_at(E, A, alpha, L):
    """Invert the scaling law: tokens (in 1e6) to reach loss L."""
    if L <= E:
        return None
    return ((L - E) / A) ** (-1.0 / alpha)


def main(argv=None):
    args = parse_run_args(argv)
    ce_train, ce_val, kd_train, kd_val = resolve_run_paths(args.ce_run, args.kd_run)

    ce = load_val(ce_val, tokens_per_step(ce_train))
    kd = load_val(kd_val, tokens_per_step(kd_train))

    print("=" * 72)
    print(f"SCALING-LAW FITS ({args.ce_run} vs {args.kd_run})")
    print("L(T) = E + A * T^(-alpha),  T in millions of tokens")
    print("=" * 72)
    ce_p = fit(ce, "CE")
    kd_p = fit(kd, "KD")

    print()
    print(
        f"irreducible-loss gap: CE E={ce_p[0]:.4f} vs KD E={kd_p[0]:.4f} "
        f"({ce_p[0] - kd_p[0]:+.4f})"
    )
    print(
        f"exponent:             CE alpha={ce_p[2]:.4f} vs KD alpha={kd_p[2]:.4f} "
        f"({ce_p[2] - kd_p[2]:+.4f})"
    )
    print("  (equal alpha + different A => constant ratio; different alpha => drift)")

    if abs(ce_p[2] - kd_p[2]) < 0.05:
        a = 0.5 * (ce_p[2] + kd_p[2])
        print(
            f"  exponents match within 0.05 -> implied constant ratio "
            f"{(ce_p[1]/kd_p[1])**(1/a):.2f}x"
        )

    hi = min(ce[0][1], kd[0][1])
    lo = max(min(l for _, l in ce), min(l for _, l in kd))

    print()
    print("=" * 72)
    print("FIT-BASED ISO-LOSS RATIO")
    print("=" * 72)
    print(f"{'val CE':>8} {'CE tokens':>13} {'KD tokens':>13} {'ratio':>8}")
    print("-" * 72)
    rows = []
    for i in range(31):
        L = hi + (lo - hi) * i / 30
        tc, tk = tokens_at(*ce_p, L), tokens_at(*kd_p, L)
        if tc is None or tk is None:
            continue
        rows.append((L, tc, tk, tc / tk))
        print(f"{L:8.4f} {tc:12.1f}M {tk:12.1f}M {tc/tk:7.2f}x")

    ratios = [r for *_, r in rows]
    print("-" * 72)
    print(
        f"ratio range {min(ratios):.2f}x -- {max(ratios):.2f}x, "
        f"mean {sum(ratios)/len(ratios):.2f}x"
    )
    k = len(rows) // 3
    early = sum(r for *_, r in rows[:k]) / k
    late = sum(r for *_, r in rows[-k:]) / k
    print(
        f"high-loss third {early:.2f}x  ->  low-loss third {late:.2f}x   "
        f"(drift {late-early:+.2f}x)"
    )

    print()
    print("=" * 72)
    print("GRID-BIAS CHECK: raw sweep with KD downsampled to CE's val spacing")
    print("=" * 72)
    kd_coarse = kd[1::2]
    for L in [5.5, 5.0, 4.5, 4.0, 3.7, 3.5, 3.4, 3.2]:
        tc = tokens_at_loss(ce, L)
        tk_full = tokens_at_loss(kd, L)
        tk_coarse = tokens_at_loss(kd_coarse, L)
        fit_c, fit_k = tokens_at(*ce_p, L), tokens_at(*kd_p, L)
        if None in (tc, tk_full, tk_coarse, fit_c, fit_k):
            continue
        print(
            f"  L={L:.2f}: ratio full-grid {tc/tk_full:.2f}x | "
            f"KD-downsampled {tc/tk_coarse:.2f}x | fit {fit_c/fit_k:.2f}x"
        )

    return ce, kd, ce_p, kd_p


if __name__ == "__main__":
    main()

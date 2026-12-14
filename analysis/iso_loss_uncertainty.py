"""Parametric bootstrap error bars and drift test on the iso-loss ratio."""

from __future__ import annotations

import numpy as np

from iso_loss_analysis import (
    load_val,
    parse_run_args,
    resolve_run_paths,
    tokens_at_loss,
    tokens_per_step,
)

RNG = np.random.default_rng(0)
NBOOT = 2000


def cubic_smoother(curve, deg=3):
    """Fit L = poly(log10 T). No asymptote imposed -> safe near the floor."""
    T = np.array([t for t, _ in curve], float)
    L = np.array([l for _, l in curve], float)
    c = np.polyfit(np.log10(T), L, deg)
    resid = np.polyval(c, np.log10(T)) - L
    return c, float(np.sqrt(np.mean(resid**2)))


def invert_poly(c, L, lo_log, hi_log):
    """Smallest T in [lo,hi] with poly(log10 T) = L, by grid interpolation."""
    xs = np.linspace(lo_log, hi_log, 20000)
    ys = np.polyval(c, xs)
    below = np.where(ys <= L)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    i = below[0]
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    if y0 == y1:
        return 10**x1
    return 10 ** (x0 + (L - y0) / (y1 - y0) * (x1 - x0))


def main(argv=None):
    args = parse_run_args(argv)
    ce_train, ce_val, kd_train, kd_val = resolve_run_paths(args.ce_run, args.kd_run)

    ce = load_val(ce_val, tokens_per_step(ce_train))
    kd = load_val(kd_val, tokens_per_step(kd_train))

    print("=" * 74)
    print(f"VAL-NOISE SCALE ({args.ce_run} vs {args.kd_run})")
    print("=" * 74)
    c_ce, s_ce = cubic_smoother(ce)
    c_kd, s_kd = cubic_smoother(kd)
    print(f"CE: residual RMSE {s_ce:.5f} nats over {len(ce)} points")
    print(f"KD: residual RMSE {s_kd:.5f} nats over {len(kd)} points")

    hi = min(ce[0][1], kd[0][1])
    lo = max(min(l for _, l in ce), min(l for _, l in kd))
    levels = np.linspace(hi, lo, 40)

    print()
    print("=" * 74)
    print(f"BOOTSTRAP ({NBOOT} replicates, gaussian val noise) -- RAW FIRST-CROSSING SWEEP")
    print("=" * 74)
    ce_T = np.array([t for t, _ in ce])
    ce_L = np.array([l for _, l in ce])
    kd_T = np.array([t for t, _ in kd])
    kd_L = np.array([l for _, l in kd])

    boot = np.full((NBOOT, len(levels)), np.nan)
    for b in range(NBOOT):
        cL = ce_L + RNG.normal(0, s_ce, len(ce_L))
        kL = kd_L + RNG.normal(0, s_kd, len(kd_L))
        cc = list(zip(ce_T, cL))
        kk = list(zip(kd_T, kL))
        for j, L in enumerate(levels):
            tc, tk = tokens_at_loss(cc, L), tokens_at_loss(kk, L)
            if tc and tk:
                boot[b, j] = tc / tk

    print(f"{'val CE':>8} {'point':>7} {'  2.5%':>7} {' 97.5%':>7} {'width':>7}")
    print("-" * 74)
    keep = []
    for j, L in enumerate(levels):
        col = boot[:, j]
        col = col[~np.isnan(col)]
        if len(col) < NBOOT * 0.9:
            continue
        tc, tk = tokens_at_loss(ce, L), tokens_at_loss(kd, L)
        if not (tc and tk):
            continue
        p = tc / tk
        q1, q2 = np.percentile(col, [2.5, 97.5])
        keep.append((L, p, q1, q2))
        print(f"{L:8.4f} {p:6.2f}x {q1:6.2f}x {q2:6.2f}x {q2-q1:6.2f}")

    print("-" * 74)
    widths = [q2 - q1 for *_, q1, q2 in keep]
    print(
        f"median 95% CI width: {np.median(widths):.2f}x   "
        f"(low-loss quartile: {np.median(widths[-len(widths)//4:]):.2f}x)"
    )

    k = len(keep) // 3
    hi_third = np.nanmean(boot[:, :k], axis=1)
    lo_third = np.nanmean(boot[:, -k:], axis=1)
    drift = lo_third - hi_third
    drift = drift[~np.isnan(drift)]
    print()
    print("DRIFT TEST  (low-loss third mean) - (high-loss third mean):")
    print(
        f"  point estimate {np.mean(drift):+.2f}x   "
        f"95% CI [{np.percentile(drift,2.5):+.2f}, {np.percentile(drift,97.5):+.2f}]"
    )
    frac = float(np.mean(drift > 0))
    print(f"  P(drift > 0) = {frac:.3f}")
    verdict = (
        "FLAT within noise -- a single number is defensible"
        if np.percentile(drift, 2.5) < 0 < np.percentile(drift, 97.5)
        else "SIGNIFICANT drift"
    )
    print(f"  -> {verdict}")

    print()
    print("=" * 74)
    print("SMOOTHER COMPARISON at round loss levels")
    print("=" * 74)
    lo_log_ce, hi_log_ce = np.log10(ce_T[0]), np.log10(ce_T[-1])
    lo_log_kd, hi_log_kd = np.log10(kd_T[0]), np.log10(kd_T[-1])
    print(f"{'L':>6} {'raw':>8} {'cubic':>8} {'boot 95% CI':>18}")
    for L in [5.5, 5.0, 4.5, 4.0, 3.7, 3.5, 3.4, 3.35, 3.2]:
        tc, tk = tokens_at_loss(ce, L), tokens_at_loss(kd, L)
        pc = invert_poly(c_ce, L, lo_log_ce, hi_log_ce)
        pk = invert_poly(c_kd, L, lo_log_kd, hi_log_kd)
        if not (tc and tk and pc and pk):
            continue
        col = []
        for _ in range(400):
            cL = ce_L + RNG.normal(0, s_ce, len(ce_L))
            kL = kd_L + RNG.normal(0, s_kd, len(kd_L))
            a = tokens_at_loss(list(zip(ce_T, cL)), L)
            c2 = tokens_at_loss(list(zip(kd_T, kL)), L)
            if a and c2:
                col.append(a / c2)
        q1, q2 = np.percentile(col, [2.5, 97.5])
        print(f"{L:6.2f} {tc/tk:7.2f}x {pc/pk:7.2f}x   [{q1:5.2f}, {q2:5.2f}]")

    pts = np.array([p for _, p, _, _ in keep])
    print()
    print(
        f"HEADLINE: mean iso-loss ratio over the resolvable range "
        f"[{lo:.2f}, {hi:.2f}] = {pts.mean():.2f}x"
    )
    allboot = np.nanmean(boot, axis=1)
    allboot = allboot[~np.isnan(allboot)]
    print(
        f"          bootstrap 95% CI on that mean: "
        f"[{np.percentile(allboot,2.5):.2f}x, {np.percentile(allboot,97.5):.2f}x]"
    )


if __name__ == "__main__":
    main()

"""Build the token-efficiency figure: KD vs CE recovery of a pruned model.

Writes light and dark PNGs to ``figures/token_efficiency_{light,dark}.png``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from early_phase import load_train_ce, rolling_median
from iso_loss_analysis import (
    REPO_ROOT,
    load_val,
    parse_run_args,
    resolve_run_paths,
    tokens_at_loss,
    tokens_per_step,
)

NBOOT = 1500
GAP_LEVELS = [5.0, 4.0, 3.5]

THEMES = {
    "light": dict(
        surface="#fcfcfb",
        ink="#0b0b0b",
        ink2="#52514e",
        ink3="#8a8880",
        grid="#e3e2dd",
        ce="#2a78d6",
        kd="#eb6834",
        band="#eb6834",
    ),
    "dark": dict(
        surface="#1a1a19",
        ink="#ffffff",
        ink2="#c3c2b7",
        ink3="#8a8880",
        grid="#333331",
        ce="#3987e5",
        kd="#d95926",
        band="#d95926",
    ),
}


def money(x, _pos=None):
    if x >= 1e9:
        v = x / 1e9
        return f"{v:.0f}B" if abs(v - round(v)) < 0.05 else f"{v:.1f}B"
    if x >= 1e6:
        v = x / 1e6
        return f"{v:.0f}M" if abs(v - round(v)) < 0.05 else f"{v:.1f}M"
    return f"{x:.0f}"


def compute(ce_run: str, kd_run: str):
    ce_train, ce_val, kd_train, kd_val = resolve_run_paths(ce_run, kd_run)
    ce_tps, kd_tps = tokens_per_step(ce_train), tokens_per_step(kd_train)
    ce = load_val(ce_val, ce_tps)
    kd = load_val(kd_val, kd_tps)

    hi = min(ce[0][1], kd[0][1])
    lo = max(min(l for _, l in ce), min(l for _, l in kd))
    levels = np.linspace(hi, lo, 45)

    ce_T = np.array([t for t, _ in ce])
    ce_L = np.array([l for _, l in ce])
    kd_T = np.array([t for t, _ in kd])
    kd_L = np.array([l for _, l in kd])

    cache = REPO_ROOT / "analysis" / f"_bootstrap_cache_{ce_run}.npz"
    if cache.exists():
        z = np.load(cache)
        levels, point, lo_b, hi_b = z["levels"], z["point"], z["lo"], z["hi"]
    else:
        s_ce = float(
            np.sqrt(np.mean((np.polyval(np.polyfit(np.log10(ce_T), ce_L, 3), np.log10(ce_T)) - ce_L) ** 2))
        )
        s_kd = float(
            np.sqrt(np.mean((np.polyval(np.polyfit(np.log10(kd_T), kd_L, 3), np.log10(kd_T)) - kd_L) ** 2))
        )
        rng = np.random.default_rng(0)
        boot = np.full((NBOOT, len(levels)), np.nan)
        for b in range(NBOOT):
            cc = list(zip(ce_T, ce_L + rng.normal(0, s_ce, len(ce_L))))
            kk = list(zip(kd_T, kd_L + rng.normal(0, s_kd, len(kd_L))))
            for j, L in enumerate(levels):
                a, c = tokens_at_loss(cc, L), tokens_at_loss(kk, L)
                if a and c:
                    boot[b, j] = a / c
        point = np.array(
            [
                (lambda a, c: a / c if a and c else np.nan)(
                    tokens_at_loss(ce, L), tokens_at_loss(kd, L)
                )
                for L in levels
            ]
        )
        lo_b = np.nanpercentile(boot, 2.5, axis=0)
        hi_b = np.nanpercentile(boot, 97.5, axis=0)
        np.savez(cache, levels=levels, point=point, lo=lo_b, hi=hi_b)

    tT_ce, tL_ce = load_train_ce(ce_train, ce_tps)
    tT_kd, tL_kd = load_train_ce(kd_train, kd_tps)
    tc = list(zip(tT_ce, rolling_median(tL_ce, 5)))
    tk = list(zip(tT_kd, rolling_median(tL_kd, 5)))
    tr_L, tr_R = [], []
    for L in np.linspace(9.0, 4.4, 40):
        a, c = tokens_at_loss(tc, L), tokens_at_loss(tk, L)
        if a and c:
            tr_L.append(L)
            tr_R.append(a / c)

    return ce, kd, levels, point, lo_b, hi_b, np.array(tr_L), np.array(tr_R), ce_tps, kd_tps


def draw(theme_name, ce, kd, levels, point, lo_b, hi_b, tr_L, tr_R, ce_tps, kd_tps):
    t = THEMES[theme_name]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.32, 1], "wspace": 0.26}
    )
    fig.patch.set_facecolor(t["surface"])

    for ax in (ax1, ax2):
        ax.set_facecolor(t["surface"])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(t["grid"])
        ax.spines["bottom"].set_linewidth(1)
        ax.tick_params(colors=t["ink2"], labelsize=10, length=0)
        ax.grid(True, which="major", color=t["grid"], lw=0.9, alpha=0.9)
        ax.set_axisbelow(True)

    ceT = [x for x, _ in ce]
    ceL = [y for _, y in ce]
    kdT = [x for x, _ in kd]
    kdL = [y for _, y in kd]

    ax1.set_xscale("log")
    ax1.plot(kdT, kdL, color=t["kd"], lw=2, solid_capstyle="round", zorder=4)
    ax1.plot(ceT, ceL, color=t["ce"], lw=2, solid_capstyle="round", zorder=4)

    for L in GAP_LEVELS:
        a, c = tokens_at_loss(ce, L), tokens_at_loss(kd, L)
        if not (a and c):
            continue
        ax1.plot([c, a], [L, L], color=t["ink3"], lw=1.1, ls=(0, (4, 3)), zorder=3)
        for x in (c, a):
            ax1.plot([x], [L], marker="|", ms=7, color=t["ink3"], mew=1.4, zorder=3)
        halo = dict(facecolor=t["surface"], edgecolor="none", pad=1.6, alpha=0.88)
        ax1.annotate(
            f"{a/c:.2f}×",
            xy=(np.sqrt(a * c), L),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=t["ink"],
            fontsize=10.5,
            fontweight="bold",
            bbox=halo,
            zorder=7,
        )
        ax1.annotate(
            f"{money(c)} → {money(a)}",
            xy=(np.sqrt(a * c), L),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=t["ink3"],
            fontsize=8.5,
            bbox=halo,
            zorder=7,
        )

    for T, L, col, name in [(kdT, kdL, t["kd"], "KD (KL to teacher)"), (ceT, ceL, t["ce"], "CE only")]:
        ax1.plot([T[-1]], [L[-1]], marker="o", ms=6, color=col, mec=t["surface"], mew=1.6, zorder=6)
        ax1.annotate(
            name,
            xy=(T[-1], L[-1]),
            xytext=(9, -1),
            textcoords="offset points",
            va="center",
            ha="left",
            color=t["ink"],
            fontsize=10,
            fontweight="medium",
            zorder=6,
        )

    ax1.set_xlim(5e6, 3.4e9)
    ax1.set_ylim(3.0, 6.35)
    ax1.xaxis.set_major_formatter(FuncFormatter(money))
    ax1.set_xlabel("training tokens (log scale)", color=t["ink2"], fontsize=10.5, labelpad=8)
    ax1.set_ylabel("validation cross-entropy (nats)", color=t["ink2"], fontsize=10.5, labelpad=8)
    ax1.set_title(
        "The KD run reaches any loss level on ~2.3× fewer tokens",
        color=t["ink"],
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=14,
    )

    leg = ax1.legend(
        handles=[
            Line2D([], [], color=t["kd"], lw=2, label="KD (KL to teacher)"),
            Line2D([], [], color=t["ce"], lw=2, label="CE only"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=9.5,
        handlelength=1.6,
        borderpad=0.2,
    )
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])

    m = ~np.isnan(point)
    mean_r = float(np.nanmean(point))
    ax2.fill_between(levels[m], lo_b[m], hi_b[m], color=t["band"], alpha=0.16, lw=0, zorder=2)
    ax2.plot(levels[m], point[m], color=t["kd"], lw=2, solid_capstyle="round", zorder=4)
    ax2.plot(tr_L, tr_R, color=t["ink3"], lw=1.6, ls=(0, (5, 3)), zorder=3)

    vlo, vhi = float(np.nanmin(levels[m])), float(np.nanmax(levels[m]))
    ax2.plot([vhi, vlo], [mean_r, mean_r], color=t["ink3"], lw=1, ls=(0, (2, 3)), zorder=1)
    ax2.annotate(
        f"mean {mean_r:.2f}×",
        xy=(vhi, mean_r),
        xytext=(4, 5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=t["ink3"],
        fontsize=8.8,
        zorder=6,
        bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.4, alpha=0.88),
    )

    ax2.annotate(
        "from per-step train CE\n(resolves the early phase)",
        xy=(8.45, 2.02),
        ha="center",
        va="bottom",
        color=t["ink2"],
        fontsize=8.8,
        linespacing=1.35,
    )
    ax2.annotate(
        "from val CE\n(95% bootstrap band)",
        xy=(5.3, 2.84),
        ha="center",
        va="top",
        color=t["ink"],
        fontsize=8.8,
        linespacing=1.35,
    )

    ax2.set_xlim(9.3, 3.25)
    ax2.set_ylim(1.0, 3.15)
    ax2.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax2.set_xticks([9, 8, 7, 6, 5, 4])
    ax2.set_xlabel("loss level reached (nats)  →  training progresses", color=t["ink2"], fontsize=10.5, labelpad=8)
    ax2.set_ylabel("token ratio  CE / KD  at equal loss", color=t["ink2"], fontsize=10.5, labelpad=8)
    ax2.set_title(
        "The advantage grows, then plateaus near 2.4×",
        color=t["ink"],
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}×"))

    fig.text(
        0.008,
        0.052,
        f"Both runs recover the same pruned model. Compared in tokens, not steps: "
        f"CE {ce_tps:,} tok/step vs KD {kd_tps:,} tok/step ({ce_tps/kd_tps:.2f}×). "
        f"Dashed line uses smoothed per-step train CE, which tracks val CE to within 0.03 nats.",
        color=t["ink3"],
        fontsize=8.6,
        ha="left",
        va="bottom",
    )
    fig.text(
        0.008,
        0.014,
        "The runs also differ in batch size (favours KD), optimizer — Muon+AdamW vs AdamW-only "
        "(favours CE) — and annealing, so this compares two recipes, not the KL term alone.",
        color=t["ink3"],
        fontsize=8.6,
        ha="left",
        va="bottom",
    )

    fig.subplots_adjust(left=0.058, right=0.995, top=0.875, bottom=0.185)
    out = REPO_ROOT / "figures" / f"token_efficiency_{theme_name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    print("wrote", out)


def main(argv=None):
    args = parse_run_args(argv)
    data = compute(args.ce_run, args.kd_run)
    draw("light", *data)
    draw("dark", *data)


if __name__ == "__main__":
    main()

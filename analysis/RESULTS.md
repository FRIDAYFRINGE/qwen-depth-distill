# KD vs CE Baseline: Token Efficiency, Confounds, and OOD Preservation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/token_efficiency_dark.png">
  <img alt="Token efficiency of KD vs CE recovery for depth-pruned Qwen2.5-0.5B" src="../figures/token_efficiency_light.png">
</picture>

All runs recover the exact same depth-pruned 7-layer Qwen2.5-0.5B (`[0, 3, 7, 11, 15, 19, 23]`) on `FineWeb-Edu sample-10BT`. One family trains on cross-entropy only with Muon + AdamW (`src/layercut/train_ce.py`); the other adds forward KL against the unpruned 24-layer teacher with AdamW (`src/layercut/train_kd.py`).

---

## 1. Run Registry (Measured in Tokens, Not Steps)

| Run ID | Objective | Optimizer | Tokens / step | Steps | Total tokens | Cosine completed? | Final val CE |
|---|---|---|---|---|---|---|---|
| `kd_adamw_800m` | CE + KL | AdamW | 131,072 | 6,100 | 799.5M | 100% | **3.0807** |
| `ce_muon_200m` | CE only | Muon + AdamW | 229,376 | 870 | 199.6M | 100% | 3.6263 |
| `ce_muon_460m_partial` | CE only | Muon + AdamW | 229,376 | 2,005 / 5,000 | 460.0M | 40% (LR 70% peak) | 3.3250 |
| `ce_muon_800m` | CE only | Muon + AdamW | 245,760 | 3,255 | 799.9M | 100% | **3.1005** |

Because tokens/step differs by **1.75×–1.88×** across runs, every comparison below is in **tokens**, recovered from `time × tok/sec`. *(Note: `logs/ce_muon_800m/train_logs.csv` has a 180-step stdout capture gap at steps 1040–1219; `logs/ce_muon_200m` has a 1-step gap at step 776.)*

---

## 2. Full 2×2 Downstream & OOD Comparison (Unified Harness)

Evaluated on full splits with `src/layercut/eval_harness.py` (`wikitext_lm`, `pile_10k`, ARC-Easy, PIQA, LAMBADA-OpenAI). Chance-adjusted retention = `(student − chance) / (teacher − chance)`.

| Metric | Teacher (24L) | `ce_muon_200m` | `kd_adamw_200m` | `ce_muon_800m` | `kd_adamw_800m` |
|---|---|---|---|---|---|
| In-domain val CE (FineWeb-Edu) | ≈2.68 | 3.6263 | — | 3.1005 | **3.0807** |
| `wikitext_lm` token PPL | 13.85 | 47.40 | 30.18 | 28.20 | **24.78** |
| `wikitext_lm` bits/byte | 0.8364 | 1.2279 | 1.0842 | 1.0626 | **1.0214** |
| `pile_10k` token PPL | 10.22 | 71.42 | **35.19** | 38.26 | **29.19** |
| `pile_10k` bits/byte | 0.8450 | 1.5521 | **1.2947** | 1.3251 | **1.2267** |
| ARC-Easy acc *(adj. ret.)* | 64.6% | 43.2% *(46.1%)* | 48.1% *(58.5%)* | 50.7% *(64.9%)* | **52.0%** *(68.3%)* |
| PIQA acc *(adj. ret.)* | 70.2% | 58.9% *(43.8%)* | 61.4% *(56.5%)* | 61.5% *(57.0%)* | **62.9%** *(64.0%)* |
| LAMBADA acc *(adj. ret.)* | 52.5% | 13.2% *(25.1%)* | 20.2% *(38.6%)* | 23.3% *(44.4%)* | **24.6%** *(46.9%)* |
| LAMBADA word PPL | 10.57 | 1055.5 | 231.1 | 133.9 | **112.6** |
| **Mean adj. retention (3 tasks)** | 100% | **38.3%** | **51.2%** | **55.4%** | **59.7%** |

### Key Finding: In-Domain Convergence Masks a Large OOD Gap

- **In-domain (FineWeb-Edu):** Once `ce_muon_800m` completes its cosine schedule, its validation CE nearly catches `kd_adamw_800m` (`3.1005` vs `3.0807`, only 0.02 nats apart).
- **Out-of-domain (`pile_10k` — code, books, ArXiv, PubMed, dialogue):** Even with **4× more tokens and Muon**, `ce_muon_800m` (`38.26` PPL, `1.3251` bits/byte) **still loses to `kd_adamw_200m`** (`35.19` PPL, `1.2947` bits/byte). At matched 800M tokens, KD leads by **9.07 PPL** (`29.19` vs `38.26`).
- **Interpretation:** Training purely on FineWeb-Edu CE lets the pruned model drift away from the teacher's broader pretraining distribution. Forward KL acts as an **OOD distributional anchor** even when distilling exclusively on FineWeb-Edu.

---

## 3. Iso-Loss Token Efficiency: Partial vs Completed Cosine

### A. Un-annealed mid-run comparison (`ce_muon_460m_partial` vs `kd_adamw_800m`)

Over the overlapping val CE range `[3.33, 5.77]` (plotted above):

| val CE | `ce_muon_460m_partial` | `kd_adamw_800m` | ratio |
|---|---|---|---|
| 5.50 | 16.6M | 7.7M | 2.16× |
| 5.00 | 23.7M | 10.3M | 2.30× |
| 4.50 | 35.8M | 14.5M | 2.47× |
| 4.00 | 64.9M | 27.8M | 2.33× |
| 3.70 | 125.2M | 53.4M | 2.35× |
| 3.50 | 241.1M | 96.5M | 2.50× |
| 3.40 | 342.0M | 148.7M | 2.30× |

- **Mean over `[3.33, 5.77]`:** **2.33×**, bootstrap 95% CI `[2.29, 2.39]`.
- Grid-bias check: downsampling KD's val grid to CE's spacing moves ratios by ≤ 0.04×.
- Bootstrap noise scale: residual RMSE against a cubic-in-log-tokens fit (CE `0.0147` nats, KD `0.0253` nats, 1500 replicates).

### B. Completed 800M comparison (`ce_muon_800m` vs `kd_adamw_800m`)

When CE+Muon runs a completed cosine over 800M tokens (`python analysis/iso_loss_analysis.py --ce-run ce_muon_800m`):

| val CE | `ce_muon_800m` | `kd_adamw_800m` | ratio |
|---|---|---|---|
| 5.50 | 20.1M | 7.7M | 2.61× |
| 5.00 | 25.8M | 10.3M | 2.50× |
| 4.50 | 34.2M | 14.5M | 2.36× |
| 4.00 | 60.1M | 27.8M | 2.16× |
| 3.60 | 136.7M | 68.5M | 2.00× |
| 3.40 | 256.8M | 148.7M | 1.73× |
| 3.20 | 485.8M | 369.9M | 1.31× |
| 3.10 | 798.7M | 628.6M | 1.27× |

Once CE+Muon actually enters cosine annealing, the in-domain FineWeb-Edu iso-loss ratio **narrows from ~2.5× early/mid-run down to ~1.27× at the annealed endpoint** — showing why stopping CE at 40% of its schedule overstated late-run in-domain efficiency, while §2 shows KD still keeps a decisive lead on OOD perplexity and downstream tasks.

---

## 4. Early Recovery Phase: Not a "Layer Re-Stitching" Effect

Both runs drop from ~14.98 to ~5.8–6.0 inside the first 50-step val interval, so `early_phase.py` inspects smoothed per-step train CE (which tracks val CE within ~0.03 nats):

| train CE | `ce_muon_460m_partial` | `kd_adamw_800m` | ratio |
|---|---|---|---|
| 9.00 | 1.48M | 0.89M | 1.67× |
| 8.00 | 2.42M | 1.62M | **1.49×** |
| 7.00 | 4.67M | 3.55M | **1.31×** |
| 6.00 | 11.53M | 6.14M | 1.88× |
| 5.00 | 23.84M | 10.01M | 2.38× |
| 4.50 | 35.23M | 14.47M | 2.44× |
| 4.00 | 66.10M | 24.74M | 2.67× |

The ratio during initial post-pruning recovery (train CE ≥ 7) averages **1.47×** — its minimum over the run — and climbs to ~2.4× only after val CE ≈ 4.5. Both runs undo the bulk of pruning shock at similar token cost; KD's payoff comes from steady per-token soft-target density and OOD regularization, not an initial burst.

---

## 5. Confounds Audit

These runs compare **two recipes**, not the KL objective alone:

- **Batch size:** KD uses a 1.75×–1.88× smaller batch (`131k` vs `229k–246k` tok/step), giving more optimizer steps per token → **inflates** KD's token efficiency.
- **Optimizer:** CE uses Muon (`2e-3`) on all 2D transformer projections + AdamW (`1.5e-4`), whereas KD is AdamW-only (`1.5e-4`) → **deflates** KD's token efficiency.

Because those two confounds push in opposite directions, isolating the pure KL contribution requires one matched CE control (`layercut-train-ce --optimizer adamw --total-batch-size 131072`).

---

## Reproducing

Run from the repository root:

```bash
python analysis/iso_loss_analysis.py                         # default: ce_muon_460m_partial vs kd_adamw_800m
python analysis/iso_loss_analysis.py --ce-run ce_muon_800m   # completed 800M CE comparison
python analysis/iso_loss_fit.py                              # power-law fits + grid-bias check
python analysis/iso_loss_uncertainty.py                      # bootstrap 95% CIs + drift test
python analysis/early_phase.py                               # per-step train CE early-phase breakdown
python analysis/confounds.py                                 # recipe audit + LR schedule positions
python analysis/make_figure.py                               # regenerates figures/token_efficiency_{light,dark}.png
```

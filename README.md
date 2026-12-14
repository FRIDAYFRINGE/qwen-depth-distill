# layercut — Depth-Pruned Qwen2.5-0.5B Recovery (KD vs CE)

Qwen2.5-0.5B compressed from **24 transformer layers to 7** by depth pruning (`29.2%` of non-embedding weights), then recovered on FineWeb-Edu using a single consumer GPU (RTX 5090, 32 GB).

This repository documents three core findings:

1. **In-domain convergence masks a large OOD gap under CE-only recovery.** At 800M tokens on FineWeb-Edu, CE+Muon nearly matches KD in-domain (`3.10` vs `3.08` val CE), yet **CE+Muon at 800M (`38.26` Pile-10k PPL) still loses to KD at 200M (`35.19` PPL)** — with 4× more tokens and Muon. Forward KL acts as an OOD distributional anchor.
2. **A single loss curve cannot identify its own floor.** Validation KL forecasts 2,350 steps ahead to within 1.7%, yet the same curve yields fitted asymptotes `KL_inf` of `0.33`, `0.19`, or `0.00` depending solely on sampling scheme and start cutoff — compounded by cosine annealing.
3. **KD helps least during initial post-pruning shock.** Per-step train CE shows the KD token-efficiency ratio starts at its minimum (`1.47×`) during early layer re-stitching and rises to `~2.4×` mid-run.

---

## Headline Results

### 2×2 Recovery Matrix: KD (AdamW) vs CE (Muon + AdamW)

Evaluated on full splits using `src/layercut/eval_harness.py` (lm-eval-compatible rolling perplexity + 0-shot benchmarks). Chance-adjusted retention = `(student − chance) / (teacher − chance)`.

| Metric | Teacher (24L) | `ce_muon_200m` | `kd_adamw_200m` | `ce_muon_800m` | `kd_adamw_800m` |
|---|---|---|---|---|---|
| Non-embedding params | 357.9M | 104.4M (29.2%) | 104.4M (29.2%) | 104.4M (29.2%) | 104.4M (29.2%) |
| Total params (tied emb.) | 494.0M | 240.5M (48.7%) | 240.5M (48.7%) | 240.5M (48.7%) | 240.5M (48.7%) |
| In-domain val CE (FineWeb-Edu) | ≈2.68 | 3.6263 | — | 3.1005 | **3.0807** |
| `wikitext_lm` token PPL | 13.85 | 47.40 | 30.18 | 28.20 | **24.78** |
| `pile_10k` token PPL *(OOD)* | 10.22 | 71.42 | **35.19** | 38.26 | **29.19** |
| `pile_10k` bits/byte | 0.8450 | 1.5521 | **1.2947** | 1.3251 | **1.2267** |
| ARC-Easy *(n=2,376, ±2.0pp)* | 64.6% | 43.2% *(46.1%)* | 48.1% *(58.5%)* | 50.7% *(64.9%)* | **52.0%** *(68.3%)* |
| PIQA *(n=1,838, ±2.2pp)* | 70.2% | 58.9% *(43.8%)* | 61.4% *(56.5%)* | 61.5% *(57.0%)* | **62.9%** *(64.0%)* |
| LAMBADA *(n=5,153, ±1.2pp)* | 52.5% | 13.2% *(25.1%)* | 20.2% *(38.6%)* | 23.3% *(44.4%)* | **24.6%** *(46.9%)* |
| LAMBADA word PPL | 10.57 | 1055.5 | 231.1 | 133.9 | **112.6** |
| **Mean adj. retention (3 tasks)** | 100% | **38.3%** | **51.2%** | **55.4%** | **59.7%** |

*Approx. 95% binomial CIs on accuracy shown per task. Full token-efficiency, early-phase, and confound analysis in [`analysis/RESULTS.md`](analysis/RESULTS.md).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/token_efficiency_dark.png">
  <img alt="KD vs CE token efficiency for pruned-model recovery" src="figures/token_efficiency_light.png">
</picture>

### Legacy Benchmark Suite (including HellaSwag, KD 200M → 800M)

0-shot, full splits (`eval/legacy/kd_adamw_200m.json`, `eval/legacy/kd_adamw_800m.json`).

| Metric | Teacher (24L) | `kd_adamw_200m` | `kd_adamw_800m` | Δ (200M → 800M) |
|---|---|---|---|---|
| FineWeb-Edu shard 013 PPL | 15.35 | 27.35 | 22.94 | −16.1% |
| WikiText-2 test PPL *(legacy)* | 14.52 | 39.28 | 31.00 | −21.1% |
| HellaSwag `acc_norm` *(n=10,042, ±0.9pp)* | 52.16% | 30.12% *(18.9% ret.)* | 32.68% *(28.3% ret.)* | +9.4pp ret. |
| ARC-Easy `acc` | 64.60% | 48.15% *(58.5% ret.)* | 52.02% *(68.2% ret.)* | +9.7pp ret. |
| PIQA `acc` | 70.24% | 61.43% *(56.5% ret.)* | 62.95% *(64.0% ret.)* | +7.5pp ret. |
| **Mean chance-adj. retention** | 100% | **44.6%** | **53.5%** | **+8.9pp** |

**53.5% of learned skill on 29.2% of compute-bearing weights.** HellaSwag trails ARC-Easy and PIQA strongly (28.3% vs 68.2% / 64.0%), consistent with a *depth-limitation hypothesis* for multi-step commonsense composition — though HellaSwag is also the most knowledge-sensitive task and rose +9.4pp from 200M to 800M tokens, so separating depth from capacity/data requires a matched-parameter width-pruned or looped-depth control.

---

## Method

### Depth Pruning
`src/layercut/pruning.py` keeps layers `[0, 3, 7, 11, 15, 19, 23]` of 24 — a uniform stride preserving the first and last blocks. Embeddings, LM head, and final norm remain intact, so the student is a drop-in replacement (same tokenizer, 151,936-row tied embedding table, 32,768 context).

The tied embedding table is **136.1M parameters** — 56.6% of the student and 27.6% of the teacher, byte-for-byte identical before recovery. Quoting the **29.2% non-embedding ratio** avoids crediting the method for untouched parameters and tracks FLOPs/token directly.

### Distillation Objective
```text
L = CE(student, data) + λ · KL(teacher ‖ student),    λ = 1.0
```
Forward KL, temperature 1, full vocabulary, logits only — no hidden-state or attention matching (following Minitron).

**"Logits-only" describes the loss objective, not total teacher signal:** because the student is initialized from kept teacher blocks plus intact embeddings/head, teacher knowledge arrives through both *weight inheritance* and *logit KL*.

### Chunked Autograd Loss
At `V = 151,936`, materializing full `(N, V)` `log_softmax` tensors for both models plus backward activations OOMs a 32 GB GPU. `src/layercut/losses.py` implements `KDLoss` and `CELoss` as custom `torch.autograd.Function`s streaming 512 rows per chunk with analytical backward gradients:
```text
g = (g_ce + g_kl) · p_s − g_kl · p_t    (minus g_ce at target index)
```
Peak memory holds at **24.48 GB allocated / 26.01 GB reserved** on an RTX 5090 with fp32 student master weights, bf16 teacher, and fp32 loss accumulation.

### Training Configuration (`kd_adamw_800m`)

| Parameter | Value |
|---|---|
| GPU | RTX 5090, 32 GB |
| Optimizer | AdamW, β = (0.9, 0.95), wd = 0.1 on ≥2D params, fused |
| Schedule | 100-step linear warmup → `1.5e-4` → cosine over 6,100 steps → `1.5e-5` |
| Grad clip | `1.0` |
| Batch | seq 2,048 × micro-batch 8 × accum 8 = 131,072 tokens/step |
| Budget | 799.5M tokens (3.32 tok/param total, 7.66 tok/non-emb param; ~6× below from-scratch Chinchilla ~20, used only as a loose analogy given pruned init) |
| Data split | `HuggingFaceFW/fineweb-edu` `sample-10BT`, shard 000 held out structurally; packed with EOS |
| Throughput | ~50,100 tok/s, 2.61 s/step, 4.43 h wall clock |

---

## Loss Curves & Scaling-Law Floor Identifiability

Logs: [`logs/kd_adamw_800m/train_logs.csv`](logs/kd_adamw_800m/train_logs.csv) (6,100 steps) and [`logs/kd_adamw_800m/val_logs.csv`](logs/kd_adamw_800m/val_logs.csv) (122 points on a fixed 81,920-token held-out shard cache).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/curves_loss_dark.png">
  <img alt="Distillation loss curves over the 800M-token recovery run" src="figures/curves_loss_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lr_gradnorm_dark.png">
  <img alt="Learning rate schedule and gradient norm on a log scale" src="figures/lr_gradnorm_light.png">
</picture>

| step | val CE | val KL | val total | CE − KL |
|---|---|---|---|---|
| 0 | 14.9796 | 12.3306 | 27.3102 | 2.6490 |
| 100 | 4.5934 | 1.9562 | 6.5496 | 2.6372 |
| 500 | 3.6121 | 0.9985 | 4.6105 | 2.6136 |
| 1,000 | 3.4146 | 0.8143 | 4.2290 | 2.6003 |
| 2,000 | 3.2677 | 0.6783 | 3.9460 | 2.5894 |
| 3,000 | 3.1835 | 0.6070 | 3.7905 | 2.5765 |
| 4,000 | 3.1288 | 0.5587 | 3.6875 | 2.5701 |
| 5,000 | 3.0972 | 0.5300 | 3.6272 | 2.5672 |
| **6,050** | **3.0807** | **0.5152** | **3.5959** | **2.5655** |

- **Binding gradient clip:** `clip_grad_norm_(·, 1.0)` against a ~1.5 final gnorm EMA means clipping was active throughout. Because Adam updates (`≈ m / √v`) are approximately scale-invariant to a constant factor, always-active clipping acts primarily as per-step direction normalization (discarding relative step magnitude information) rather than simply scaling down effective LR; testing a looser clip and logging pre-clip norms remains an open knob.
- **`CE − KL` correctness canary:** `CE − KL` drifts only 0.083 nats (`2.6490 → 2.5655`) while CE and KL each drop ~11.9 nats, making it an immediate canary for teacher-eval/dtype/tokenizer bugs.

### Forecasting Works — Floor Identification Does Not

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/kl_floor_dark.png">
  <img alt="Four-panel KL-floor identifiability test" src="figures/kl_floor_light.png">
</picture>

Fitting `L(t) = L_inf + A · t^(−α)` by profiling over `L_inf` (OLS on `log(L − L_inf)` vs `log t`) and judging fits by residual curvature rather than R²:

- **Short-horizon forecast:** fitting steps `150–550` predicts step `2,900` val KL (`0.623` vs `0.6128`, **+1.7%**) and steps `≤ 2,900` predicts step `6,000` val KL (`0.529` vs `0.5160`, **−2.4%**).
- **Unidentifiable asymptote:** on the *same* curve, sparse sampling gives `KL_inf = 0.333`, dense `t ≥ 150` gives `0.193`, and dense `t ≥ 500` collapses to `0.000` (grid boundary, lowest rms) — diverging ~40% by 10× tokens.
- **Annealing confound:** cosine LR decay contributes descent unmodeled by the power law, biasing fitted floors downward (`0 ≤ KL_inf ≤ 0.33`, bounded rather than measured).

---

## Repository Structure

```text
layercut/
├── pyproject.toml                   # Package metadata, CLI entrypoints, pytest config
├── src/layercut/
│   ├── pruning.py                   # Depth pruning + non-embedding parameter counting
│   ├── data.py                      # Shard-split, EOS-packed FineWeb-Edu streaming loader
│   ├── losses.py                    # Chunked KDLoss & CELoss custom autograd Functions
│   ├── optim.py                     # Muon optimizer, param grouping, cosine schedule
│   ├── train_kd.py                  # KD recovery CLI (layercut-train-kd)
│   ├── train_ce.py                  # CE recovery CLI (layercut-train-ce, --optimizer muon|adamw)
│   └── eval_harness.py              # Unified lm-eval rolling PPL + 0-shot benchmark harness
├── analysis/
│   ├── RESULTS.md                   # Detailed CE vs KD iso-loss, early-phase & confound report
│   ├── parse_logs.py                # Raw Vast/Colab stdout -> logs/<run_id>/{train,val}_logs.csv
│   ├── iso_loss_analysis.py         # Token-matched iso-loss sweep (--ce-run, --kd-run)
│   ├── iso_loss_fit.py              # Power-law cross-check + grid-bias test
│   ├── iso_loss_uncertainty.py      # Parametric bootstrap 95% CIs + drift test
│   ├── early_phase.py               # Per-step train CE early-recovery resolution
│   ├── confounds.py                 # Recipe audit + schedule position at crossings
│   └── make_figure.py               # Regenerates figures/token_efficiency_{light,dark}.png
├── logs/<run_id>/                   # Standardized train_logs.csv + val_logs.csv per run
├── eval/                            # Uniform JSON eval outputs (+ legacy/ JSONs)
├── figures/                         # Light and dark PNGs (<topic>_{light,dark}.png)
└── tests/                           # CPU-safe pytest suite (autograd gradchecks, Muon, pruning, parser)
```

---

## Quickstart & Workflow for New Runs

### Install & Test
```bash
pip install -e ".[analysis,dev]"
pytest -v
```

### Run Training / Evaluation
```bash
# KD recovery (default matches kd_adamw_800m)
layercut-train-kd --out-dir /workspace/kd_adamw_800m

# Confound-free CE baseline (matches KD batch size & AdamW)
layercut-train-ce --optimizer adamw --total-batch-size 131072 --max-steps 1525 --out-dir /workspace/ce_adamw_200m

# Evaluate student against teacher
layercut-eval --student-path /workspace/ce_adamw_200m/final --teacher --out eval/ce_adamw_200m
```

### Adding a New Experiment Run
1. **Branch from clean `main`:** `git checkout main && git pull --ff-only && git checkout -b exp/<run_id>` (using `<objective>_<optimizer>_<budget>`).
2. **Ingest stdout logs:** `python analysis/parse_logs.py raw_run.txt logs/<run_id>` (produces `train_logs.csv` + `val_logs.csv` and flags any missing-step capture gaps).
3. **Add evaluation JSON/MD** under `eval/<run_id>.json` (keep `.safetensors` weights on HF Hub / Drive; `.gitignore` blocks binaries).
4. **Re-run analysis & tests:** `python analysis/iso_loss_analysis.py --ce-run <run_id>` and `pytest -v`.
5. **Commit & fast-forward merge** to `main`, then push.

---

## Limitations

- **Confounded CE vs KD ablation:** KD runs used AdamW at 131k tok/step while CE runs used Muon + AdamW at 229k–246k tok/step. Those confounds act in opposite directions; a matched AdamW-only CE control (`layercut-train-ce --optimizer adamw --total-batch-size 131072`) is needed to isolate the KL term cleanly.
- **Single architecture point:** One teacher (`Qwen2.5-0.5B`) and one pruned depth (`7L`); no width-vs-depth or looped-depth axis yet.
- **Trajectory floor ≠ data-scaling floor:** Single-run cosine trajectories conflate annealing with data scaling; WSD decay branches are needed to separate them.
- **Missing systems benchmarks:** Latency (tok/s, batch-1) and KV-cache footprint (7/24 of teacher) are not yet benchmarked.
- **Small fixed validation cache:** 81,920 tokens — ideal for smooth trajectory fitting, weak as an absolute held-out estimate (compensated by full-split `wikitext_lm` and `pile_10k` evaluations).

---

## License

MIT

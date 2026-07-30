# Depth-Pruned Qwen2.5-0.5B with Logits-Only Knowledge Distillation

Qwen2.5-0.5B compressed from 24 transformer layers to 7 by depth pruning, then recovered
through logits-only knowledge distillation on 799.5M tokens of FineWeb-Edu. Single
consumer GPU (RTX 5090, 32 GB), 4.4 h.

The recovery run carries a scaling-law analysis of its own loss curve: validation KL
forecast 2,350 steps beyond the fitted window to within 1.7%, and a demonstration that the
fitted **loss floor is not identifiable** — the same curve yields floors of 0.33, 0.19, or
0.00 depending only on where it was sampled.

---

## Results

| | teacher (24L) | student (7L) |
|---|---|---|
| non-embedding params | 357.9M | 104.4M (29.2%) |
| total params (tied emb.) | 494.0M | 240.5M (48.7%) |
| val CE (FineWeb-Edu) | ≈2.68 | **3.081** |
| val KL vs teacher | — | **0.515** |

Recovery budget: 6,100 steps × 131,072 tokens = **799.5M tokens** — 3.32 tokens/param
total, 7.66 per non-embedding param. Chinchilla-optimal is ~20, so this run sits on the
steep part of the data curve, not the flat part. That is the context for every forecast
below.

### Downstream benchmarks

0-shot, full splits, log-likelihood ranking. `eval/eval_800M_token_run.json`.

| task | n | metric | student | teacher | chance | raw ret. | chance-adj. ret. |
|---|---|---|---|---|---|---|---|
| HellaSwag | 10,042 | acc_norm | 32.68% | 52.16% | 25% | 62.7% | **28.3%** |
| ARC-Easy | 2,376 | acc | 52.02% | 64.60% | 25% | 80.5% | **68.2%** |
| PIQA | 1,838 | acc | 62.95% | 70.24% | 50% | 89.6% | **64.0%** |
| **mean** | | | | | | 77.6% | **53.5%** |

Raw ratios overstate retention badly near a chance floor. Chance-adjusted retention,
`(student − chance) / (teacher − chance)`, is the honest reading: PIQA's 62.95% contains
only 12.95 points of skill against the teacher's 20.24, so 64.0% and not the 89.6% that raw
division suggests.

**53.5% of learned skill on 29.2% of compute-bearing weights.**

Secondary metrics, same run (student / teacher):

| task | acc | acc_norm |
|---|---|---|
| HellaSwag | 29.68 / 40.62 | 32.68 / 52.16 |
| ARC-Easy | 52.02 / 64.60 | 46.76 / 59.51 |
| PIQA | 62.95 / 70.24 | 62.02 / 70.13 |

Length normalization lifts the teacher on HellaSwag by +11.5pp and the student by only
+3.0pp. Normalization can only help a model that is already nearly discriminating
correctly, so the gap between those two lifts reads directly on how much of the student's
HellaSwag score is floor.

The pattern across tasks tracks the depth reduction: ARC-Easy and PIQA (shallow, largely
lexical and associative) retain roughly two-thirds, while HellaSwag (multi-step commonsense
composition) retains a quarter. A 7-layer model has 7 sequential transformer applications;
functions needing more composition depth are unreachable at any width or token budget.

### Perplexity

| corpus | tokens | student | teacher | ratio (T/S) | CE gap |
|---|---|---|---|---|---|
| FineWeb-Edu shard 013 (in-domain, unseen) | 998,448 | 22.94 | 15.35 | 0.669 | +0.402 nats/token |
| WikiText-2 test (out-of-domain) | 297,693 | 31.00 | 14.52 | 0.468 | +0.758 nats/token |

Measured on one corpus, the student is 14.7% worse than the teacher in log-loss at 48.7%
of its parameters.

---

## Token scaling: 200M → 800M

The two runs in `eval/` differ only in budget — 4.0× tokens, identical objective and
architecture, peak LR halved from 3e-4 to 1.5e-4. They are the only cross-run scaling
points here.

| | 200M tokens | 800M tokens | Δ |
|---|---|---|---|
| FineWeb-Edu ppl | 27.35 | 22.94 | −16.1% |
| WikiText-2 ppl | 39.28 | 31.00 | −21.1% |
| FineWeb-Edu CE gap | +0.578 | +0.402 | −0.176 nats |
| WikiText-2 CE gap | +0.995 | +0.758 | −0.237 nats |
| HellaSwag adj. ret. | 18.9% | 28.3% | +9.4pp |
| ARC-Easy adj. ret. | 58.5% | 68.2% | +9.7pp |
| PIQA adj. ret. | 56.5% | 64.0% | +7.5pp |
| **mean adj. ret.** | **44.6%** | **53.5%** | **+8.9pp** |

Fitting the student–teacher CE gap as a power law in tokens across the two points gives
`α ≈ 0.26` in-domain and `α ≈ 0.20` out-of-domain, projecting a FineWeb-Edu gap of ~0.27
nats at 3.93B tokens (~16 tokens/param). Two runs determine a slope exactly, with zero
residual and no validation, and the data-weighted CE gap is not the same quantity as the
teacher-weighted val KL fitted below — this is a working estimate, not a law.

The absolute gap closed more out-of-domain than in (−0.237 vs −0.176 nats) while the ratio
between them widened (1.72× → 1.89×): the student is improving at general English faster
in absolute terms and remaining proportionally more specialized. Scope of the claim —
competent on educational web text, not general-purpose.

---

## Method

### Depth pruning

`train.py` keeps layers `[0, 3, 7, 11, 15, 19, 23]` of 24 — a uniform stride that preserves
the first and last blocks. Embeddings, LM head and final norm are untouched, so the student
is a drop-in replacement: same tokenizer, same 151,936-row tied embedding table, same
32,768-token context. Depth is the only variable that changes.

That embedding matrix is 136.1M parameters — 56.6% of the student, 27.6% of the teacher,
byte-for-byte identical in both. Counting it in a compression ratio credits the method for
parameters it never touched, which is why the 29.2% non-embedding figure is the one quoted
above: it equals the layer ratio exactly and tracks FLOPs per token.

### Distillation objective

```
L = CE(student, data) + λ · KL(teacher ‖ student),    λ = 1.0
```

Forward KL, temperature 1, full vocabulary, logits only — no hidden-state or attention
matching, following Minitron's finding that logits-only distillation matches or beats
intermediate-representation matching at lower cost.

Forward KL is mass-covering: the student spreads probability over everything the teacher
finds plausible. Generation samples show exactly that signature — grammatical English by
~step 500, arithmetic (`23*34=`) broken to the end. Average KL will not see those failures;
they live on a tiny fraction of tokens and are a serial-depth limit. **KL is not a
capability proxy.**

### Chunked KD loss

At 151,936 vocabulary rows, materializing `log_softmax` for both models plus a saved tensor
for backward will not fit. `KDLoss` is a custom `autograd.Function` that streams 512 rows at
a time: forward accumulates `CE = nll_loss(log p_s)` and `KL = Σ p_t (log p_t − log p_s)`
per chunk; backward recomputes the softmaxes and forms the gradient analytically,

```
g = (g_ce + g_kl)·p_s − g_kl·p_t,   minus g_ce at the target index
```

so no `(N, V)` tensor is ever saved between passes. Peak allocation holds at 24.5 GB. Both
models are `torch.compile`d; student master weights fp32, teacher bf16, autocast bf16 with
fp32 accumulation inside the loss.

### Configuration

| | |
|---|---|
| GPU | RTX 5090, 32 GB |
| optimizer | AdamW, β = (0.9, 0.95), wd 0.1 on ≥2D params, fused |
| LR schedule | 100-step linear warmup → 1.5e-4 → cosine over 6,100 steps → 1.5e-5 |
| grad clip | 1.0 |
| batch | seq 2,048 × micro-batch 8 × accum 8 = 131,072 tokens/step |
| data | `HuggingFaceFW/fineweb-edu` `sample-10BT`, streamed, reservoir shuffle seed 42 |
| train/val split | by parquet shard — shard 000 held out; packed with EOS, zero padding |
| throughput | ~50,100 tok/s, 2.61 s/step, 4.43 h wall clock |
| peak memory | 24.48 GB allocated / 26.01 GB reserved |

Splitting by shard file rather than document hash makes disjointness structural — there is
no filter that could silently collide. Packing means every token in every batch carries
gradient.

---

## Loss curves

`logs/train_logs.csv` (6,100 rows: `step, ce, kl, total, gnorm, lr, time, tok/sec`) and
`logs/val_logs.csv` (122 rows: `step, val_ce, val_kl, val_total`). Steps 0–6,099, no gaps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="training_curves/curves_loss_dark.png">
  <img alt="Distillation loss curves: total loss over the full run, and total / CE / KL from step 500" src="training_curves/curves_loss_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="training_curves/lr_gradnorm.png">
  <img alt="Learning rate schedule and gradient norm on a log scale" src="training_curves/lr_gradnorm_l.png">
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

Train EMA(50) at step 6,099: CE 3.0317, KL 0.4876, total 3.5193 — a generalization gap of
+0.077, no overfitting anywhere. Best val total 3.5954 at step 5,950, and over the final
1,000 steps val total moves within a 0.032 band: the run ended at a plateau, not in
decline. Grad norm falls 773 → ~1.5 EMA, with isolated spikes to ~17 near step 3,650 that
never dented the loss.

Two readings of these curves that are easy to get wrong:

- **The clip is binding.** `clip_grad_norm_(·, 1.0)` against a final gnorm EMA of 1.5 means
  clipping was active for essentially the whole run, so the effective LR sat below nominal
  throughout. Logging pre-clip norm and clipped fraction would turn that into a free knob.
- **Falling gnorm is not shrinking steps.** AdamW normalizes per-parameter, so gnorm here
  is a batch-disagreement readout. The 773 at step 0 is pruning shock, burnt off in ~10
  steps.

**The validation set is a fixed 81,920-token cache** — 5 batches drawn once from the
held-out shard and reused at every 50-step eval. The val curve therefore carries no
resampling noise between points, which is why the fits below reach a log-residual rms of
0.007, and also why absolute val values should be read as a trajectory rather than as a
precise estimate of held-out loss.

### CE − KL is a free correctness canary

`CE − KL` moves 2.6490 → 2.5655 across the run — **0.083 nats, 3.1%** — while CE falls 11.9
and KL falls 11.8. Empirically `CE − KL = 2.7540 − 0.02194·ln t`.

So CE is a redundant training signal: it is `offset + KL` to within a few thousandths, and
KL is the only quantity actually being optimized. Logging the offset directly is the
cheapest available correctness check — if it leaves that trend, something broke (teacher not
in eval mode, val shard changed, tokenizer mismatch, dtype drift in the teacher forward).

The offset is *not* the teacher's own CE, which is the tempting misreading. The teacher
measures CE 2.7313 on FineWeb-Edu shard 013; correcting for corpus and context length using
the student as the control (+0.052 nats) puts the teacher at ≈2.68 on the val split, still
~0.11 nats above the 2.5655 offset. The identity `CE_s = CE_t + KL` requires data ~ teacher
and that does not hold: forward KL is mass-covering and sums over every continuation the
teacher finds plausible, including tails the data rarely visits. Measured directly on one
corpus, the data-weighted gap is 0.402 nats against a teacher-weighted val KL of 0.515.

---

## Scaling-law analysis

Validation KL follows a power law in optimizer steps:

```
L(t) = L_inf + A · t^(−α)
```

### Forecasting works

| fit window | forecast | predicted | actual | error |
|---|---|---|---|---|
| steps 150–550 | val KL @ 2,900 | 0.623 | 0.6128 | +1.7% |
| steps 150–550 | val CE @ 2,900 | 3.24 | 3.1922 | +1.5% |
| steps ≤ 2,900 | val KL @ 6,000 | 0.529 ± 0.02 | 0.5160 | −2.4% |
| steps ≤ 2,900 | val CE @ 6,000 | 3.09 | 3.0797 | −0.33% |
| steps ≤ 2,900 | offset CE − KL @ 6,000 | 2.564 | 2.5637 | −0.01% |

A 400-step window forecasts 5.3× beyond its own end to within 1.7%. The wider fit holds
within +2.9% / −3.3% across the entire remaining run (worst −3.3% at step 4,850, closing to
−2.4%).

Two methodological points do the work:

**Profile over `L_inf`; don't free-fit it.** Three parameters from a monotone curve is
ill-posed — `L_inf` and `α` trade off almost perfectly, and every candidate floor produces a
self-consistent exponent. Grid over `L_inf`, fit `log(L − L_inf)` against `log t` by OLS at
each, take the floor minimizing residual rms. Naively assuming `L_inf = 0` gives a 16%
forecast error on the same data.

**Judge fits by residual structure, not R².** R² exceeds 0.98 for every candidate floor and
discriminates nothing. Systematic curvature in the log-residuals — an arc rather than
scatter — is what reveals a wrong floor or contamination. Warmup points (t < 150) produce a
visible arc and bias `L_inf` upward by ~0.1; excluding them removes it.

### The loss floor is not identifiable

The more important result, and a negative one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="training_curves/kl_floor_dark.png">
  <img alt="Four-panel KL-floor identifiability test: profile of rms residual vs candidate floor, fitted floor vs data cutoff, three fits extrapolated to 10x tokens, and published-fit error vs actual" src="training_curves/kl_floor_light.png">
</picture>

Fitting the *same* validation curve under different sampling schemes and start points:

| sampling | fitted `KL_inf` | α | rms | 5% basin |
|---|---|---|---|---|
| sparse (geometric + one distant anchor) | 0.333 | 0.520 | — | — |
| dense, t ≥ 150 | 0.193 | 0.388 | 0.01161 | [0.15, 0.22] |
| dense, t ≥ 500 | **0.000** (grid boundary) | 0.271 | 0.00701 | [0.00, 0.10] |
| dense, t ≥ 1,000 | **0.000** | 0.269 | 0.00695 | [0.00, 0.06] |
| dense, t ≥ 2,000 | **0.000** | 0.262 | 0.00707 | [0.00, 0.04] |

The three headline fits all land within 0.011 of the actual 0.5152 and are visually
indistinguishable over the observed range (panel C), then diverge ~40% by 10× tokens:

| model | @6k | @12k | @24k | @60k |
|---|---|---|---|---|
| sparse, `KL_inf` = 0.333 | 0.515 | 0.461 | 0.422 | 0.388 |
| dense t≥150, 0.193 | 0.508 | 0.434 | 0.377 | 0.322 |
| dense t≥500, 0.000 | 0.504 | 0.418 | 0.346 | 0.270 |

An asymptote is identified only through *curvature* — the bend where a curve begins
flattening toward its floor. Far above the floor there is no bend, and the data carries no
information about where it sits. Drop the early points and the floor collapses to zero
*while the fit improves* (rms 0.0116 → 0.0070): the floor was never in the tail, it was
propped up entirely by the curvature of the 150–550 post-warmup transient. The t ≥ 500 fit
landing on the grid boundary is the signature — late data alone does not require a floor at
all.

Sparse sampling makes this worse in a specifically dangerous way. Tracking fitted `KL_inf`
against data cutoff (panel B):

```
dense:   0.41 -> 0.28 -> 0.20 -> 0.19   (still declining)
sparse:  0.41 -> 0.37 -> 0.33 -> 0.33   (apparent convergence)
```

The sparse sequence "stabilises" only because its 9 head points are held fixed across every
cutoff, so once the anchor is far out nothing can move. **Endpoints pin the exponent;
mid-range density pins the floor.** A geometric validation schedule — the natural choice for
fitting α — will report a converged floor that is an artifact of where you sampled. Sample
geometrically out to ~1,000, then every ~250 to the end.

*Caveat:* rms is not comparable across different point sets (different n, different
leverage), so it ranks models only within the same row family. It does not crown the t ≥ 500
fit as correct — it shows the floor is unconstrained.

### Annealing confounds the floor

Extrapolating the t ≤ 2,900 fit forward, the error goes +0.06% @ 3,000 → −3.3% @ 4,850 →
−2.4% @ 6,050 (panel D). The run beat the power law through the cosine decay, then began
handing it back as LR flattened (lr@3000 = 8.6e-5, lr@6000 = 1.5e-5). LR decay contributes
descent the power law does not model, which biases any fitted floor **downward** — so the
dense sequence's continued slide is not by itself evidence of data-boundedness. It also
means the anneal bonus is spent: continuing *this* run on *this* schedule buys little, and
further gains have to come from a re-planned schedule over a longer horizon.

### Conclusion

`0 ≤ KL_inf ≤ 0.33`, approached from above, still declining at the last cutoff, with the
best-fitting model requiring no floor at all. The measured 0.515 looks mostly *untrained*
rather than unreachable — 3.32 tokens/param is ~6× below Chinchilla-optimal, and the
late-window fits need no floor — but the floor is **bounded, not measured**, and the
annealing confound is why "data-bound, not capacity-bound" is more than this run can
establish.

No amount of additional sampling density fixes that; only getting nearer to the floor does.
One run at ~4.9× tokens separates `KL_inf` = 0.33 from ≈0, because the two hypotheses
predict 0.41 and 0.19 at that budget. A single run's step-axis curve cannot.

---

## Repo layout

```
train.py            depth pruning + distillation loop (chunked KD loss)
eval/               benchmark and perplexity results, 200M and 800M runs (JSON)
logs/               train_logs.csv (6,100 steps), val_logs.csv (122 val points)
training_curves/    loss curves, LR / grad-norm, KL-floor identifiability figure
```

---

## Limitations

- **No baseline.** There is no matched CE-only run (pruned init, same tokens, same schedule,
  λ = 0), so the KD term's contribution is unmeasured. The teacher forward adds ~40% to step
  time; whether that compute would do more good as additional tokens is open at this budget.
  Highest-priority next experiment (~2.6 h).
- **Two configurations, one axis.** One depth, one teacher, two token budgets that differ
  also in peak LR. There is no `L(N)` curve, so nothing here supports claims about how the
  distillation gap scales with student size.
- **Layer selection is not optimized.** The kept indices are a uniform stride. Selecting for
  *recoverability* — a layer that hurts on removal may be the easiest to compensate for
  during distillation — is a different objective and an open direction.
- **Trajectory floor ≠ data-scaling floor.** The fitted `L_inf` describes where *this* LR
  trajectory is heading, not the asymptote across converged runs; properly annealed endpoints
  sit below the trajectory they branch from. Separating these needs multiple converged points
  — a depth sweep, or a WSD schedule with decay branches at several token budgets.
- **Benchmarks near chance.** HellaSwag at 32.68% is close enough to its 25% floor that the
  measurement is weak regardless of retention framing.
- **Extrapolation range.** Forecasts are validated ~5× beyond the fitted window and ~2×
  beyond the run. Nothing here validates the further extrapolations that make scaling laws
  useful at lab scale.
- **Small validation set.** 81,920 tokens, fixed. Excellent for trajectory fitting, weak as
  an absolute held-out estimate.

---

## References

- Hinton et al. (2015), *Distilling the Knowledge in a Neural Network*
- Muralidharan et al. (2024), *Compact Language Models via Pruning and Knowledge Distillation* (Minitron)
- Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models* (Chinchilla)
- Kaplan et al. (2020), *Scaling Laws for Neural Language Models*
- Caballero et al. (2023), *Broken Neural Scaling Laws*
- Penedo et al. (2024), *The FineWeb Datasets*

---

## License

MIT

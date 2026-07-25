# Qwen2.5-0.5B → 7-Layer Dense Distillation

Knowledge distillation of **Qwen2.5-0.5B** (24 layers, 494M params) into a **dense
7-layer student** (240M params) trained on **200M tokens** of FineWeb-Edu.

The student keeps **44.6% of the teacher's above-chance benchmark accuracy** while
using **29.2% of its non-embedding parameters** — retention meaningfully exceeds
compression on the part of the network that actually costs compute.

---

## Table of contents

- [Headline results](#headline-results)
- [How to read these numbers](#how-to-read-these-numbers)
- [The model](#the-model)
- [Parameter accounting: why "half the size" undersells it](#parameter-accounting-why-half-the-size-undersells-it)
- [Training](#training)
- [Training dynamics and what the numbers meant](#training-dynamics-and-what-the-numbers-meant)
- [Evaluation methodology](#evaluation-methodology)
- [Full results](#full-results)
- [Interpreting the results](#interpreting-the-results)
- [Reproducing the evaluation](#reproducing-the-evaluation)

---

## Headline results

| Metric | Student (240M) | Teacher (494M) | Raw retention | Above-chance retention |
|---|---|---|---|---|
| HellaSwag (acc_norm) | 30.12% | 52.16% | 57.7% | **18.9%** |
| ARC-Easy (acc) | 48.15% | 64.60% | 74.5% | **58.5%** |
| PIQA (acc) | 61.43% | 70.24% | 87.5% | **56.5%** |
| **Mean** | | | **73.2%** | **44.6%** |

| Perplexity | Student | Teacher | Cross-entropy gap |
|---|---|---|---|
| FineWeb-Edu (in-domain) | 27.35 | 15.35 | +0.578 nats/token |
| WikiText-2 (out-of-domain) | 39.28 | 14.52 | +0.995 nats/token |

All benchmarks are **0-shot** on the **full** evaluation splits — 10,042 HellaSwag,
2,376 ARC-Easy, 1,838 PIQA — not subsampled.

---

## How to read these numbers

The same pair of scores answers three different questions, and they disagree
sharply. Understanding which one is being quoted is the difference between an
honest claim and an inflated one.

| Framing | Formula | Question answered |
|---|---|---|
| **Raw retention** | `student / teacher` | What fraction of the teacher's *score* remains? |
| **Net change** | `student − teacher` (pp) | How many points were lost outright? |
| **Above-chance retention** | `(student − chance) / (teacher − chance)` | What fraction of the teacher's *learned skill* remains? |

**Above-chance retention is the honest metric**, because a model that learned
nothing still scores at chance. PIQA is the clearest illustration: it is a 2-way
choice, so 50% is free. The student's 61.43% contains only **11.43 points of actual
skill** against the teacher's 20.24 — hence 56.5% retention, not the 87.5% that
raw division suggests.

Quoting 87.5% on PIQA is technically true and materially misleading. This README
leads with the adjusted figure everywhere.

Full breakdown including net change:

```
task       metric       stud   teach  chance  net drop  raw ret  adj ret
hellaswag  acc_norm   30.12%  52.16%   25.0%  -22.04pp    57.7%    18.9%
arc_easy   acc        48.15%  64.60%   25.0%  -16.45pp    74.5%    58.5%
piqa       acc        61.43%  70.24%   50.0%   -8.81pp    87.5%    56.5%
MEAN                                                      73.2%    44.6%
```

---

## The model

The student is a **dense 7-layer Qwen2**. There is no weight tying between layers,
no looped/recurrent layer sharing — it is a straightforward depth reduction of the
teacher architecture, distilled back to competence.

| Property | Student | Teacher (Qwen2.5-0.5B) |
|---|---|---|
| Layers | **7** | 24 |
| Hidden size | 896 | 896 |
| FFN intermediate | 4,864 | 4,864 |
| Attention heads | 14 | 14 |
| KV heads (GQA) | 2 | 2 |
| Head dim | 64 | 64 |
| Vocab | 151,936 | 151,936 |
| Max position embeddings | 32,768 | 32,768 |
| RoPE theta | 1,000,000 | 1,000,000 |
| `tie_word_embeddings` | true | true |
| Total params | **240,522,240** | 494,032,768 |

Everything except depth is identical, which is what makes the comparison clean: the
only variable is the number of transformer blocks. Because hidden size and vocab
match, the student is a **drop-in replacement** — same tokenizer, same embedding
table shape, same context window.

Note the **grouped-query attention (GQA)** config: 14 query heads share just 2 KV
heads. This already shrinks the KV cache by 7× relative to full multi-head
attention, independent of the depth reduction, and carries over to the student
unchanged.

---

## Parameter accounting: why "half the size" undersells it

240M vs 494M is 48.7% — but that number is misleading in the *opposite* direction
from the retention figures, because a majority of the student is an embedding table
that was never compressed at all.

```
per-layer params : 14,912,384
embedding matrix : 136,134,656   (151,936 × 896, tied to lm_head — IDENTICAL in both)

student : 136.1M embeddings + 104.4M layers = 240,522,240
teacher : 136.1M embeddings + 357.9M layers = 494,032,768

TOTAL param ratio   : 48.7%
NON-EMBEDDING ratio : 29.2%   (= 7/24 layers exactly)
```

The embedding matrix is **56.6% of the student** and **27.6% of the teacher**. It is
byte-for-byte the same tensor in both models. Counting it in a compression ratio
credits the method for parameters it never touched.

**The non-embedding ratio (29.2%) is the number that matters**, because:

- it equals the layer ratio (7/24), so it tracks **FLOPs and latency** per token;
- embedding lookup is a gather, not a matmul — nearly free at inference;
- it is the figure a reader familiar with transformer scaling will expect.

Framed correctly: **44.6% of learned skill retained on 29.2% of compute-bearing
weights.**

---

## Training

| Setting | Value | Source |
|---|---|---|
| Teacher | `Qwen/Qwen2.5-0.5B` | `loader.md` |
| Corpus | `HuggingFaceFW/fineweb-edu`, config `sample-10BT` | `loader.md` |
| Tokens trained | **200M** | project owner |
| Sequence length `T` | 2,048 | `loader.md` |
| Micro-batch `B` | 8 → 16,384 tokens/step | `loader.md` |
| Grad accumulation | 8 | `loader.md` |
| Effective batch | **131,072 tokens** | `loader.md` |
| Shuffle | reservoir, buffer 10,000 docs, seed 42 | `loader.md` |
| Loss | Cross-entropy + KL divergence to teacher | `info.md` |
| Train/val split | **by parquet shard file** — shard `000` reserved for val | `loader.md` |

### Data pipeline

FineWeb-Edu is **streamed**, never downloaded in full. The loader:

1. lists parquet shards under `sample/10BT/` and sorts them for stable ordering;
2. reserves the **first** shard (`000_00000.parquet`) for validation, everything
   else for training — `return shards[val_shards:], shards[:val_shards]`;
3. streams only the selected files, dropping every column but `text`;
4. reservoir-shuffles the train stream (val stays deterministic and unshuffled);
5. tokenizes in batches of 1,000 documents, appending `EOS` after each doc;
6. **packs** the token stream into contiguous `T+1` blocks and slices
   `x = chunk[:-1]`, `y = chunk[1:]`.

Splitting by file rather than by document hash guarantees structural disjointness —
there is no filter that could silently collide. Packing means **zero padding
tokens**: every token in every batch contributes gradient signal.

### Distillation objective

The student is trained against both the ground-truth next token and the teacher's
full output distribution:

```
loss = CE(student_logits, targets) + KL(teacher_probs ‖ student_logprobs)
```

The CE term anchors the student to the data; the KL term transfers the teacher's
*relative* probability mass — the "dark knowledge" about which wrong answers are
nearly right. Both were tracked separately during training (see below), which is
what makes the dynamics interpretable.

---

## Training dynamics and what the numbers meant


### Cross-entropy: 15.19 → 3.51

The starting loss of **15.19 is worse than random guessing**. Uniform prediction
over a 151,936-token vocabulary costs `ln(151,936) ≈ 11.93` nats. Scoring above
that means the truncated network was not merely uninformed — it was confidently
wrong, assigning high probability to garbage because the layer scales feeding the
output head were badly mismatched after depth reduction.

Converging to **3.51** corresponds to a training perplexity of `e^3.51 ≈ 33.4`.
For reference, a well-trained 24-layer 0.5B model reaches roughly 2.3–3.0 on
general English prose. The gap is the capacity cost of the 7-layer bottleneck: the
representation must be squeezed through a third of the depth before hitting a
151k-dimensional output head.

### KL divergence: stable at 1.03–1.2

This is the diagnostic that matters most in distillation, and stability is the
signal. Interpretation:

- **KL below ~0.2** would mean near-perfect teacher cloning — structurally
  impossible at 7 layers without collapsing confidence, so seeing it would imply a
  bug.
- **KL above ~3.0** would mean the student's distribution has diverged into a
  fundamentally different structure.
- **CE falling while KL stays flat** — what happened here — means the student is
  finding improvements the teacher agrees with, rather than exploiting
  dataset-specific shortcuts that drift out of the teacher's distribution.

Had CE dropped while KL *rose*, that would indicate the student was lowering loss
by memorizing corpus quirks — cheating, not learning.

### Gradient norm: 3.0–5.0

Stable gradient norms in this band indicate healthy optimization. Early steps hit
`gnorm 608.0` and even `inf` — the expected shock of a freshly truncated network.
Settling into a tight 3.0–5.0 oscillation at a 16k-token micro-batch means the
model stopped encountering numerical shocks and entered a smooth region of the
loss landscape. (Exploding gradients show as hundreds or thousands; vanishing
gradients decay toward 1e-4.)

---

## Evaluation methodology

`eval/eval_harness.py` scores student and teacher identically in a single process.

### Multiple choice: log-likelihood ranking

Nothing is generated or graded. For each question, every candidate answer is
scored by summing `log P(continuation | context)`, and the highest-scoring option
wins. This is the `lm-evaluation-harness` convention, and it is why a 240M base
model can be measured at all — it never has to *produce* an answer, only rank
candidates.

Two metrics are reported per task:

- **`acc`** — raw argmax over summed log-probabilities.
- **`acc_norm`** — normalized by continuation length **in characters**, which keeps
  models with different tokenizers comparable and stops long answers from being
  penalized simply for having more tokens.

The headline metric follows standard practice per benchmark:

| Task | Headline | Chance | Why |
|---|---|---|---|
| HellaSwag | `acc_norm` | 25% | Endings vary a lot in length; normalization is standard |
| ARC-Easy | `acc` | 25% | Correct answers are often short — char-normalization *hurts* here |
| PIQA | `acc` | 50% | Two long solutions of similar length; normalization changes little |

### Prompt formats

```
HellaSwag : "{activity_label}: {ctx_a} {ctx_b.capitalize()}"  + " {ending}"
ARC-Easy  : "Question: {question}\nAnswer:"                    + " {choice}"
PIQA      : "Question: {goal}\nAnswer:"                        + " {solution}"
```

HellaSwag text gets the standard cleanup (`[title]` → `. `, bracketed spans
stripped). Contexts are truncated **from the left** so the continuation always
survives, and continuation log-probs are read at exactly the right offsets.

### Perplexity

Token-level negative log-likelihood over **non-overlapping 1024-token chunks**.
Reported as `exp(total_nll / total_tokens)`. Two corpora:

- **WikiText-2 test** — clean encyclopedic prose, entirely outside the training
  distribution.
- **FineWeb-Edu** — the training distribution itself (see caveat below).

### Sanity check

The teacher's scores land where **Qwen2.5-0.5B** is normally reported (~52%
HellaSwag `acc_norm`, ~65% ARC-Easy, ~70% PIQA). That agreement is meaningful: it
validates the harness implementation, which in turn makes the student's numbers
trustworthy.

### Memory handling

Scoring a 151,936-vocab model is memory-hostile — a `(batch, seq_len, vocab)`
logit tensor reaches **4.4 GB** at batch 32 with 240-token sequences, and the
log-softmax needs a second tensor the same size. The harness therefore:

- batches on a **token budget** (`rows × padded_width`), not row count, so long
  sequences automatically get smaller batches;
- computes log-softmax in **row chunks**, capping peak memory at `chunk × vocab`;
- catches `OutOfMemoryError`, **splits the batch, and retries** rather than dying;
- **checkpoints results after every stage**, so a crash never costs completed work.

---


<!-- 0.00133% of the token used from teacher 15T -> student 200M -->

## Full results

Raw output: [`eval/eval_full.json`](eval/eval_full.json)

### Benchmarks (0-shot, full splits)

| Task | n | Metric | Student | Teacher | Chance | Net | Raw ret. | Adj. ret. |
|---|---|---|---|---|---|---|---|---|
| HellaSwag | 10,042 | acc_norm | 30.12% | 52.16% | 25% | −22.04pp | 57.7% | 18.9% |
| HellaSwag | 10,042 | acc | 28.32% | 40.62% | 25% | −12.30pp | 69.7% | 21.3% |
| ARC-Easy | 2,376 | acc | 48.15% | 64.60% | 25% | −16.45pp | 74.5% | 58.5% |
| ARC-Easy | 2,376 | acc_norm | 43.77% | 59.51% | 25% | −15.74pp | 73.6% | 54.4% |
| PIQA | 1,838 | acc | 61.43% | 70.24% | 50% | −8.81pp | 87.5% | 56.5% |
| PIQA | 1,838 | acc_norm | 60.17% | 70.13% | 50% | −9.96pp | 85.8% | 50.5% |

### Perplexity

| Corpus | Tokens | Student | Teacher | Ratio (T/S) | CE gap |
|---|---|---|---|---|---|
| FineWeb-Edu | 998,448 | 27.353 | 15.353 | 0.561 | +0.578 nats/token |
| WikiText-2 | 297,693 | 39.279 | 14.521 | 0.370 | +0.995 nats/token |

---

## Interpreting the results

### HellaSwag collapsed; ARC-Easy and PIQA largely survived

At **30.12% against a 25% floor**, the student is barely above guessing on
HellaSwag — 18.9% adjusted retention. Long multi-sentence plausibility judgment is
what depth reduction destroyed.

A revealing detail: length normalization lifts the teacher from 40.62% → 52.16%
(+11.5pp) but the student only from 28.32% → 30.12% (+1.8pp). Normalization can
only help a model that is *nearly* discriminating correctly. The student isn't, so
there is nothing for it to fix.

ARC-Easy (58.5%) and PIQA (56.5%) held roughly half. The pattern suggests
**factual and single-step physical knowledge survives depth reduction far better
than multi-step narrative coherence** — consistent with the intuition that depth
buys sequential composition, while width and embeddings carry lexical knowledge.

### The perplexity split shows domain specialization

The student is **0.578 nats/token** behind in-domain but **0.995 nats/token**
behind on WikiText — a 72% larger gap out-of-domain. With 200M tokens of
FineWeb-Edu distillation, the student recovered the *training distribution* much
more than general language modeling ability.

This is expected and worth stating plainly rather than hiding: it is the honest
scope of the claim. A reader should conclude "competent on educational web text,"
not "general-purpose."

### Why raw and adjusted diverge most on HellaSwag

HellaSwag is 4-way (25% floor) and the student sits near it, so almost all of its
raw score is the floor — raw 57.7% collapses to 18.9% adjusted. PIQA is 2-way
(50% floor) and the student is well above it, so raw 87.5% only falls to 56.5%.
**The closer a model is to chance, the more raw retention flatters it.**

---

## Reproducing the evaluation

```bash
pip install -U torch transformers datasets tqdm
```

### Locally

```bash
python eval/eval_harness.py --student infer_2 --limit 0
python eval/eval_harness.py --limit 500 --skip-ppl      # quick pass
python eval/eval_harness.py --limit 0 --fresh           # ignore all caches
```

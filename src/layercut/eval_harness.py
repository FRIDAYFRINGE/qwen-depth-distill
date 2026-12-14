"""Evaluation harness for the depth-pruned student and/or the teacher it came from.

Colab (T4), after mounting Drive and unzipping the student under /content --
paste this whole file into a cell and run it:

    !pip -q install -U transformers datasets
    <paste>            # CONFIG at the top of the file IS the run; edit it there
    run(student=True, teacher=True)

A pasted cell has no argv, so nothing you could type on a command line reaches
this file -- CONFIG is the only control surface, and `run(**kwargs)` overrides it.

WHICH MODELS RUN is two booleans, independent of where they load from:

    run(student=True,  teacher=False)   # student only
    run(student=False, teacher=True)    # teacher only
    run(student=True,  teacher=True)    # both, with retention columns

The paths moved out of the way to free those names: `student_path` /
`teacher_path` (CONFIG keys and `--student-path` / `--teacher-path`). Either
accepts the model folder itself, any parent of it, or a hub id.

As a script the CLI overrides CONFIG:

    python eval_student.py --teacher                 # add the teacher
    python eval_student.py --no-student --teacher    # teacher only
    python eval_student.py --limit 500               # smoke run
    python eval_student.py --tasks lambada_openai    # single task
    python eval_student.py --skip-ppl                # benchmarks only
    python eval_student.py --fresh                   # recompute, ignore cache

The two models are loaded and scored one at a time, never together, so peak
memory is whichever is larger -- not their sum.

WHAT IT SCORES

  multiple choice     hellaswag, arc_easy, piqa -- lm-eval-harness scoring: sum
                      log P(continuation | context) per option, argmax over
                      options, reported raw (acc) and length-normalized
                      (acc_norm, divided by continuation length in CHARACTERS).

  lambada_openai      last-word prediction. `acc` is greedy match over the whole
                      target, `perplexity` is exp(-mean per-doc loglikelihood) --
                      the lm-eval aggregation, which is per-word, not per-token.

  wikitext_lm         lm-eval `loglikelihood_rolling`: disjoint SEQ_LEN windows
  pile_10k            with one token of carry-over context, first token of each
                      document conditioned on EOT. Reports word_ppl, byte_ppl and
                      bits_per_byte alongside token ppl. Word and byte counts come
                      from the RAW document while the loglikelihood is scored on
                      the detokenized one -- an lm-eval quirk, reproduced here so
                      the numbers compare to published ones.

  wikitext            legacy token-level NLL over non-overlapping SEQ_LEN chunks
  fineweb_edu         of the concatenated corpus. These are what eval/*.json in
                      this repo holds; kept unchanged so those stay reproducible.
                      Not the same quantity as wikitext_lm -- do not mix them.

Finished stages are never recomputed: results are checkpointed after each stage,
so an interrupted run resumes where it stopped. Resuming is keyed per model on
the checkpoint identity and per run on the config that produced the cache, so a
different checkpoint -- or a smoke run vs a full sweep -- never inherits the
other's numbers. A role you are not running keeps whatever the file already had,
so a student-only rerun does not wipe the teacher's stages. --fresh ignores it.

With both models there is a retention number: chance-adjusted
`(student - chance) / (teacher - chance)`. With one there is only the chance
baseline: `above-chance` = (score - chance) / (1 - chance), how far the model has
moved from guessing toward a perfect score. A model that learned nothing scores 0.
"""

import argparse, gc, json, math, os, re, sys, time

# the Windows console defaults to cp1252 and dies on any non-latin-1 glyph
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
SEQ_LEN = 1024                           # matches train.py, and is the rolling window

# ============================== EDIT THIS BLOCK ==============================
# Pasting this file into a Colab cell leaves argparse with no argv to read, so
# THESE VALUES are the run -- there is nowhere else to pass a flag. (Running it
# as a script, or calling run(**kwargs), overrides any of them.) Every earlier
# surprise -- n=500, all five stages recomputed -- came from a default that was
# invisible at the point of pasting; they are all here now, and main() echoes
# the ones that matter before it does any work.
CONFIG = {
    # --- which models to score (the answer to "eval both, or just one?") ---
    "student":      True,
    "teacher":      False,

    # --- where each one loads from: model folder, ANY PARENT of it (the walk
    #     finds config.json + weights), or a hub id ---
    "student_path": "/content" if os.path.isdir("/content") else os.path.join(_HERE, "infer_2"),
    "teacher_path": "Qwen/Qwen2.5-0.5B",
    "student_name": None,        # report/cache identity; None = the folder's own name
    "teacher_name": None,

    "tasks":        "arc_easy,piqa,lambada_openai",   # + hellaswag
    "limit":        0,                   # docs per task; 0 = FULL split
    "skip_ppl":     False,               # True = benchmarks only
    "ppl_corpora":  "wikitext_lm,pile_10k",           # + wikitext, fineweb_edu (legacy)
    "ppl_tokens":   1_000_000,           # legacy corpora only; the lm ones read whole docs
    "fineweb_shard": 13,                 # training only read shard 0

    "batch_size":       32,              # T4-sized; 8 is the safe CPU/small-GPU value
    "max_batch_tokens": 4096,
    "softmax_chunk":    1024,
    "dtype":            "float32",       # bfloat16 needs Ampere+; a T4 is Turing

    # results prefix. A bare name lands in the output dir (Drive when mounted).
    # Keep this distinct from any file holding numbers you want to keep: a run
    # whose cache key does not match overwrites whatever prefix it is pointed at.
    "out":     "eval_lm",
    "out_dir": None,                     # None = Drive if mounted, else this folder
    "fresh":   False,                    # True = recompute, ignoring any cache
}
# =============================================================================

ROLES = ("student", "teacher")

# headline metric per task, and the score a model gets for guessing
HEADLINE = {"hellaswag": "acc_norm", "arc_easy": "acc", "piqa": "acc",
            "lambada_openai": "acc"}
CHANCE   = {"hellaswag": 0.25, "arc_easy": 0.25, "piqa": 0.50,
            "lambada_openai": 0.0}

# Bump when the CLI surface or the results schema changes. MODE is stamped into
# the cache: a results file written by a harness with a different results shape
# must not be resumed by this one.
__version__ = "2026-08-01"
MODE = "roles_v2"

# There is deliberately no table of previously-measured results here. An earlier
# revision hard-coded four stages from a 2026-07-23 T4 run and adopted them when
# the config matched; because two checkpoints of the same shape key identically on
# config alone, a new student silently inherited the old one's scores. Every number
# this harness reports is measured in the run that reports it.

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DTYPES = {"float32": torch.float32, "fp32": torch.float32,
          "float16": torch.float16, "fp16": torch.float16,
          "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}


def model_key(path):
    """Identity of a checkpoint for cache keying: the folder name (or hub repo),
    which is what distinguishes two same-shaped checkpoints."""
    return os.path.basename(os.path.normpath(path))


HUB_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


def resolve_model(path, role="student"):
    """Accepts the model folder itself or any parent of it (the Colab case, where
    the unzip lands somewhere under /content), or a hub id."""
    if not os.path.isdir(path):
        # Only something SHAPED like a hub id may be passed through. A path that
        # merely does not exist must fail here and say so: handing '/content/infer_2'
        # to transformers gets you "Repo id must be in the form 'namespace/repo_name'",
        # which reads like a syntax complaint and hides the real cause -- the folder
        # is missing, usually a recycled runtime or an unzip that never ran.
        if HUB_ID.match(path) and not os.path.isabs(path):
            return path
        parent = os.path.dirname(os.path.normpath(path)) or "."
        siblings = sorted(d for d in os.listdir(parent)
                          if os.path.isdir(os.path.join(parent, d))) \
                   if os.path.isdir(parent) else []
        raise FileNotFoundError(
            f"{role}_path {path} does not exist.\n"
            + (f"  folders in {parent}: {', '.join(siblings) or '(none)'}\n" if siblings
               else f"  {parent} does not exist either\n")
            + '  did the unzip cell run, and finish?  !unzip "/content/drive/MyDrive/'
              'infer_2.zip" -d "/content/"\n'
              "  (a recycled Colab runtime wipes /content -- re-run mount + unzip)")
    for dirpath, _, files in os.walk(path):
        if "config.json" in files and any(f.endswith((".safetensors", ".bin")) for f in files):
            return dirpath
    raise FileNotFoundError(f"no config.json + weights under {path} -- unzip may be incomplete")


def default_out_dir():
    """Drive when it is mounted, so results survive the runtime being recycled."""
    if os.path.isdir("/content/drive/MyDrive"):
        return "/content/drive/MyDrive/june_eval"
    if os.path.isdir("/content"):
        return "/content/june_eval"
    return _HERE


def in_notebook():
    """True under an IPython kernel, where sys.argv belongs to the kernel launcher
    ('-f .../kernel-xxx.json') and must not be parsed as ours."""
    return "ipykernel" in sys.modules


# ---------------------------------------------------------------- task builders
# Each builder returns a list of {"ctx": str, "conts": [str], "gold": int}.

def _hs_clean(text):
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def build_hellaswag(limit):
    ds = load_dataset("Rowan/hellaswag", split="validation")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    docs = []
    for d in ds:
        ctx = _hs_clean(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize())
        docs.append({"ctx": ctx,
                     "conts": [" " + _hs_clean(e) for e in d["endings"]],
                     "gold": int(d["label"])})
    return docs


def build_arc_easy(limit):
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    docs = []
    for d in ds:
        labels, texts = d["choices"]["label"], d["choices"]["text"]
        if d["answerKey"] not in labels:       # a handful of rows carry bad keys
            continue
        docs.append({"ctx": f"Question: {d['question']}\nAnswer:",
                     "conts": [" " + t for t in texts],
                     "gold": labels.index(d["answerKey"])})
    return docs


def build_piqa(limit):
    # the canonical ybisk/piqa is a loading script (dead in datasets>=4); the
    # auto-converted parquet branch carries identical rows
    ds = load_dataset("ybisk/piqa", split="validation", revision="refs/convert/parquet")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [{"ctx": f"Question: {d['goal']}\nAnswer:",
             "conts": [" " + d["sol1"], " " + d["sol2"]],
             "gold": int(d["label"])} for d in ds]


def build_lambada_openai(limit):
    """lm-eval's split: context is the passage minus its final whitespace-delimited
    word, target is that word with its leading space."""
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    docs = []
    for d in ds:
        words = d["text"].split(" ")
        docs.append({"ctx": " ".join(words[:-1]),
                     "conts": [" " + words[-1]],
                     "gold": 0})
    return docs


BUILDERS = {"hellaswag": build_hellaswag, "arc_easy": build_arc_easy,
            "piqa": build_piqa, "lambada_openai": build_lambada_openai}


# ------------------------------------------------------------------- scoring
def token_logprobs(logits, targets, chunk_rows=1024):
    """log P(target) per position without ever materializing a (B, L, V) float
    log-softmax -- that tensor is ~4.4 GB at B=32, L=240, V=151936 and is what
    OOMs a T4. Chunking caps the peak at chunk_rows * V instead."""
    B, L, V = logits.shape
    flat, tgt = logits.reshape(-1, V), targets.reshape(-1)
    out = torch.empty(flat.size(0), device=flat.device, dtype=torch.float32)
    for i in range(0, flat.size(0), chunk_rows):
        sl = flat[i:i + chunk_rows].float()
        lp = F.log_softmax(sl, dim=-1)
        out[i:i + chunk_rows] = lp.gather(-1, tgt[i:i + chunk_rows, None]).squeeze(-1)
        del sl, lp
    return out.view(B, L)


def _plan_batches(enc, max_tokens, max_rows):
    """enc is sorted longest-first, so the head of each batch sets its padded width.
    Budgeting on B*L (not B) keeps long-sequence batches small automatically."""
    batches, cur = [], []
    for e in enc:
        width = len(cur[0][1]) if cur else len(e[1])
        if cur and ((len(cur) + 1) * width > max_tokens or len(cur) >= max_rows):
            batches.append(cur)
            cur = []
        cur.append(e)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def _run_batch(model, batch, pad, dev, out, chunk_rows):
    L = max(len(ids) for _, ids, _ in batch)
    inp  = torch.full((len(batch), L), pad, dtype=torch.long)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    for r, (_, ids, _) in enumerate(batch):
        inp[r, :len(ids)] = torch.tensor(ids)
        attn[r, :len(ids)] = 1
    inp, attn = inp.to(dev), attn.to(dev)

    logits = model(input_ids=inp, attention_mask=attn).logits
    # greedy match is what lambada's acc is; argmax adds a (B, L) int tensor, not
    # another (B, L, V) float, so it is free next to the logits already resident
    pred = logits[:, :-1, :].argmax(-1)
    tok_lp = token_logprobs(logits[:, :-1, :], inp[:, 1:], chunk_rows)
    del logits
    tgt = inp[:, 1:]

    for r, (idx, ids, n_cont) in enumerate(batch):
        # continuation occupies ids[len-n_cont:]; shift by 1 for next-token logprobs
        lo, hi = len(ids) - n_cont - 1, len(ids) - 1
        greedy = bool((pred[r, lo:hi] == tgt[r, lo:hi]).all().item())
        out[idx] = (tok_lp[r, lo:hi].sum().item(), n_cont, greedy)
    del inp, attn, tok_lp, pred


def score_requests(model, tok, reqs, max_tokens, max_rows, chunk_rows, desc):
    """reqs: list of (ctx, cont). Returns list of (sum_logprob, n_cont_tokens, is_greedy)."""
    dev = next(model.parameters()).device
    enc = []
    for i, (ctx, cont) in enumerate(reqs):
        c_ids = tok(ctx, add_special_tokens=False).input_ids
        x_ids = tok(cont, add_special_tokens=False).input_ids
        # truncate from the LEFT so the continuation always survives
        ids = (c_ids + x_ids)[-SEQ_LEN:]
        enc.append((i, ids, len(x_ids)))

    enc.sort(key=lambda e: -len(e[1]))
    out = [None] * len(reqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    pending = _plan_batches(enc, max_tokens, max_rows)
    with tqdm(total=len(enc), desc=desc, leave=False) as bar:
        while pending:
            batch = pending.pop(0)
            try:
                _run_batch(model, batch, pad, dev, out, chunk_rows)
                bar.update(len(batch))
            except torch.OutOfMemoryError:
                # halve and retry rather than lose the run; single rows fall back
                # to a smaller softmax chunk
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    if chunk_rows <= 64:
                        # nothing left to give -- retrying would spin forever
                        raise
                    chunk_rows = max(64, chunk_rows // 2)
                    print(f"\n  OOM on a single sequence (len {len(batch[0][1])}); "
                          f"softmax chunk -> {chunk_rows}")
                    pending.insert(0, batch)
                else:
                    mid = len(batch) // 2
                    print(f"\n  OOM on batch of {len(batch)}; splitting")
                    pending[:0] = [batch[:mid], batch[mid:]]
    return out


def run_choice_task(model, tok, docs, max_tokens, max_rows, chunk_rows, desc):
    reqs, spans = [], []
    for d in docs:
        spans.append((len(reqs), len(d["conts"])))
        reqs.extend((d["ctx"], c) for c in d["conts"])

    scored = score_requests(model, tok, reqs, max_tokens, max_rows, chunk_rows, desc)

    hits, hits_norm = 0, 0
    for d, (start, n) in zip(docs, spans):
        lps = [scored[start + j][0] for j in range(n)]
        # acc_norm divides by continuation length in CHARACTERS, not tokens, so
        # models with different tokenizers stay comparable
        norm = [lp / max(len(d["conts"][j]), 1) for j, lp in enumerate(lps)]
        hits      += int(max(range(n), key=lambda j: lps[j])  == d["gold"])
        hits_norm += int(max(range(n), key=lambda j: norm[j]) == d["gold"])
    return {"acc": hits / len(docs), "acc_norm": hits_norm / len(docs), "n": len(docs)}


def run_lambada(model, tok, docs, max_tokens, max_rows, chunk_rows, desc):
    """acc = the whole target is the greedy continuation. perplexity = lm-eval's
    `perplexity` aggregation, exp(-mean per-DOC loglikelihood): per word, not per
    token, since the target is one word however many tokens that took."""
    reqs = [(d["ctx"], d["conts"][0]) for d in docs]
    scored = score_requests(model, tok, reqs, max_tokens, max_rows, chunk_rows, desc)
    lls = [s[0] for s in scored]
    return {"acc": sum(int(s[2]) for s in scored) / len(scored),
            "perplexity": math.exp(-sum(lls) / len(lls)),
            "n": len(docs)}


# ---------------------------------------------------------------- perplexity
def load_ppl_corpus(name, tok, target_tokens, fineweb_shard):
    """Legacy path: a flat list of token ids from a corpus the student never
    trained on, scored as one concatenated stream."""
    if name == "wikitext":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        texts = (t for t in ds["text"] if t.strip())
    elif name == "fineweb_edu":
        # train.py took 10M tokens (~17k docs) off a seed-42 shuffle of the head of
        # the stream, so it never left shard 000. Reading a late shard is disjoint
        # by construction and costs one file instead of skipping 100k streamed rows.
        ds = load_dataset("HuggingFaceFW/fineweb-edu",
                          data_files={"train": [f"sample/10BT/{fineweb_shard:03d}_00000.parquet"]},
                          split="train", streaming=True)
        texts = (r["text"] for r in ds)
    else:
        raise ValueError(name)

    ids = []
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False).input_ids)
        if len(ids) >= target_tokens:
            break
    return ids[:target_tokens]


@torch.no_grad()
def perplexity(model, ids, desc):
    dev = next(model.parameters()).device
    n = (len(ids) // SEQ_LEN) * SEQ_LEN
    chunks = torch.tensor(ids[:n], dtype=torch.long).view(-1, SEQ_LEN)
    total_nll, total_tok = 0.0, 0
    for i in tqdm(range(len(chunks)), desc=desc, leave=False):
        batch = chunks[i:i + 1].to(dev)
        logits = model(batch).logits.float()
        nll = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)),
                              batch[:, 1:].reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_tok += batch.numel() - 1
    return math.exp(total_nll / total_tok), total_tok


# ------------------------------------------------- lm-eval rolling perplexity
def wikitext_detokenizer(string):
    """lm-eval's preprocessing for the wikitext family. The corpus ships
    pre-tokenized (' @-@ ', ' , ', '= = ='); scoring it raw measures the
    tokenization, not the model."""
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
    string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
    string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
    string = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")
    return string


def load_lm_docs(name, limit):
    """Documents for the rolling-loglikelihood corpora. `score_text` is what the
    model sees; `count_text` is what words and bytes are counted on. They differ
    for wikitext because lm-eval counts on the raw page and scores the detokenized
    one -- keeping that asymmetry is the only way these numbers compare to
    published ones."""
    if name == "wikitext_lm":
        ds = load_dataset("EleutherAI/wikitext_document_level",
                          "wikitext-2-raw-v1", split="test")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        return [{"score_text": wikitext_detokenizer(d["page"]), "count_text": d["page"]}
                for d in ds]
    if name == "pile_10k":
        ds = load_dataset("NeelNanda/pile-10k", split="train")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        return [{"score_text": d["text"], "count_text": d["text"]} for d in ds]
    raise ValueError(name)


LM_CORPORA = ("wikitext_lm", "pile_10k")


@torch.no_grad()
def rolling_loglikelihood(model, docs_ids, eot, max_rows, max_tokens, chunk_rows, desc):
    """Total loglikelihood per document, lm-eval `loglikelihood_rolling` semantics:
    disjoint windows of SEQ_LEN carrying one token of context from the previous
    window, and the document's first token conditioned on EOT. Every token of the
    document is scored exactly once."""
    dev = next(model.parameters()).device
    stride = max(1, SEQ_LEN - 1)

    windows = []                            # (doc_index, input_ids)
    for di, ids in enumerate(docs_ids):
        prev = eot
        for i in range(0, len(ids), stride):
            seg = ids[i:i + stride]
            windows.append((di, [prev] + seg))
            prev = seg[-1]

    totals = [0.0] * len(docs_ids)
    rows = max(1, min(max_rows, max_tokens // SEQ_LEN))
    pending = [windows[i:i + rows] for i in range(0, len(windows), rows)]

    with tqdm(total=len(windows), desc=desc, leave=False) as bar:
        while pending:
            batch = pending.pop(0)
            try:
                L = max(len(w) for _, w in batch)
                inp  = torch.full((len(batch), L), eot, dtype=torch.long)
                attn = torch.zeros((len(batch), L), dtype=torch.long)
                for r, (_, w) in enumerate(batch):
                    inp[r, :len(w)] = torch.tensor(w)
                    attn[r, :len(w)] = 1
                inp, attn = inp.to(dev), attn.to(dev)

                logits = model(input_ids=inp, attention_mask=attn).logits
                lp = token_logprobs(logits[:, :-1, :], inp[:, 1:], chunk_rows)
                del logits
                for r, (di, w) in enumerate(batch):
                    # positions past len(w)-1 are padding and are never read
                    totals[di] += lp[r, :len(w) - 1].sum().item()
                del inp, attn, lp
                bar.update(len(batch))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    if chunk_rows <= 64:
                        raise
                    chunk_rows = max(64, chunk_rows // 2)
                    print(f"\n  OOM on one window; softmax chunk -> {chunk_rows}")
                    pending.insert(0, batch)
                else:
                    mid = len(batch) // 2
                    print(f"\n  OOM on batch of {len(batch)}; splitting")
                    pending[:0] = [batch[:mid], batch[mid:]]
    return totals


def lm_perplexity(model, tok, docs, max_rows, max_tokens, chunk_rows, desc):
    eot = tok.eos_token_id
    if eot is None:
        eot = tok.pad_token_id if tok.pad_token_id is not None else 0

    ids_per_doc = [tok(d["score_text"], add_special_tokens=False).input_ids for d in docs]
    keep = [i for i, ids in enumerate(ids_per_doc) if ids]
    if not keep:
        raise ValueError("every document tokenized empty")

    lls = rolling_loglikelihood(model, [ids_per_doc[i] for i in keep], eot,
                                max_rows, max_tokens, chunk_rows, desc)
    total_ll = sum(lls)
    n_tok   = sum(len(ids_per_doc[i]) for i in keep)
    n_words = sum(len(re.split(r"\s+", docs[i]["count_text"])) for i in keep)
    n_bytes = sum(len(docs[i]["count_text"].encode("utf-8")) for i in keep)

    return {"token_ppl":     math.exp(-total_ll / n_tok),
            "word_ppl":      math.exp(-total_ll / n_words),
            "byte_ppl":      math.exp(-total_ll / n_bytes),
            "bits_per_byte": -total_ll / n_bytes / math.log(2),
            "tokens": n_tok, "words": n_words, "bytes": n_bytes, "docs": len(keep)}


# --------------------------------------------------------------------- report
def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def num(x, fmt="{:.3f}"):
    return "—" if x is None else fmt.format(x)


# (json key, label) in the order they are reported. Legacy stages carry only
# "ppl"; render falls back to it so an old cache still tabulates.
PPL_ROWS = [("token_ppl", "token ppl"), ("word_ppl", "word ppl"),
            ("byte_ppl", "byte ppl"), ("bits_per_byte", "bits/byte")]


def _ppl_value(entry, key):
    if key == "token_ppl" and "token_ppl" not in entry:
        return entry.get("ppl")
    return entry.get(key)


def render(results, meta):
    roles = [r for r in ROLES if results.get(r, {}).get("ppl") or results.get(r, {}).get("tasks")]
    both = len(roles) == 2
    L = []

    title = " vs ".join(
        f"`{meta['models'][r]['name']}` ({meta['models'][r]['params']/1e6:.0f}M, "
        f"{meta['models'][r]['layers']}L)" for r in roles if r in meta.get("models", {}))
    L.append(f"# Evaluation — {title or 'no models'}\n")

    # A stage carrying "src" was not measured by the run that writes this report --
    # it was seeded from elsewhere. Mark every such number at the point of use, so
    # no one reads the table as a single self-consistent measurement.
    notes, marks = [], {}
    for r in roles:
        for group in ("ppl", "tasks"):
            for stage, v in results.get(r, {}).get(group, {}).items():
                if isinstance(v, dict) and v.get("src"):
                    marks[(r, stage)] = f" [^{len(notes) + 1}]"
                    notes.append(f"[^{len(notes) + 1}]: `{r}`/`{stage}` — {v['src']}")

    def mark(stage):
        return "".join(marks.get((r, stage), "") for r in roles)

    ppl_stages = []
    for r in roles:
        for s in results[r].get("ppl", {}):
            if s not in ppl_stages:
                ppl_stages.append(s)
    if ppl_stages:
        L.append("## Perplexity (lower is better)\n")
        L.append("| corpus | metric | " + " | ".join(roles) + " |")
        L.append("|---|---|" + "---|" * len(roles))
        for stage in ppl_stages:
            entries = {r: results[r].get("ppl", {}).get(stage) or {} for r in roles}
            for key, label in PPL_ROWS:
                vals = {r: _ppl_value(entries[r], key) for r in roles}
                if all(v is None for v in vals.values()):
                    continue
                fmt = "{:.4f}" if key == "bits_per_byte" else "{:.2f}"
                L.append(f"| {stage}{mark(stage)} | {label} | "
                         + " | ".join(num(vals[r], fmt) for r in roles) + " |")
        L.append("")
        sizes = []
        for stage in ppl_stages:
            e = next((results[r]["ppl"][stage] for r in roles
                      if stage in results[r].get("ppl", {})), {})
            if e.get("tokens"):
                sizes.append(f"{stage} {e['tokens']:,} tok"
                             + (f" / {e['docs']:,} docs" if e.get("docs") else ""))
        if sizes:
            L.append("Scored over: " + "; ".join(sizes) + ".")
            L.append("")

    task_stages = []
    for r in roles:
        for s in results[r].get("tasks", {}):
            if s not in task_stages:
                task_stages.append(s)
    if task_stages:
        L.append("## Benchmarks (0-shot)\n")
        head = ["task", "n", "metric"] + list(roles) + ["chance"]
        head += ["retention"] if both else ["above-chance"]
        L.append("| " + " | ".join(head) + " |")
        L.append("|" + "---|" * len(head))
        agg = []
        for task in task_stages:
            m, ch = HEADLINE[task], CHANCE[task]
            entries = {r: results[r].get("tasks", {}).get(task) or {} for r in roles}
            vals = {r: entries[r].get(m) for r in roles}
            n = next((f"{e['n']:,}" for e in entries.values() if e.get("n")), "—")
            if both:
                s, t = vals["student"], vals["teacher"]
                last = None if s is None or t is None or t == ch else (s - ch) / (t - ch)
            else:
                v = vals[roles[0]]
                last = None if v is None else (v - ch) / (1 - ch)
            if last is not None:
                agg.append(last)
            L.append(f"| {task}{mark(task)} | {n} | {m} | "
                     + " | ".join(pct(vals[r]) for r in roles)
                     + f" | {pct(ch)} | {pct(last)} |")
        if agg:
            L.append("| **mean** | | |" + " |" * len(roles)
                     + f" | **{pct(sum(agg)/len(agg))}** |")
        L.append("")
        if both:
            L.append("`retention` = (student - chance) / (teacher - chance). Raw ratios "
                     "overstate retention badly on a task sitting near its chance floor: "
                     "most of the score is floor, not capability.")
        else:
            L.append("`above-chance` = (score - chance) / (1 - chance) -- the honest number, "
                     "since a model that learned nothing still scores at chance. 0% means it "
                     "is guessing; 100% would be a perfect score.")

        lam = {r: results[r].get("tasks", {}).get("lambada_openai") for r in roles}
        if any(v and v.get("perplexity") for v in lam.values()):
            L.append("")
            L.append("LAMBADA perplexity (per target word): "
                     + ", ".join(f"{r} {num(lam[r].get('perplexity') if lam[r] else None, '{:.2f}')}"
                                 for r in roles) + ".")

    if notes:
        L.append("")
        L.append("### Provenance\n")
        L.append("Numbers below were **not** measured by the run that wrote this report:\n")
        L.extend(notes)
    return "\n".join(L)


# ----------------------------------------------------------------------- main
def build_parser():
    """Every default comes from CONFIG, so the pasted-into-a-cell path and the CLI
    path cannot drift apart -- there is one place to look for what a run will do.
    Every boolean gets an explicit negative form, so run(teacher=False) can turn
    something off that CONFIG turned on."""
    C = CONFIG
    p = argparse.ArgumentParser()
    for role in ROLES:
        p.add_argument(f"--{role}", dest=role, action="store_true", default=C[role],
                       help=f"score the {role}")
        p.add_argument(f"--no-{role}", dest=role, action="store_false",
                       help=f"skip the {role}")
        p.add_argument(f"--{role}-path", default=C[f"{role}_path"],
                       help="model folder, any parent of it, or a hub id")
        p.add_argument(f"--{role}-name", default=C[f"{role}_name"],
                       help="identity used for cache keying and the report header "
                            "(default: the folder name)")
    p.add_argument("--tasks", default=C["tasks"])
    p.add_argument("--limit", type=int, default=C["limit"],
                   help="docs per task; 0 = full split")
    p.add_argument("--batch-size", type=int, default=C["batch_size"],
                   help="max rows per batch")
    p.add_argument("--max-batch-tokens", type=int, default=C["max_batch_tokens"],
                   help="cap on padded rows*cols per batch -- this, not --batch-size, "
                        "is what bounds the (B,L,V) logits that cause OOM")
    p.add_argument("--softmax-chunk", type=int, default=C["softmax_chunk"],
                   help="rows per log-softmax slice; lower if still tight on memory")
    p.add_argument("--dtype", default=C["dtype"], choices=sorted(DTYPES),
                   help="bfloat16/float16 halve memory and are ~2x faster, but need "
                        "Ampere+; on a T4 they are emulated and slower than float32")
    p.add_argument("--fresh", action="store_true", default=C["fresh"],
                   help="recompute everything, ignoring any existing <out>.json "
                        "(default is to resume and skip finished stages)")
    p.add_argument("--no-fresh", dest="fresh", action="store_false")
    p.add_argument("--ppl-corpora", default=C["ppl_corpora"])
    p.add_argument("--ppl-tokens", type=int, default=C["ppl_tokens"],
                   help="legacy wikitext/fineweb_edu only; wikitext_lm and pile_10k "
                        "score whole documents and are bounded by --limit instead")
    p.add_argument("--fineweb-shard", type=int, default=C["fineweb_shard"],
                   help="sample-10BT shard for the ppl slice; training only read shard 0")
    # both directions, since CONFIG may set either as the default
    p.add_argument("--skip-ppl", dest="skip_ppl", action="store_true",
                   default=C["skip_ppl"], help="benchmarks only")
    p.add_argument("--ppl", "--no-skip-ppl", dest="skip_ppl", action="store_false",
                   help="force perplexity on when CONFIG skips it")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default=C["out_dir"],
                   help="default: Drive if mounted, else this file's folder")
    p.add_argument("--out", default=C["out"],
                   help="results prefix; a bare name lands in <out-dir>. None = "
                        "<out-dir>/eval_full or <out-dir>/eval_limitN, limit-keyed so a "
                        "smoke run and a full sweep never share a file")
    return p


def run(**kwargs):
    """Cell-friendly entry point:

        run(student=True, teacher=True)              # both
        run(student=True, teacher=False, limit=500)  # student smoke run
    """
    argv = []
    for k, v in kwargs.items():
        flag = k.replace("_", "-")
        if isinstance(v, bool):
            argv.append(f"--{flag}" if v else f"--no-{flag}")
        else:
            argv += [f"--{flag}", str(v)]
    return main(argv)


def load_model(path, dtype, dev):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(dev).eval()
    return tok, model


def main(argv=None):
    if argv is None:
        argv = [] if in_notebook() else sys.argv[1:]
    args, unknown = build_parser().parse_known_args(argv)
    if unknown:
        print(f"ignoring unrecognized args: {unknown}")

    roles = [r for r in ROLES if getattr(args, r)]
    if not roles:
        print("nothing to do: student=False and teacher=False. "
              "Call run(student=True) or run(teacher=True).")
        return

    dev = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    tasks = [t for t in args.tasks.split(",") if t]
    unknown_tasks = [t for t in tasks if t not in BUILDERS]
    if unknown_tasks:
        raise ValueError(f"unknown task(s) {unknown_tasks}; known: {sorted(BUILDERS)}")
    t0 = time.time()

    paths = {r: resolve_model(getattr(args, f"{r}_path"), r) for r in roles}
    names = {r: getattr(args, f"{r}_name") or model_key(paths[r]) for r in roles}

    out_dir = args.out_dir or default_out_dir()
    os.makedirs(out_dir, exist_ok=True)
    stem = "eval_full" if args.limit == 0 else f"eval_limit{args.limit}"
    out = args.out or stem
    if not os.path.isabs(out):                   # a bare name lands in the output dir
        out = os.path.join(out_dir, out)

    print(f"device: {dev} / {args.dtype}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    if dev.type == "cpu" and os.path.isdir("/content"):
        print("\n!! no GPU visible -- Runtime > Change runtime type > T4 GPU.\n"
              "   Continuing on CPU; full splits will take hours.\n")
    # echo what the run will actually do. n=500 came as a surprise once because the
    # limit was a default nobody could see from the call site.
    print("scoring: " + ", ".join(f"{r}={names[r]} ({paths[r]})" for r in roles))
    print(f"results: {out}.{{json,md}}")
    print(f"tasks:   {', '.join(tasks) or '(none)'}   limit: "
          f"{'0 (FULL splits)' if args.limit == 0 else f'{args.limit} docs/task'}")
    print(f"ppl:     {'skipped' if args.skip_ppl else args.ppl_corpora}"
          f"   batch: {args.batch_size} rows / {args.max_batch_tokens} tokens")

    corpora = [] if args.skip_ppl else [c for c in args.ppl_corpora.split(",") if c]

    results = {r: {"ppl": {}, "tasks": {}} for r in ROLES}
    models_meta = {}

    if not args.fresh and os.path.exists(f"{out}.json"):
        with open(f"{out}.json", encoding="utf-8") as f:
            prior = json.load(f)
        pm = prior.get("meta", {})
        run_key = (args.limit, args.ppl_tokens, args.fineweb_shard, MODE)
        pri_key = (pm.get("limit"), pm.get("ppl_tokens"), pm.get("fineweb_shard"),
                   pm.get("mode"))
        if run_key != pri_key:
            # a 200-doc smoke run must never be reused as if it were the full sweep,
            # and a cache from a harness with a different results shape is rejected here
            print(f"ignoring cache at {out}.json -- it was built with limit={pri_key[0]}, "
                  f"ppl_tokens={pri_key[1]}, shard={pri_key[2]}, mode={pri_key[3]}; now "
                  f"limit={args.limit}, ppl_tokens={args.ppl_tokens:,}, "
                  f"shard={args.fineweb_shard}, mode={MODE}")
        else:
            for r in ROLES:
                pr = (pm.get("models") or {}).get(r)
                if not pr:
                    continue
                if r in roles and pr.get("name") != names[r]:
                    # same shape, different checkpoint -- nothing downstream would
                    # catch the swap, so drop it rather than inherit its scores
                    print(f"ignoring cached {r} stages (were {pr.get('name')}, "
                          f"now {names[r]})")
                    continue
                # a role we are NOT running keeps its numbers: a student-only rerun
                # must not wipe the teacher out of the results file
                results[r] = prior.get("results", {}).get(r, {"ppl": {}, "tasks": {}})
                results[r].setdefault("ppl", {})
                results[r].setdefault("tasks", {})
                models_meta[r] = pr
                done = list(results[r]["ppl"]) + list(results[r]["tasks"])
                print(f"resuming {r}={pr.get('name')} -- already done: "
                      f"{', '.join(done) if done else '(nothing)'}")

    meta = {"mode": MODE, "harness_version": __version__, "roles": roles,
            "models": models_meta, "limit": args.limit, "dtype": args.dtype,
            "ppl_tokens": args.ppl_tokens, "fineweb_shard": args.fineweb_shard,
            "max_batch_tokens": args.max_batch_tokens, "device": str(dev)}

    def checkpoint():
        """Written after every stage -- an OOM three tasks in must never cost the
        two that already finished."""
        meta["runtime_sec"] = round(time.time() - t0, 1)
        with open(f"{out}.json", "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "results": results}, f, indent=2)
        with open(f"{out}.md", "w", encoding="utf-8") as f:
            f.write(render(results, meta) + "\n")

    def free():
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    for role in roles:
        todo = [c for c in corpora if c not in results[role]["ppl"]] \
             + [t for t in tasks if t not in results[role]["tasks"]]
        print(f"\n{'='*70}\n{role}: {names[role]} -- {len(todo)} stage(s): "
              f"{', '.join(todo) if todo else '(nothing; all cached)'}\n{'='*70}")

        tok, model = load_model(paths[role], dtype, dev)
        n_params = sum(q.numel() for q in model.parameters())
        print(f"  {n_params/1e6:7.1f}M params  {model.config.num_hidden_layers} layers  "
              f"vocab {model.config.vocab_size}")
        meta["models"][role] = {"name": names[role], "path": paths[role],
                                "params": n_params,
                                "layers": model.config.num_hidden_layers}

        for corpus in corpora:
            if corpus in results[role]["ppl"]:
                print(f"\n[{role}] perplexity :: {corpus}  [cached, skipping]")
                continue
            print(f"\n[{role}] perplexity :: {corpus}")
            if corpus in LM_CORPORA:
                docs = load_lm_docs(corpus, args.limit)
                entry = lm_perplexity(model, tok, docs, args.batch_size,
                                      args.max_batch_tokens, args.softmax_chunk,
                                      f"  {role}")
                print(f"  word ppl {entry['word_ppl']:8.3f}   byte ppl "
                      f"{entry['byte_ppl']:6.3f}   bits/byte {entry['bits_per_byte']:.4f}"
                      f"   token ppl {entry['token_ppl']:7.3f}"
                      f"   ({entry['docs']:,} docs / {entry['tokens']:,} tok)")
            else:
                ids = load_ppl_corpus(corpus, tok, args.ppl_tokens, args.fineweb_shard)
                ppl, ntok = perplexity(model, ids, f"  {role}")
                # "ppl" stays for anything already reading these files; "token_ppl"
                # is the name the lm corpora use for the same quantity
                entry = {"ppl": ppl, "token_ppl": ppl, "tokens": ntok}
                print(f"  ppl {ppl:8.3f}  over {ntok:,} tokens")
            results[role]["ppl"][corpus] = entry
            free()
            checkpoint()

        for task in tasks:
            if task in results[role]["tasks"]:
                print(f"\n[{role}] {task}  [cached, skipping]")
                continue
            print(f"\n[{role}] {task}")
            docs = BUILDERS[task](args.limit)
            if task == "lambada_openai":
                entry = run_lambada(model, tok, docs, args.max_batch_tokens,
                                    args.batch_size, args.softmax_chunk, f"  {role}")
                print(f"  acc {entry['acc']:.4f}  ppl {entry['perplexity']:.3f}  "
                      f"(n={entry['n']})")
            else:
                entry = run_choice_task(model, tok, docs, args.max_batch_tokens,
                                        args.batch_size, args.softmax_chunk, f"  {role}")
                print(f"  acc {entry['acc']:.4f}  acc_norm {entry['acc_norm']:.4f}  "
                      f"(n={entry['n']})")
            results[role]["tasks"][task] = entry
            free()
            checkpoint()

        del model, tok
        free()

    checkpoint()
    print("\n" + render(results, meta))
    print(f"\nwrote {out}.json / {out}.md in {meta['runtime_sec']}s")


if __name__ == "__main__":
    main()

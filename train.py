import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


import time
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from huggingface_hub import HfApi
from datasets.distributed import split_dataset_by_node
import math
import contextlib



# > hyperparams
MODEL_NAME    = "Qwen/Qwen2.5-0.5B"
PERSIST_DIR   = "/workspace/looped_qwen_recovery"
DATASET_NAME    = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG  = "sample-10BT"
DATASET_SPLIT   = "train"

T         = 2048
B      = 8
MAX_TOKENS      = 800_000_000

SHUFFLE_BUFFER  = 10_00
TOK_BATCH       = 1_000
PREFETCH_FACTOR = 4
SEED            = 42
VAL_SHARDS = 1

NUM_WORKERS     = 0 if os.name == "nt" else 4
PIN_MEMORY      = torch.cuda.is_available()


total_batch_size =  131072
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model initialization
student = AutoModelForCausalLM.from_pretrained('qwen/qwen2.5-0.5B', attn_implementation='sdpa')
tokenizer = AutoTokenizer.from_pretrained('qwen/qwen2.5-0.5B')
print(student)

# stepwise-layer
def extract_layers(model, layer_indices):

    old_layers = model.model.layers
    kept = torch.nn.ModuleList([old_layers[i] for i in layer_indices])

    del model.model.layers
    model.model.layers = kept
    model.config.num_hidden_layers = len(layer_indices)

    print(f"Kept layers {layer_indices} → stack is now {len(layer_indices)} layers")
    return model

student = extract_layers(student,[0,3,7,11,15,19,23])
print(student)
model = student
teacher = AutoModelForCausalLM.from_pretrained('qwen/qwen2.5-0.5B', attn_implementation='sdpa')
print(teacher)





# > tokenizer and batch
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
EOS_ID = tokenizer.eos_token_id

print(f"tokenizer ok | vocab={len(tokenizer)} | eos_id={EOS_ID} | "
      f"num_workers={NUM_WORKERS} | pin_memory={PIN_MEMORY}")


def get_train_val_files(val_shards=VAL_SHARDS):
    prefix = DATASET_CONFIG.replace("sample-", "sample/") + "/"   # "sample-10BT" -> "sample/10BT/"
    files = HfApi().list_repo_files(DATASET_NAME, repo_type="dataset")
    shards = sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))
    return shards[val_shards:], shards[:val_shards]   # train_files, val_files

TRAIN_FILES, VAL_FILES = get_train_val_files()




# > dataloader
class PackedFineWeb(IterableDataset):
    def __init__(self,split = 'train', seq_len=T, max_tokens=MAX_TOKENS,
                 shuffle_buffer=SHUFFLE_BUFFER, tok_batch=TOK_BATCH, seed=SEED):
        self.split = split
        self.seq_len        = seq_len
        self.max_tokens     = max_tokens
        self.shuffle_buffer = shuffle_buffer
        self.tok_batch      = tok_batch
        self.seed           = seed

    def _stream(self):
        files = TRAIN_FILES if self.split == "train" else VAL_FILES
        ds = load_dataset(DATASET_NAME, data_files={self.split: files},
                        split=self.split, streaming=True)
        ds = ds.select_columns(["text"])
        if self.split == "train":                  
            ds = ds.shuffle(seed=self.seed, buffer_size=self.shuffle_buffer)
            w = get_worker_info()
            if w is not None and w.num_workers > 1:
                ds = split_dataset_by_node(ds, rank=w.id, world_size=w.num_workers)
        return ds

    def _drain(self, buf, block):
        while len(buf) >= block:
            chunk = buf[:block]
            del buf[:block]
            yield (torch.tensor(chunk[:-1], dtype=torch.long),
                   torch.tensor(chunk[1:],  dtype=torch.long))


    def __iter__(self):
        w = get_worker_info()
        n_workers = w.num_workers if w is not None else 1
        budget = None if self.max_tokens is None else self.max_tokens // n_workers

        block, buf, texts, produced = self.seq_len + 1, [], [], 0

        def encode():
            for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
                buf.extend(ids)
                buf.append(EOS_ID)
            texts.clear()

        for ex in self._stream():
            texts.append(ex["text"])
            if len(texts) >= self.tok_batch:
                encode()
                for xy in self._drain(buf, block):
                    yield xy
                    produced += self.seq_len
                    if budget is not None and produced >= budget:
                        return
        if texts:                                              # flush the tail
            encode()
            for xy in self._drain(buf, block):
                yield xy
                produced += self.seq_len
                if budget is not None and produced >= budget:
                    return

def make_loader(split = 'train'):
    if split == 'val':
        kw = dict(batch_size = B ,num_workers = 0, pin_memory = PIN_MEMORY, drop_last = True)
    else:
        kw = dict(
        batch_size=B,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,   
        drop_last=True,
        )
        if NUM_WORKERS > 0:
            kw.update(prefetch_factor=PREFETCH_FACTOR,   
                    persistent_workers=True)         
    return DataLoader(PackedFineWeb(split), **kw)




assert total_batch_size % (B * T) == 0
grad_accum_steps = total_batch_size // (B * T)   
print(f"B={B} | accum={grad_accum_steps} | tokens/step={B*T*grad_accum_steps}")

train_loader = make_loader('train')   
val_loader   = make_loader('val')
train_iter   = iter(train_loader)

VAL_BATCHES, VAL_MICRO = 5, 4  
val_cache = []
_vit = iter(val_loader)
for _ in range(VAL_BATCHES):
    _, y = next(_vit)
    val_cache.append(y.to(device, non_blocking=True))
del _vit
print(f"val cache {sum(v.numel()*v.element_size() for v in val_cache)/2**20:.2f} MB")  # expect ~0.6



# optimization
max_lr = 1.5e-4
min_lr = max_lr * 0.1
max_steps  = 6100
warmup_steps = 100

def get_lr(it):
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    if it > max_steps:
        return min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))   # 1 → 0
    return min_lr + coeff * (max_lr - min_lr)


student.to(device, dtype=torch.float32)
teacher.to(device, dtype=torch.bfloat16)

decay_params     = [p for n, p in student.named_parameters() if p.dim() >= 2 and p.requires_grad]
non_decay_params = [p for n, p in student.named_parameters() if p.dim() < 2 and p.requires_grad]
optim_groups = [
    {'params': decay_params,     'weight_decay': 0.1},
    {'params': non_decay_params, 'weight_decay': 0.0},
]
optimizer = torch.optim.AdamW(optim_groups, lr=max_lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

teacher.eval().requires_grad_(False)

assert next(student.parameters()).dtype == torch.float32, "student master weights must be fp32"
print("student dtype:", next(student.parameters()).dtype, "| teacher dtype:", next(teacher.parameters()).dtype)




teacher.eval()                     
teacher.requires_grad_(False)       
lam = 1.0                         


# > custom kd loss 

_COMPILE = torch.cuda.is_available()
def _maybe_compile(f):
    return torch.compile(f, dynamic=False) if _COMPILE else f

def _acc(x):
    # fp32 accumulation only when input is low-precision; 
    return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype

@_maybe_compile
def _fwd_chunk(s_c, t_c, tgt_c):
    a   = _acc(s_c)
    lps = F.log_softmax(s_c, -1, dtype=a)
    lpt = F.log_softmax(t_c, -1, dtype=a)
    ce  = F.nll_loss(lps, tgt_c, reduction="sum")
    kl  = torch.sum(lpt.exp() * (lpt - lps))
    return ce, kl

@_maybe_compile
def _bwd_chunk(s_c, t_c, tgt_c, g_ce, g_kl, N):
    a  = _acc(s_c)
    ps = F.softmax(s_c, -1, dtype=a)
    pt = F.softmax(t_c, -1, dtype=a)
    d  = (g_ce + g_kl) * ps - g_kl * pt
    rows = torch.arange(tgt_c.size(0), device=d.device)
    d[rows, tgt_c] -= g_ce
    return (d / N).to(s_c.dtype)

class KDLoss(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, s, t, tgt, chunk=512):
        ctx.save_for_backward(s, t, tgt)
        ctx.chunk = chunk
        N, ce, kl = s.size(0), 0.0, 0.0
        for i in range(0, N, chunk):
            sl = slice(i, i + chunk)
            c, k = _fwd_chunk(s[sl], t[sl], tgt[sl])
            ce, kl = ce + c, kl + k
        return ce / N, kl / N

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, g_ce, g_kl):
        s, t, tgt = ctx.saved_tensors
        N, g = s.size(0), torch.empty_like(s)
        for i in range(0, N, ctx.chunk):
            sl = slice(i, i + ctx.chunk)
            g[sl] = _bwd_chunk(s[sl], t[sl], tgt[sl], g_ce, g_kl, N)
        return g, None, None, None

def kd_losses(s_logits, t_logits, targets):
    V = s_logits.size(-1)
    return KDLoss.apply(s_logits.reshape(-1, V), t_logits.reshape(-1, V),
                        targets.reshape(-1))



torch.set_float32_matmul_precision("high")

student_raw = student # for text gen
student = torch.compile(student)            
teacher = torch.compile(teacher)



# > training loop
torch.cuda.reset_peak_memory_stats()
for step in range(max_steps):

    if step > 0 and step % 500 == 0:
        student_raw.save_pretrained(f"{PERSIST_DIR}/step{step}")
        tokenizer.save_pretrained(f"{PERSIST_DIR}/step{step}")

    # > validation every 50 steps 
    if step % 50 == 0:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        student.eval()
        val_ce = val_kl = 0.0; n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for y in val_cache:
                for j in range(0, y.size(0), VAL_MICRO):
                    yb = y[j:j + VAL_MICRO]
                    x, targets = yb[:, :-1], yb[:, 1:]
                    ce, kl = kd_losses(student(x).logits, teacher(x).logits, targets)
                    val_ce += ce.item(); val_kl += kl.item(); n += 1
                    del ce, kl
        val_ce /= n; val_kl /= n
        print(f"val ce: {val_ce:.4f} | val kl: {val_kl:.4f} "
              f"| val total: {val_ce + lam * val_kl:.4f}")
        torch.cuda.empty_cache()

    # > generation every 100 steps 
    if step % 100 == 0:
        student_raw.eval()
        for p in ["love", "23*34=", "3+83="]:
            ids = tokenizer(p, return_tensors="pt").to(device)
            with torch.no_grad():
                out = student_raw.generate(**ids, max_new_tokens=32, do_sample=True,
                                           top_k=50, num_return_sequences=2,
                                           use_cache=True,
                                           pad_token_id=tokenizer.eos_token_id)
            for i, o in enumerate(out):
                print(f"[{p!r}] sample {i}: {tokenizer.decode(o, skip_special_tokens=True)}")

    # > train 
    t0 = time.time()
    student.train()
    optimizer.zero_grad(set_to_none=True)
    ce_accum = kl_accum = 0.0

    profile_this = (step == 5)
    prof_ctx = (torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA])
                if profile_this else contextlib.nullcontext())

    with prof_ctx as prof:
        for micro_step in range(grad_accum_steps):
            try:
                _, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                _, y = next(train_iter)
            y = y.to(device, non_blocking=True)
            x, targets = y[:, :-1], y[:, 1:]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = student(x).logits
                with torch.no_grad():
                    t_logits = teacher(x).logits
                ce, kl = kd_losses(logits, t_logits, targets)
                loss = (ce + lam * kl) / grad_accum_steps

            ce_accum += ce.detach() / grad_accum_steps
            kl_accum += kl.detach() / grad_accum_steps
            loss.backward()
            del logits, t_logits, ce, kl, loss      # > unpin 

        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g['lr'] = lr
        optimizer.step()
        torch.cuda.synchronize()

    dt = (time.time() - t0) * 1000
    tok_s = (B * T * grad_accum_steps) / (dt / 1000)
    print(f"step:{step} | ce: {ce_accum.item():.4f} | kl: {kl_accum.item():.4f} "
          f"| total: {ce_accum.item() + lam*kl_accum.item():.4f} | gnorm: {norm:.3f} "
          f"| lr {lr:.4e} | time: {dt:.2f}ms | tok/sec: {tok_s:.2f}")

    if step % 40 == 0:
        print(f"  peak alloc: {torch.cuda.max_memory_allocated()/2**30:.2f} GB | "
              f"reserved: {torch.cuda.max_memory_reserved()/2**30:.2f} GB")
        torch.cuda.reset_peak_memory_stats()    

    if profile_this:
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
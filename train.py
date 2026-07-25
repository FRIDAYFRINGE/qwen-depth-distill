import os, pickle
import time
import itertools
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import  TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from dataclasses import dataclass
from huggingface_hub import HfApi
import itertools
from datasets.distributed import split_dataset_by_node
from huggingface_hub import login
import math





# > hyperparams
MODEL_NAME    = "Qwen/Qwen2.5-0.5B"
PERSIST_DIR   = "/workspace/looped_qwen_recovery"
DATASET_NAME    = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG  = "sample-10BT"
DATASET_SPLIT   = "train"

T         = 2048
B      = 2
MAX_TOKENS      = 250_000_000

SHUFFLE_BUFFER  = 10_00
TOK_BATCH       = 1_000
PREFETCH_FACTOR = 4
SEED            = 42
VAL_SHARDS = 1
VAL_LOSS_STEPS = 20 # batches per eval

NUM_WORKERS     = 0 if os.name == "nt" else 4
PIN_MEMORY      = torch.cuda.is_available()
total_batch_size =  131072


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

assert total_batch_size % (B * T ) == 0, "make sure total_batch_size is divisible by B * T"
grad_accum_steps = total_batch_size // (B * T)     # grad accum steps
print(f"total desired batch size: {total_batch_size}")
print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")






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


# > train and val loader
train_loader = make_loader('train')
val_loader = make_loader('val')


# sanity check
# t0 = time.time()
# for i, (x, y) in enumerate(itertools.islice(train_loader, 3)):
#     print(f"batch {i}: x={tuple(x.shape)}  y={tuple(y.shape)}  dtype={x.dtype}")
# assert (x[:, 1:] == y[:, :-1]).all(), "y must be x shifted by one"
# print(f"3 batches in {time.time() - t0:.1f}s")
# print("sample decode:", repr(tokenizer.decode(x[0, :48])))



# optimization

max_lr = 3e-4
min_lr = max_lr * 0.1
max_steps  = 1525
warmup_steps = 75

def get_lr(it):
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    if it > max_steps:
        return min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))   # 1 → 0
    return min_lr + coeff * (max_lr - min_lr)



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# transformers 5.x loads the checkpoint in its native bf16. The student is
# TRAINED, so its master weights must be fp32 (bf16 rounds away small AdamW
# updates late in training). Teacher is frozen/inference-only -> keep bf16.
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





val_loss_steps = 20
train_iter = iter(train_loader)
teacher.eval()                      # KD: dropout off
teacher.requires_grad_(False)       # KD: no grads, no activation graph
lam = 1.0                           # KD: tune via grad-norm ratio


# > kd loss
def kd_losses(s_logits, t_logits, targets):
    """Returns (ce, kl), both mean-per-token. fp32 softmax for tail precision."""
    V = s_logits.size(-1)
    s = s_logits.reshape(-1, V).float()
    t = t_logits.reshape(-1, V).float()
    ce = F.cross_entropy(s, targets.reshape(-1))
    kl = F.kl_div(
        F.log_softmax(s, dim=-1),          # input  = student log-probs
        F.log_softmax(t, dim=-1),          # target = teacher log-probs
        log_target=True,
        reduction="batchmean",             # mean over tokens -> matches CE scale
    )
    return ce, kl



# > mix precion & ahed compiler graph 
torch.set_float32_matmul_precision("high")
student = torch.compile(student)
teacher = torch.compile(teacher)


# training loop

for step in range(max_steps):

    if step > 0 and step % 500 == 0:
        student._orig_mod.save_pretrained(f"{PERSIST_DIR}/step{step}")
        tokenizer.save_pretrained(f"{PERSIST_DIR}/step{step}")

    t0 = time.time()
    # validation every 20 steps
    if step % 20 == 0:
        student.eval()
        val_ce_accum, val_kl_accum = 0.0, 0.0          # KD: track both
        val_loss_steps = 20
        val_iter = iter(val_loader)
        for _ in range(val_loss_steps):
            _, y = next(val_iter)
            y = y.to(device,non_blocking =True)
            x = y[:, :-1]
            targets = y[:, 1:]
            with torch.no_grad(), torch.autocast(device_type = 'cuda', dtype = torch.bfloat16):
                logits = student(x).logits
                t_logits = teacher(x).logits
                ce, kl = kd_losses(logits, t_logits, targets)
                val_ce_accum += ce.item() / val_loss_steps
                val_kl_accum += kl.item() / val_loss_steps
        print(f"val ce: {val_ce_accum:.4f} | val kl: {val_kl_accum:.4f} "
              f"| val total: {val_ce_accum + lam * val_kl_accum:.4f}")

    # generation every 25 steps: a text prompt + two math prompts
    if step % 25 == 0:
        gen_model = student._orig_mod
        gen_model.eval()
        prompts = ["love", "23*34=", "3+83="]
        n_samples = 2                      
        for p in prompts:
            ids = tokenizer.encode(p)
            xgen = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).repeat(n_samples, 1)
            start = xgen.size(1)            
            while xgen.size(1) < start + 32:
                with torch.no_grad():
                    logits = gen_model(xgen).logits
                    next_logits = logits[:, -1, :]
                    probs = F.softmax(next_logits, dim=-1)
                    topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                    ix = torch.multinomial(topk_probs, 1)
                    next_token = torch.gather(topk_indices, -1, ix)
                    xgen = torch.cat((xgen, next_token), dim=1)
            for i in range(n_samples):
                print(f"[{p!r}] sample {i}: {tokenizer.decode(xgen[i].tolist())}")

    # training
    student.train()
    optimizer.zero_grad(set_to_none=True)
    ce_accum, kl_accum = 0.0, 0.0
    for micro_step in range(grad_accum_steps):
        _, y = next(train_iter)
        y = y.to(device, non_blocking=True)
        x = y[:, :-1]
        targets = y[:, 1:]

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = student(x).logits
            with torch.no_grad():
                t_logits = teacher(x).logits
            ce, kl = kd_losses(logits, t_logits, targets)
            loss = (ce + lam * kl) / grad_accum_steps

        ce_accum += ce.detach() / grad_accum_steps
        kl_accum += kl.detach() / grad_accum_steps
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)  # KD: capture norm
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    dt = (time.time() - t0) * 1000
    tokens_processed = B * T * grad_accum_steps
    tokens_per_sec = tokens_processed / (dt / 1000)
    total = ce_accum.item() + lam * kl_accum.item()
    print(f"step:{step} | ce: {ce_accum.item():.4f} | kl: {kl_accum.item():.4f} "
          f"| total: {total:.4f} | gnorm: {norm:.3f} | lr {lr:.4e} "
          f"| time: {dt:.2f}ms | tok/sec: {tokens_per_sec:.2f}")

print(next(student.parameters()).dtype)
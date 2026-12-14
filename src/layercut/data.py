"""Shard-split, EOS-packed streaming dataset for FineWeb-Edu."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

import torch
from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
from huggingface_hub import HfApi
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


def get_train_val_files(
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
    val_shards: int = 1,
) -> tuple[list[str], list[str]]:
    """Split parquet shards structurally so train and val cannot overlap."""
    prefix = dataset_config.replace("sample-", "sample/") + "/"
    files = HfApi().list_repo_files(dataset_name, repo_type="dataset")
    shards = sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))
    if len(shards) <= val_shards:
        raise ValueError(f"Expected > {val_shards} parquet shards under {prefix}, found {len(shards)}")
    return shards[val_shards:], shards[:val_shards]


def drain_packed_blocks(
    buf: list[int], seq_len: int
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    """Yield (input_ids, targets) pairs of exact length ``seq_len`` from a token buffer."""
    block = seq_len + 1
    while len(buf) >= block:
        chunk = buf[:block]
        del buf[:block]
        yield (
            torch.tensor(chunk[:-1], dtype=torch.long),
            torch.tensor(chunk[1:], dtype=torch.long),
        )


class PackedFineWeb(IterableDataset):
    """Streaming FineWeb-Edu dataset packed with EOS tokens and zero padding."""

    def __init__(
        self,
        split: str,
        tokenizer,
        train_files: Sequence[str],
        val_files: Sequence[str],
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        seq_len: int = 2048,
        max_tokens: int | None = 800_000_000,
        shuffle_buffer: int = 10_000,
        tok_batch: int = 1_000,
        seed: int = 42,
    ):
        self.split = split
        self.tokenizer = tokenizer
        self.eos_id = tokenizer.eos_token_id
        self.train_files = list(train_files)
        self.val_files = list(val_files)
        self.dataset_name = dataset_name
        self.seq_len = seq_len
        self.max_tokens = max_tokens
        self.shuffle_buffer = shuffle_buffer
        self.tok_batch = tok_batch
        self.seed = seed

    def _stream(self):
        files = self.train_files if self.split == "train" else self.val_files
        ds = load_dataset(
            self.dataset_name,
            data_files={self.split: files},
            split=self.split,
            streaming=True,
        )
        ds = ds.select_columns(["text"])
        if self.split == "train":
            ds = ds.shuffle(seed=self.seed, buffer_size=self.shuffle_buffer)
            w = get_worker_info()
            if w is not None and w.num_workers > 1:
                ds = split_dataset_by_node(ds, rank=w.id, world_size=w.num_workers)
        return ds

    def __iter__(self):
        w = get_worker_info()
        n_workers = w.num_workers if w is not None else 1
        budget = None if self.max_tokens is None else self.max_tokens // n_workers

        buf: list[int] = []
        texts: list[str] = []
        produced = 0

        def encode():
            for ids in self.tokenizer(texts, add_special_tokens=False)["input_ids"]:
                buf.extend(ids)
                buf.append(self.eos_id)
            texts.clear()

        for ex in self._stream():
            texts.append(ex["text"])
            if len(texts) >= self.tok_batch:
                encode()
                for xy in drain_packed_blocks(buf, self.seq_len):
                    yield xy
                    produced += self.seq_len
                    if budget is not None and produced >= budget:
                        return
        if texts:
            encode()
            for xy in drain_packed_blocks(buf, self.seq_len):
                yield xy
                produced += self.seq_len
                if budget is not None and produced >= budget:
                    return


def make_loader(
    split: str,
    tokenizer,
    train_files: Sequence[str],
    val_files: Sequence[str],
    batch_size: int,
    seq_len: int = 2048,
    max_tokens: int | None = 800_000_000,
    shuffle_buffer: int = 10_000,
    tok_batch: int = 1_000,
    seed: int = 42,
    num_workers: int | None = None,
    prefetch_factor: int = 4,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
) -> DataLoader:
    """Build a streaming DataLoader for train or val split."""
    pin_memory = torch.cuda.is_available()
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 4

    ds = PackedFineWeb(
        split=split,
        tokenizer=tokenizer,
        train_files=train_files,
        val_files=val_files,
        dataset_name=dataset_name,
        seq_len=seq_len,
        max_tokens=max_tokens,
        shuffle_buffer=shuffle_buffer,
        tok_batch=tok_batch,
        seed=seed,
    )
    if split == "val":
        return DataLoader(ds, batch_size=batch_size, num_workers=0, pin_memory=pin_memory, drop_last=True)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    if num_workers > 0:
        kw.update(prefetch_factor=prefetch_factor, persistent_workers=True)
    return DataLoader(ds, **kw)

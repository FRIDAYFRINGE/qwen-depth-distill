"""Parse raw training stdout logs (Vast.ai / Colab) into standardized CSVs.

Supports:
  - KD logs (``step:N | ce: ... | kl: ... | total: ... | gnorm: ... | lr ...``)
  - CE+Muon logs (``step:N | ce: ... | gnorm_adam: ... | gnorm_muon: ... | lr_muon ... | lr_adam ...``)
  - CE+AdamW logs (``step:N | ce: ... | gnorm: ... | lr ...``)

Validation lines printed before step N are paired automatically with the next
logged step (since validation runs at the top of the loop before step N).
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

_KD_STEP_RE = re.compile(
    r"^step:(?P<step>\d+)\s*\|\s*ce:\s*(?P<ce>[0-9.eE+-]+)\s*\|\s*kl:\s*(?P<kl>[0-9.eE+-]+)\s*"
    r"\|\s*total:\s*(?P<total>[0-9.eE+-]+)\s*\|\s*gnorm:\s*(?P<gnorm>[0-9.eE+-]+)\s*"
    r"\|\s*lr\s+(?P<lr>[0-9.eE+-]+)\s*\|\s*time:\s*(?P<time>[0-9.eE+-]+)ms\s*"
    r"\|\s*tok/sec:\s*(?P<tok_sec>[0-9.eE+-]+)"
)
_CE_MUON_STEP_RE = re.compile(
    r"^step:(?P<step>\d+)\s*\|\s*ce:\s*(?P<ce>[0-9.eE+-]+)\s*"
    r"\|\s*gnorm_adam:\s*(?P<gnorm_adam>[0-9.eE+-]+)\s*\|\s*gnorm_muon:\s*(?P<gnorm_muon>[0-9.eE+-]+)\s*"
    r"\|\s*lr_muon\s+(?P<lr_muon>[0-9.eE+-]+)\s*\|\s*lr_adam\s+(?P<lr_adam>[0-9.eE+-]+)\s*"
    r"\|\s*time:\s*(?P<time>[0-9.eE+-]+)ms\s*\|\s*tok/sec:\s*(?P<tok_sec>[0-9.eE+-]+)"
)
_CE_ADAMW_STEP_RE = re.compile(
    r"^step:(?P<step>\d+)\s*\|\s*ce:\s*(?P<ce>[0-9.eE+-]+)\s*"
    r"\|\s*gnorm:\s*(?P<gnorm>[0-9.eE+-]+)\s*\|\s*lr\s+(?P<lr>[0-9.eE+-]+)\s*"
    r"\|\s*time:\s*(?P<time>[0-9.eE+-]+)ms\s*\|\s*tok/sec:\s*(?P<tok_sec>[0-9.eE+-]+)"
)
_KD_VAL_RE = re.compile(
    r"^val ce:\s*(?P<val_ce>[0-9.eE+-]+)\s*\|\s*val kl:\s*(?P<val_kl>[0-9.eE+-]+)\s*"
    r"\|\s*val total:\s*(?P<val_total>[0-9.eE+-]+)"
)
_CE_VAL_RE = re.compile(
    r"^val ce:\s*(?P<val_ce>[0-9.eE+-]+)\s*\|\s*val ppl:\s*(?P<val_ppl>[0-9.eE+-]+)"
)

TRAIN_FIELDS = {
    "kd": ["step", "ce", "kl", "total", "gnorm", "lr", "time", "tok/sec"],
    "ce_muon": ["step", "ce", "gnorm_adam", "gnorm_muon", "lr_muon", "lr_adam", "time", "tok/sec"],
    "ce_adamw": ["step", "ce", "gnorm", "lr", "time", "tok/sec"],
}
VAL_FIELDS = {
    "kd": ["step", "val_ce", "val_kl", "val_total"],
    "ce_muon": ["step", "val_ce", "val_ppl"],
    "ce_adamw": ["step", "val_ce", "val_ppl"],
}


def parse_log_text(text: str) -> dict:
    """Parse raw training stdout into train rows, val rows, format kind, and gap info."""
    lines = text.splitlines()
    kind: str | None = None
    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    pending_val: dict[str, str] | None = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        mv_kd = _KD_VAL_RE.match(line)
        if mv_kd:
            pending_val = mv_kd.groupdict()
            continue

        mv_ce = _CE_VAL_RE.match(line)
        if mv_ce:
            pending_val = mv_ce.groupdict()
            continue

        for candidate_kind, pattern in (
            ("kd", _KD_STEP_RE),
            ("ce_muon", _CE_MUON_STEP_RE),
            ("ce_adamw", _CE_ADAMW_STEP_RE),
        ):
            m = pattern.match(line)
            if m:
                if kind is None:
                    kind = candidate_kind
                elif kind != candidate_kind:
                    raise ValueError(f"Mixed log formats detected: {kind} vs {candidate_kind}")
                d = m.groupdict()
                d["tok/sec"] = d.pop("tok_sec")
                train_rows.append(d)
                if pending_val is not None:
                    val_rows.append({"step": d["step"], **pending_val})
                    pending_val = None
                break

    if kind is None or not train_rows:
        raise ValueError("No training step lines matched in input log")

    steps = [int(r["step"]) for r in train_rows]
    expected = set(range(min(steps), max(steps) + 1))
    missing_steps = sorted(expected - set(steps))

    return {
        "kind": kind,
        "train_fields": TRAIN_FIELDS[kind],
        "val_fields": VAL_FIELDS[kind],
        "train_rows": train_rows,
        "val_rows": val_rows,
        "missing_steps": missing_steps,
    }


def write_parsed_logs(parsed: dict, out_dir: Path) -> tuple[Path, Path]:
    """Write ``train_logs.csv`` and ``val_logs.csv`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_logs.csv"
    val_path = out_dir / "val_logs.csv"

    with train_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=parsed["train_fields"])
        writer.writeheader()
        writer.writerows(parsed["train_rows"])

    with val_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=parsed["val_fields"])
        writer.writeheader()
        writer.writerows(parsed["val_rows"])

    return train_path, val_path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Parse raw training stdout into standardized CSV logs")
    p.add_argument("input_log", type=Path, help="Path to raw stdout log file")
    p.add_argument("out_dir", type=Path, help="Output directory (e.g. logs/ce_muon_800m)")
    args = p.parse_args(argv)

    text = args.input_log.read_text(encoding="utf-8", errors="replace")
    parsed = parse_log_text(text)
    train_path, val_path = write_parsed_logs(parsed, args.out_dir)

    missing = parsed["missing_steps"]
    print(
        f"parsed {args.input_log.name} ({parsed['kind']}): "
        f"{len(parsed['train_rows'])} train steps, {len(parsed['val_rows'])} val points -> "
        f"{train_path}, {val_path}"
    )
    if missing:
        print(
            f"  WARNING: {len(missing)} missing step(s) in log capture "
            f"(range {missing[0]}..{missing[-1]})"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reconstruct deterministic DinoDental train/validation splits.

The script consumes a canonical manifest with one relative sample id per line,
sorts it lexicographically, shuffles it with a fixed Python RNG seed, and writes
the resulting train/val ids and their sorted-list indices.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


DEFAULT_COUNTS = {
    "dentex": (564, 141),
    "mtmd": (1053, 264),
    "impacted": (1600, 400),
    "periodontitis": (1600, 400),
}


def normalize_id(value: str) -> str:
    return value.strip().replace("\\", "/")


def read_manifest(path: Path) -> list[str]:
    ids = []
    seen = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        sample_id = normalize_id(line)
        if not sample_id or sample_id.startswith("#"):
            continue
        if sample_id in seen:
            raise ValueError(f"Duplicate sample id at line {line_no}: {sample_id}")
        seen.add(sample_id)
        ids.append(sample_id)
    if not ids:
        raise ValueError(f"No sample ids found in {path}")
    return sorted(ids)


def resolve_counts(args: argparse.Namespace, total: int) -> tuple[int, int]:
    if args.train_count is not None or args.val_count is not None:
        if args.train_count is None or args.val_count is None:
            raise ValueError("--train-count and --val-count must be provided together")
        train_count, val_count = args.train_count, args.val_count
    elif args.dataset in DEFAULT_COUNTS:
        train_count, val_count = DEFAULT_COUNTS[args.dataset]
    else:
        train_count = int(total * args.train_ratio)
        val_count = total - train_count

    if train_count <= 0 or val_count <= 0:
        raise ValueError("Both train and val splits must be non-empty")
    if train_count + val_count > total:
        raise ValueError(
            f"Requested {train_count + val_count} samples, but manifest has only {total}"
        )
    return train_count, val_count


def write_lines(path: Path, values: list[str]) -> None:
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct DinoDental random train/validation splits."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(DEFAULT_COUNTS), default=None)
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--train-count", type=int, default=None)
    parser.add_argument("--val-count", type=int, default=None)
    args = parser.parse_args()

    sorted_ids = read_manifest(args.manifest)
    train_count, val_count = resolve_counts(args, len(sorted_ids))

    indices = list(range(len(sorted_ids)))
    random.Random(args.seed).shuffle(indices)
    selected = indices[: train_count + val_count]
    train_indices = selected[:train_count]
    val_indices = selected[train_count : train_count + val_count]

    train_ids = [sorted_ids[i] for i in train_indices]
    val_ids = [sorted_ids[i] for i in val_indices]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_lines(args.output_dir / f"seed{args.seed}_train.txt", train_ids)
    write_lines(args.output_dir / f"seed{args.seed}_val.txt", val_ids)
    write_lines(args.output_dir / f"seed{args.seed}_train_indices.txt", [str(i) for i in train_indices])
    write_lines(args.output_dir / f"seed{args.seed}_val_indices.txt", [str(i) for i in val_indices])

    metadata = {
        "seed": args.seed,
        "dataset": args.dataset,
        "manifest": str(args.manifest),
        "ordering": "UTF-8 text manifest, normalized to '/', lexicographically sorted",
        "rng": "python random.Random(seed).shuffle(indices)",
        "train_count": train_count,
        "val_count": val_count,
        "total_manifest_count": len(sorted_ids),
    }
    (args.output_dir / f"seed{args.seed}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

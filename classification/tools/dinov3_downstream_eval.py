#!/usr/bin/env python3
"""Unified DINOv3 downstream evaluation entrypoint.

This file centralizes the evaluation commands used for DINOv3 downstream
tasks in this workspace:

- MMPreTrain classification configs under ``projects/dinov3_classification``.
- MMDetection detection / instance-segmentation configs supplied by path.
- MMSegmentation semantic-segmentation configs supplied by path.

The script does not replace the OpenMMLab evaluators. It builds the exact
test commands for each framework and optionally executes them.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DINOV3_CLASSIFICATION_ROOT = REPO_ROOT / "projects" / "dinov3_classification"
MMPRETRAIN_TEST = REPO_ROOT / "tools" / "test.py"


@dataclass(frozen=True)
class EvalConfig:
    """A discovered DINOv3 evaluation config."""

    task: str
    framework: str
    config: Path
    work_dir: Path | None
    metrics: tuple[str, ...]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _is_dinov3_config(path: Path, text: str) -> bool:
    lower = text.lower()
    if "test_evaluator" not in lower:
        return False
    strong_markers = (
        "dinov3backbone",
        "dinov3clsbackbonelora",
        "model_name='dinov3",
        'model_name="dinov3',
    )
    return any(marker in lower for marker in strong_markers)


def _extract_work_dir(text: str) -> Path | None:
    match = re.search(r"^\s*work_dir\s*=\s*(['\"])(.*?)\1", text, re.M)
    if not match:
        return None
    work_dir = Path(match.group(2))
    if not work_dir.is_absolute():
        work_dir = REPO_ROOT / work_dir
    return work_dir


def _extract_metrics(text: str) -> tuple[str, ...]:
    metric_names: list[str] = []
    for metric in ("Accuracy", "SingleLabelMetric", "MultiLabelMetric",
                   "AveragePrecision", "CocoMetric", "IoUMetric"):
        if metric in text:
            metric_names.append(metric)
    return tuple(metric_names)


def discover_dinov3_classification_configs() -> list[EvalConfig]:
    """Discover DINOv3 MMPreTrain downstream classification configs."""
    if not DINOV3_CLASSIFICATION_ROOT.exists():
        return []

    configs: list[EvalConfig] = []
    for path in sorted(DINOV3_CLASSIFICATION_ROOT.rglob("*.py")):
        text = _read_text(path)
        if not _is_dinov3_config(path, text):
            continue

        configs.append(
            EvalConfig(
                task="classification",
                framework="mmpretrain",
                config=path,
                work_dir=_extract_work_dir(text),
                metrics=_extract_metrics(text),
            ))
    return configs


def find_checkpoint(work_dir: Path | None,
                    policy: str = "best") -> Path | None:
    """Find a checkpoint in a config work_dir.

    Args:
        work_dir: The work directory from the config.
        policy: ``best`` prefers best checkpoints, ``latest`` prefers
            ``latest.pth``, and ``any`` accepts either.
    """
    if work_dir is None or not work_dir.exists():
        return None

    best = sorted(work_dir.glob("best*.pth"))
    latest = work_dir / "latest.pth"

    if policy == "best":
        if best:
            return best[-1]
        return latest if latest.exists() else None
    if policy == "latest":
        if latest.exists():
            return latest
        return best[-1] if best else None
    if policy == "any":
        if latest.exists():
            return latest
        return best[-1] if best else None
    raise ValueError(f"Unknown checkpoint policy: {policy}")


def _with_pythonpath(cmd: list[str]) -> list[str]:
    env_prefix = f"PYTHONPATH={shlex.quote(str(REPO_ROOT))}:$PYTHONPATH"
    return ["bash", "-lc", env_prefix + " " + shlex.join(cmd)]


def build_mmpretrain_command(config: Path,
                             checkpoint: Path,
                             gpus: int,
                             extra_args: Sequence[str]) -> list[str]:
    """Build an MMPreTrain test command."""
    if gpus <= 1:
        cmd = [
            sys.executable,
            str(MMPRETRAIN_TEST),
            str(config),
            str(checkpoint),
        ]
    else:
        port = os.environ.get("PORT", "29500")
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.launch",
            f"--nproc_per_node={gpus}",
            f"--master_port={port}",
            str(MMPRETRAIN_TEST),
            str(config),
            str(checkpoint),
            "--launcher",
            "pytorch",
        ]
    cmd.extend(extra_args)
    return _with_pythonpath(cmd)


def build_mim_command(framework: str,
                      config: Path,
                      checkpoint: Path,
                      gpus: int,
                      extra_args: Sequence[str]) -> list[str]:
    """Build an MMDetection or MMSegmentation MIM test command."""
    if framework not in {"mmdet", "mmseg"}:
        raise ValueError(f"Unsupported MIM framework: {framework}")
    cmd = [
        "mim",
        "test",
        framework,
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--launcher",
        "pytorch",
        "-G",
        str(gpus),
    ]
    cmd.extend(extra_args)
    return _with_pythonpath(cmd)


def build_command(framework: str,
                  config: Path,
                  checkpoint: Path,
                  gpus: int,
                  extra_args: Sequence[str]) -> list[str]:
    if framework == "mmpretrain":
        return build_mmpretrain_command(config, checkpoint, gpus, extra_args)
    if framework in {"mmdet", "mmseg"}:
        return build_mim_command(framework, config, checkpoint, gpus,
                                 extra_args)
    raise ValueError(f"Unsupported framework: {framework}")


def print_discovered(configs: Iterable[EvalConfig]) -> None:
    for idx, cfg in enumerate(configs, 1):
        rel_config = cfg.config.relative_to(REPO_ROOT)
        work_dir = str(cfg.work_dir) if cfg.work_dir else "<not set>"
        metrics = ", ".join(cfg.metrics) if cfg.metrics else "<unknown>"
        print(f"[{idx:03d}] {cfg.framework:10s} {cfg.task:15s} {rel_config}")
        print(f"      work_dir: {work_dir}")
        print(f"      metrics : {metrics}")


def run_command(cmd: list[str], dry_run: bool) -> int:
    printable = shlex.join(cmd)
    print(printable)
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=REPO_ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DINOv3 downstream tasks from one entrypoint.")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered DINOv3 MMPreTrain classification configs.")
    parser.add_argument(
        "--suite",
        choices=["classification"],
        help="Run a discovered suite. Currently supports classification.")
    parser.add_argument(
        "--framework",
        choices=["mmpretrain", "mmdet", "mmseg"],
        default="mmpretrain",
        help="Framework for a single explicit config/checkpoint evaluation.")
    parser.add_argument("--config", help="Config path for a single run.")
    parser.add_argument("--checkpoint", help="Checkpoint path for a single run.")
    parser.add_argument(
        "--checkpoint-policy",
        choices=["best", "latest", "any"],
        default="best",
        help="Checkpoint auto-selection policy for --suite.")
    parser.add_argument(
        "--gpus",
        type=int,
        default=1,
        help="Number of GPUs for the evaluation command.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.")
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Arguments passed after '--' are forwarded to the test command.")
    return parser.parse_args()


def normalize_extra_args(extra_args: Sequence[str]) -> list[str]:
    if extra_args and extra_args[0] == "--":
        return list(extra_args[1:])
    return list(extra_args)


def main() -> int:
    args = parse_args()
    extra_args = normalize_extra_args(args.extra_args)
    discovered = discover_dinov3_classification_configs()

    if args.list:
        print_discovered(discovered)
        return 0

    if args.suite == "classification":
        if not discovered:
            print("No DINOv3 classification configs were discovered.")
            return 1
        failed = 0
        for cfg in discovered:
            checkpoint = find_checkpoint(cfg.work_dir, args.checkpoint_policy)
            if checkpoint is None:
                print(f"Skip {cfg.config}: no checkpoint in {cfg.work_dir}")
                failed += 1
                continue
            cmd = build_command(cfg.framework, cfg.config, checkpoint,
                                args.gpus, extra_args)
            ret = run_command(cmd, args.dry_run)
            failed += int(ret != 0)
        return 1 if failed else 0

    if args.config or args.checkpoint:
        if not args.config or not args.checkpoint:
            raise SystemExit("--config and --checkpoint must be provided together.")
        cmd = build_command(args.framework, Path(args.config).resolve(),
                            Path(args.checkpoint).resolve(), args.gpus,
                            extra_args)
        return run_command(cmd, args.dry_run)

    print("Nothing to run. Use --list, --suite, or --config/--checkpoint.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

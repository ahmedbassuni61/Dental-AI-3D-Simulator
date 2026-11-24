#!/usr/bin/env python3
"""Live Telemetry Syncer between YOLO results.csv and Weights & Biases (W&B).

Monitors training runs in real time, parses results.csv, and streams train/val losses,
mAP metrics, and learning rates to W&B (supporting CoreWeave Forge and public W&B).

Features:
- Secure API key resolution (environment variables / ~/.secrets.env / CLI, NO hardcoded secrets)
- Dual-host support (CoreWeave Forge or public wandb.ai)
- Automatic results.csv discovery across runs directory
- Graceful shutdown on SIGINT/KeyboardInterrupt
- One-shot mode (--once) for post-run telemetry backfills
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Dict, Optional

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return p.parents[4]

REPO_ROOT = get_repo_root()


def resolve_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve W&B API key from arguments, environment, or ~/.secrets.env."""
    if explicit_key:
        return explicit_key

    # Check environment variables
    for env_var in ("WANDB_API_KEY", "WANDB_KEY"):
        val = os.environ.get(env_var)
        if val:
            return val

    # Check secrets file in home directory
    secrets_file = Path.home() / ".secrets.env"
    if secrets_file.exists():
        try:
            content = secrets_file.read_text(encoding="utf-8")
            for line in content.splitlines():
                m = re.match(r'^\s*(?:export\s+)?WANDB_API_KEY\s*=\s*["\']?([^"\'\s]+)', line)
                if m and m.group(1):
                    return m.group(1)
        except Exception:
            pass

    return None


def resolve_results_csv(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Locate active results.csv across common run directories."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists() or p.parent.exists():
            return p

    candidates = [
        REPO_ROOT / "runs" / "train_molora" / "stage2_unfrozen" / "results.csv",
        REPO_ROOT / "runs" / "train_molora" / "stage1_frozen" / "results.csv",
        Path("/nfs/slurm/alexgp008/DinoDental/runs/train_molora/stage2_unfrozen/results.csv"),
        Path("/nfs/slurm/alexgp008/DinoDental/runs/train_molora/stage1_frozen/results.csv"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    # Search for most recently modified results.csv under runs/
    runs_dir = REPO_ROOT / "runs"
    if runs_dir.exists():
        all_csvs = list(runs_dir.glob("**/results.csv"))
        if all_csvs:
            return max(all_csvs, key=lambda p: p.stat().st_mtime)

    return candidates[0]


def parse_csv_metrics(row: Dict[str, str]) -> Dict[str, float]:
    """Clean and standardize YOLO results.csv row into W&B metric names."""
    clean_row = {k.strip(): v.strip() for k, v in row.items() if k}
    
    def safe_float(key: str, default: float = 0.0) -> float:
        val = clean_row.get(key)
        if val is None or val == "":
            return default
        try:
            return float(val)
        except ValueError:
            return default

    epoch = int(safe_float("epoch", 0))
    p = safe_float("metrics/precision(B)", safe_float("metrics/precision"))
    r = safe_float("metrics/recall(B)", safe_float("metrics/recall"))
    m50 = safe_float("metrics/mAP50(B)", safe_float("metrics/mAP50"))
    m50_95 = safe_float("metrics/mAP50-95(B)", safe_float("metrics/mAP50-95"))
    fitness = safe_float("fitness", 0.1 * m50 + 0.9 * m50_95)

    metrics: Dict[str, float] = {
        "epoch": epoch,
        "metrics/recall": r,
        "metrics/precision": p,
        "metrics/mAP50": m50,
        "metrics/mAP50-95": m50_95,
        "fitness": fitness,
        "train/box_loss": safe_float("train/box_loss"),
        "train/cls_loss": safe_float("train/cls_loss"),
        "train/dfl_loss": safe_float("train/dfl_loss", safe_float("train/l1_loss")),
        "val/box_loss": safe_float("val/box_loss"),
        "val/cls_loss": safe_float("val/cls_loss"),
        "val/dfl_loss": safe_float("val/dfl_loss", safe_float("val/l1_loss")),
    }

    # Optional learning rates
    for lr_key in ("lr/pg0", "lr/pg1", "lr/pg2"):
        if lr_key in clean_row:
            metrics[lr_key] = safe_float(lr_key)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Live Telemetry Syncer for DinoDental YOLO Training")
    parser.add_argument(
        "--results-csv",
        type=str,
        default=None,
        help="Path to training results.csv (default: auto-detected)",
    )
    parser.add_argument("--run-id", type=str, default=None, help="W&B Run ID (resumes if exists)")
    parser.add_argument("--run-name", type=str, default=None, help="W&B Run Name")
    parser.add_argument("--project", type=str, default="DinoDental", help="W&B Project name")
    parser.add_argument("--entity", type=str, default="Shanicer", help="W&B Entity or Team name")
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.forge.coreweave.com",
        help="W&B Host URL (default: CoreWeave Forge)",
    )
    parser.add_argument("--api-key", type=str, default=None, help="W&B API Key")
    parser.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds")
    parser.add_argument("--once", action="store_true", help="Sync all available rows once and exit")
    args = parser.parse_args()

    if not HAS_WANDB:
        print("[!] Error: wandb package is not installed. Install via `pip install wandb`.")
        sys.exit(1)

    results_csv = resolve_results_csv(args.results_csv)
    api_key = resolve_api_key(args.api_key)

    print("=" * 75)
    print("      DinoDental Real-Time Telemetry Syncer (Weights & Biases)")
    print(f"      Host:        {args.base_url}")
    print(f"      Project:     {args.project}")
    print(f"      Entity:      {args.entity}")
    print(f"      Run ID:      {args.run_id or 'auto-generated'}")
    print(f"      Results CSV: {results_csv}")
    print(f"      Interval:    {args.interval}s")
    print("=" * 75)

    if args.base_url:
        os.environ["WANDB_BASE_URL"] = args.base_url

    if api_key:
        wandb.login(host=args.base_url, key=api_key)
    else:
        print("[*] Notice: No explicit W&B API key provided. Using ambient session.")

    init_kwargs = {
        "project": args.project,
        "resume": "allow",
    }
    if args.run_id:
        init_kwargs["id"] = args.run_id
    if args.run_name:
        init_kwargs["name"] = args.run_name
    if args.entity:
        init_kwargs["entity"] = args.entity

    try:
        run = wandb.init(**init_kwargs)
        print(f"[+] Connected to W&B Run: {getattr(run, 'url', '')}")
    except Exception as e:
        print(f"[!] Warning: Failed to initialize W&B run: {e}")
        run = None

    stop_requested = False

    def handle_signal(sig, frame):
        nonlocal stop_requested
        print("\n[!] Received stop signal. Finalizing W&B stream...")
        stop_requested = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    last_synced_epoch = -1

    try:
        while not stop_requested:
            if results_csv and results_csv.exists():
                try:
                    with open(results_csv, "r", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            metrics = parse_csv_metrics(row)
                            epoch = int(metrics.get("epoch", -1))
                            if epoch > last_synced_epoch:
                                if run is not None:
                                    wandb.log(metrics, step=epoch)
                                print(
                                    f"[+] [SYNC] Epoch {epoch:3d} -> W&B: "
                                    f"recall={metrics['metrics/recall']:.4f} | "
                                    f"precision={metrics['metrics/precision']:.4f} | "
                                    f"mAP50={metrics['metrics/mAP50']:.4f} | "
                                    f"mAP50-95={metrics['metrics/mAP50-95']:.4f} | "
                                    f"fitness={metrics['fitness']:.4f}"
                                )
                                last_synced_epoch = epoch
                except Exception as e:
                    print(f"[!] Warning reading results.csv: {e}")
            else:
                print(f"[*] Waiting for results.csv at: {results_csv}...")

            if args.once or stop_requested:
                break
            time.sleep(args.interval)

    finally:
        if run is not None:
            wandb.finish()
            print("[+] W&B stream cleanly finalized.")


if __name__ == "__main__":
    main()

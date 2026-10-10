#!/usr/bin/env python3
"""CLI utility to monitor training progress and automatically push best checkpoint to Hugging Face Hub."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dinodental.utils.hf_hub import HuggingFaceSync


def parse_args():
    parser = argparse.ArgumentParser(description="Auto-sync best YOLO26 checkpoint to Hugging Face")
    parser.add_argument(
        "--run-dir",
        type=str,
        default="/kaggle/working/work_dirs/yolo26m_teeth_fdi_full_cohort",
        help="Path to YOLO training run directory containing results.csv and weights/",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default="ahmedbassuni61/DinoDental",
        help="Hugging Face model repository ID",
    )
    parser.add_argument(
        "--secret-key",
        type=str,
        default="Hugging_face",
        help="Kaggle user secret label for Hugging Face token",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=10.0,
        help="Polling interval in seconds",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print("   DinoDental: Hugging Face Automatic Checkpoint Synchronization")
    print("=" * 70)
    print(f"Run directory:   {args.run_dir}")
    print(f"HF Repository:   {args.repo}")
    print(f"Secret Key:      {args.secret_key}")
    print(f"Check interval:  {args.interval}s")
    print("=" * 70)

    sync = HuggingFaceSync(
        run_dir=args.run_dir,
        repo_id=args.repo,
        secret_key=args.secret_key,
    )

    if not sync.api:
        print("[!] Error: Could not connect to Hugging Face API. Please verify your token.")
        sys.exit(1)

    print(f"[*] Actively watching {args.run_dir}/results.csv for mAP50 improvements...")
    try:
        while True:
            sync.check_and_upload()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[*] Stopping Hugging Face sync.")
        sync.check_and_upload()


if __name__ == "__main__":
    main()

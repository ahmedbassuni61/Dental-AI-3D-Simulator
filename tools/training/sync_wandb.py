#!/usr/bin/env python3
"""Live syncer between YOLO results.csv and Weights & Biases (CoreWeave Forge)."""

import argparse
import csv
import os
from pathlib import Path
import time
import wandb


def main():
    parser = argparse.ArgumentParser(description="Live W&B Syncer for YOLO Training")
    parser.add_argument(
        "--results-csv",
        type=str,
        default="/nfs/slurm/alexgp008/DinoDental/runs/train_molora/stage2_unfrozen/results.csv",
        help="Path to results.csv",
    )
    parser.add_argument("--run-id", type=str, default="vy4ve9x2", help="W&B Run ID")
    parser.add_argument("--project", type=str, default="DinoDental", help="W&B Project")
    parser.add_argument("--once", action="store_true", help="Sync once and exit")
    args = parser.parse_args()

    results_csv = Path(args.results_csv)
    print("=" * 70)
    print("      DinoDental Live W&B Telemetry Syncer (CoreWeave Forge)")
    print(f"      Project:     {args.project}")
    print(f"      Run ID:      {args.run_id}")
    print(f"      Results CSV: {results_csv}")
    print("=" * 70)

    # Force CoreWeave Forge host
    os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"
    api_key = os.environ.get("WANDB_API_KEY", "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")
    wandb.login(host="https://api.forge.coreweave.com", key=api_key)

    run = wandb.init(
        project=args.project,
        id=args.run_id,
        resume="allow",
        entity="Shanicer",
    )
    print(f"[+] Connected to W&B: {getattr(run, 'url', '')}")

    last_synced_epoch = 0

    while True:
        if results_csv.exists():
            try:
                with open(results_csv, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        clean_row = {k.strip(): v.strip() for k, v in row.items() if k}
                        epoch = int(clean_row.get("epoch", 0))
                        if epoch > last_synced_epoch:
                            metrics = {
                                "epoch": epoch,
                                "train/box_loss": float(clean_row.get("train/box_loss", 0.0)),
                                "train/cls_loss": float(clean_row.get("train/cls_loss", 0.0)),
                                "train/l1_loss": float(clean_row.get("train/l1_loss", 0.0)),
                                "metrics/precision": float(clean_row.get("metrics/precision(B)", 0.0)),
                                "metrics/recall": float(clean_row.get("metrics/recall(B)", 0.0)),
                                "metrics/mAP50": float(clean_row.get("metrics/mAP50(B)", 0.0)),
                                "metrics/mAP50-95": float(clean_row.get("metrics/mAP50-95(B)", 0.0)),
                                "val/box_loss": float(clean_row.get("val/box_loss", 0.0)),
                                "val/cls_loss": float(clean_row.get("val/cls_loss", 0.0)),
                                "val/l1_loss": float(clean_row.get("val/l1_loss", 0.0)),
                            }
                            wandb.log(metrics, step=epoch)
                            print(
                                f"[+] [SYNC] Epoch {epoch:2d} -> W&B: "
                                f"mAP50={metrics['metrics/mAP50']:.4f} | "
                                f"mAP50-95={metrics['metrics/mAP50-95']:.4f} | "
                                f"cls_loss={metrics['val/cls_loss']:.4f}"
                            )
                            last_synced_epoch = epoch
            except Exception as e:
                print(f"[!] Error parsing results.csv: {e}")
        
        if args.once:
            break
        time.sleep(5)

    if args.once:
        wandb.finish()
        print("[+] Finished one-shot sync.")


if __name__ == "__main__":
    main()

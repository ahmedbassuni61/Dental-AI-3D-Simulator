#!/usr/bin/env python3
"""Live syncer between results.csv and Weights & Biases for active fine-tuning."""

import csv
import time
from pathlib import Path

import wandb

RUN_ID = "ht4ct296"
PROJECT = "DinoDental"
RESULTS_CSV = Path("/nfs/slurm/alexgp008/DinoDental/runs/finetune_lower/wisdom_boost_yolo26m/results.csv")

def main():
    print(f"[*] Resuming W&B run {RUN_ID} under project {PROJECT}...")
    run = wandb.init(
        project=PROJECT,
        id=RUN_ID,
        resume="allow",
    )

    logged_epochs = set()

    while True:
        if RESULTS_CSV.exists():
            try:
                with open(RESULTS_CSV, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        epoch = int(row["epoch"])
                        if epoch in logged_epochs:
                            continue
                        
                        log_data = {}
                        for k, v in row.items():
                            k_clean = k.strip()
                            try:
                                log_data[k_clean] = float(v)
                            except (ValueError, TypeError):
                                pass
                        
                        # Add clean explicit aliases so W&B dashboard auto-plots them
                        if "train/cls_loss" in log_data:
                            log_data["Train/Classification_Loss"] = log_data["train/cls_loss"]
                        if "val/cls_loss" in log_data:
                            log_data["Val/Classification_Loss"] = log_data["val/cls_loss"]
                        if "train/box_loss" in log_data:
                            log_data["Train/Box_Loss"] = log_data["train/box_loss"]
                        if "val/box_loss" in log_data:
                            log_data["Val/Box_Loss"] = log_data["val/box_loss"]
                        if "metrics/recall(B)" in log_data:
                            log_data["Metrics/Recall"] = log_data["metrics/recall(B)"]
                        if "metrics/precision(B)" in log_data:
                            log_data["Metrics/Precision"] = log_data["metrics/precision(B)"]
                        if "metrics/mAP50-95(B)" in log_data:
                            log_data["Metrics/mAP50-95"] = log_data["metrics/mAP50-95(B)"]

                        wandb.log(log_data, step=epoch)
                        logged_epochs.add(epoch)
                        print(f"[+] Synced Epoch {epoch} to W&B: Train Cls={log_data.get('train/cls_loss'):.4f}, Val Cls={log_data.get('val/cls_loss'):.4f}, mAP={log_data.get('metrics/mAP50-95(B)'):.4f}")
            except Exception as e:
                print(f"[!] Read error: {e}")

        time.sleep(5)


if __name__ == "__main__":
    main()

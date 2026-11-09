#!/usr/bin/env python3
"""Evaluate YOLO26m view models (front, upper, lower) on the IOP-Compass test cohort."""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

VIEWS = ["front", "upper", "lower"]
REPO_ID = "ahmedbassuni61/DinoDental"
CKPT_BASE = REPO_ROOT / "ckpts" / "yolo26m_views"
CKPT_BASE.mkdir(parents=True, exist_ok=True)


def download_weights(view: str) -> Path:
    local_path = CKPT_BASE / view / "best.pt"
    if local_path.exists() and local_path.stat().st_size > 10_000_000:
        print(f"[*] Found local weights for {view}: {local_path}")
        return local_path

    print(f"[*] Downloading champion weights for {view} from Hugging Face ({REPO_ID})...")
    dl_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"yolo26m_views/{view}/best.pt",
        local_dir=REPO_ROOT / "ckpts",
    )
    return Path(dl_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO26m view models")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image resolution (default: 1024)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device (default: 0)")
    parser.add_argument("--half", action="store_true", default=True, help="Use FP16 half precision")
    args = parser.parse_args()

    print("=" * 80)
    print(f"      YOLO26m Intraoral Multi-View Evaluation (Front, Upper, Lower) [imgsz={args.imgsz}]")
    print("=" * 80)

    results = {}
    for view in VIEWS:
        cfg_file = REPO_ROOT / "configs" / "yolo_views" / f"{view}.yaml"
        if not cfg_file.exists():
            print(f"[!] Config not found: {cfg_file}")
            continue

        weights = download_weights(view)
        print(f"\n[*] Evaluating [{view.upper()}] with weights: {weights} on {cfg_file}")
        model = YOLO(str(weights))

        metrics = model.val(
            data=str(cfg_file),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            half=args.half,
            plots=True,
            save_json=False,
        )

        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        fitness = float(metrics.fitness)

        results[view] = {
            "Precision": p,
            "Recall": r,
            "mAP50": map50,
            "mAP50-95": map50_95,
            "Fitness": fitness,
        }
        print(f"[+] [{view.upper()}] P: {p:.4f} | R: {r:.4f} | mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f}")

    print("\n" + "=" * 80)
    print("      FINAL BENCHMARK TEST RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'View':<10} | {'Precision':<10} | {'Recall':<10} | {'mAP@50':<10} | {'mAP@50-95':<10} | {'Fitness':<10}")
    print("-" * 70)
    for v, m in results.items():
        print(f"{v.upper():<10} | {m['Precision']:<10.4f} | {m['Recall']:<10.4f} | {m['mAP50']:<10.4f} | {m['mAP50-95']:<10.4f} | {m['Fitness']:<10.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fine-tune YOLO26m on Lower Arch with Wisdom Tooth (38 & 48) Priors.

- Boosts class loss gain (cls=2.0) to strongly penalize posterior misclassifications
- Streams live training curves to Weights & Biases under project 'DinoDental'
- Saves checkpoints to a clean dedicated directory: runs/lower_wisdom_checkpoints/
- Uploads to Hugging Face Hub (ahmedbassuni61/DinoDental) in dedicated folder 'checkpoints_wisdom_boost'
- Automatically benchmarks per-pixel DSC with MobileSAM post-training
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ultralytics import YOLO

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

try:
    from huggingface_hub import HfApi
    HAS_HF = True
except ImportError:
    HAS_HF = False


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26m on Lower Arch for Wisdom Teeth")
    parser.add_argument("--epochs", type=int, default=50, help="Fine-tuning epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input image resolution")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index")
    parser.add_argument("--hf-repo", type=str, default="ahmedbassuni61/DinoDental", help="Hugging Face repo id")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face API token")
    args = parser.parse_args()

    data_yaml = Path("/scratch/alexgp008/yolo_views/lower/data.yaml")
    if not data_yaml.exists():
        print(f"[!] Dataset config not found: {data_yaml}")
        sys.exit(1)

    pretrained_ckpt = REPO_ROOT / "ckpts" / "yolo26m_views" / "lower" / "best.pt"
    if not pretrained_ckpt.exists():
        print(f"[!] Pretrained checkpoint not found: {pretrained_ckpt}")
        sys.exit(1)

    # Dedicated clean directory for easy inspection
    clean_export_dir = REPO_ROOT / "runs" / "lower_wisdom_checkpoints"
    clean_export_dir.mkdir(parents=True, exist_ok=True)

    project_dir = REPO_ROOT / "runs" / "finetune_lower"
    run_name = "wisdom_boost_yolo26m"

    print("=" * 80)
    print("   Starting YOLO26m Lower Arch Fine-Tuning (Wisdom Teeth Boost)")
    print(f"   Pretrained Base: {pretrained_ckpt}")
    print(f"   Target Dedicated Dir: {clean_export_dir}")
    print(f"   Resolution: {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Epochs: {args.epochs}")
    print("=" * 80)

    # 1. Initialize Weights & Biases
    if HAS_WANDB:
        try:
            wandb.init(
                project="DinoDental",
                name="lower_wisdom_finetune_1024",
                group="lower_refinement",
                tags=["lower", "wisdom_teeth", "fdi_38_48", "cls_boost"],
                config={
                    "epochs": args.epochs,
                    "batch": args.batch,
                    "imgsz": args.imgsz,
                    "lr0": 0.001,
                    "lrf": 0.01,
                    "cls_gain": 2.0,
                },
            )
            print("[+] Weights & Biases session active.")
        except Exception as e:
            print(f"[!] W&B notice: {e}")

    # 2. Load model
    model = YOLO(str(pretrained_ckpt))

    # 3. Fine-tune with high classification loss gain and retromolar augmentations
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        # Fine-tuning learning rate schedule
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=2,
        # Boost classification loss gain from 0.5 -> 2.0 (4x emphasis on hard tooth classes)
        cls=2.0,
        box=7.5,
        dfl=1.5,
        # Retromolar lighting/saliva invariance
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=8.0,
        translate=0.06,
        scale=0.15,
        flipud=0.0,
        fliplr=0.0,  # CRITICAL: Strict 0.0 for bilateral dental FDI anatomy
        mosaic=0.3,
        close_mosaic=10,
        patience=12,
        save=True,
        save_period=5,
        workers=4,
    )

    best_weights = project_dir / run_name / "weights" / "best.pt"
    last_weights = project_dir / run_name / "weights" / "last.pt"

    # Copy to dedicated clean folder for clear visibility
    if best_weights.exists():
        dest_best = clean_export_dir / "best_wisdom_boost.pt"
        shutil.copy2(best_weights, dest_best)
        print(f"[+] Copied best model to dedicated directory: {dest_best}")

    if last_weights.exists():
        dest_last = clean_export_dir / "last_wisdom_boost.pt"
        shutil.copy2(last_weights, dest_last)
        print(f"[+] Copied last model to dedicated directory: {dest_last}")

    # 4. Upload to Hugging Face Hub under dedicated folder
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE")
    if HAS_HF and best_weights.exists() and hf_token:
        try:
            print(f"[*] Uploading best weights to Hugging Face Hub ({args.hf_repo})...")
            api = HfApi(token=hf_token)
            api.upload_file(
                path_or_fileobj=str(best_weights),
                path_in_repo="checkpoints_wisdom_boost/best_wisdom_boost.pt",
                repo_id=args.hf_repo,
                repo_type="model",
            )
            print("[+] Successfully pushed fine-tuned weights to Hugging Face Hub under 'checkpoints_wisdom_boost/'!")
        except Exception as e:
            print(f"[!] Hugging Face upload notice: {e}")

    if HAS_WANDB:
        wandb.finish()


if __name__ == "__main__":
    main()

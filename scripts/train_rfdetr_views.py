#!/usr/bin/env python3
"""CLI utility to train RF-DETR (Roboflow Detection Transformer) FDI Tooth Detectors.

Trains independent view-specific models for:
- 'front': 32 permanent teeth classes
- 'upper': 16 maxillary classes
- 'lower': 16 mandibular classes
- 'right': 24 lateral/buccal classes

Weights are saved to work_dirs/rfdetr_views/<view>/ and synchronized to Hugging Face
under the isolated 'rfdetr_views/' subfolder, strictly preserving root best.pt and YOLO checkpoints.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Ensure dinodental package can be imported regardless of execution cwd or PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dinodental.utils.hf_hub import HuggingFaceSync
from dinodental.utils.wandb_logger import WandbDentalLogger

ALL_VIEWS = ("front", "upper", "lower", "right")


def parse_args():
    parser = argparse.ArgumentParser(description="Train View-Specific RF-DETR Dental FDI Detectors")
    parser.add_argument("--view", choices=["all", "front", "upper", "lower", "right"], default="all",
                        help="View to train ('all' runs front, upper, lower sequentially)")
    parser.add_argument("--model-size", choices=["nano", "small", "medium", "large"], default="medium",
                        help="RF-DETR model size variant (default: medium)")
    parser.add_argument("--pretrain-weights", type=str, default=None,
                        help="Optional initial checkpoint weights path")
    parser.add_argument("--data-views-dir", type=str, default="data/yolo_views",
                        help="Root directory containing view folders (front, upper, lower)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per device (default: 8)")
    parser.add_argument("--grad-accum-steps", type=int, default=2, help="Gradient accumulation steps (default: 2)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution")
    parser.add_argument("--output-dir", type=str, default="work_dirs/rfdetr_views",
                        help="Directory to save checkpoints (default: work_dirs/rfdetr_views)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="DinoDental", help="Weights & Biases project name")
    parser.add_argument("--sync-hf", action="store_true", help="Sync best checkpoints to Hugging Face Hub (rfdetr_views/ subfolder)")
    parser.add_argument("--repo-id", type=str, default="ahmedbassuni61/DinoDental", help="Hugging Face repo ID")
    return parser.parse_args()


def train_single_rfdetr_view(view: str, args: argparse.Namespace):
    try:
        import rfdetr
    except ImportError:
        print("[!] Error: 'rfdetr' package is not installed. Run: pip install 'rfdetr[train,loggers]'")
        sys.exit(1)

    view_dir = Path(args.data_views_dir) / view
    if not view_dir.exists():
        print(f"[!] View dataset directory {view_dir} not found! Run scripts/prepare_dataset.py first.")
        return

    run_name = f"rfdetr_{view}"
    run_dir = Path(args.output_dir) / view
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print(f"      Training RF-DETR ({args.model_size.upper()}) View Detector: [{view.upper()}]")
    print("=" * 75)
    print(f"Dataset Dir:       {view_dir}")
    print(f"Model Variant:     RFDETR{args.model_size.capitalize()}")
    print(f"Epochs:            {args.epochs}")
    print(f"Batch Size:        {args.batch_size} (Grad Accum: {args.grad_accum_steps})")
    print(f"Save Directory:    {run_dir}")
    print(f"Hugging Face:      {args.repo_id}/tree/main/rfdetr_views/{run_name}")
    print(f"Weights & Biases:  Project '{args.wandb_project}', Group 'rfdetr_views', Run '{run_name}'")
    print("=" * 75)

    # 1. Initialize W&B Live Sync Logger
    wandb_logger = WandbDentalLogger(
        run_dir=run_dir,
        view_name=view,
        project=args.wandb_project,
        group="rfdetr_views",
        run_name=run_name,
        config={
            "view": view,
            "model_family": "rfdetr",
            "model_size": args.model_size,
            "imgsz": args.imgsz,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "epochs": args.epochs,
            "lr": args.lr,
        },
        enabled=args.wandb,
    ).start_watcher()

    # 2. Initialize Hugging Face Sync saving in isolated 'rfdetr_views' folder
    hf_sync = None
    if args.sync_hf:
        hf_sync = HuggingFaceSync(
            run_dir=run_dir,
            repo_id=args.repo_id,
            run_name=run_name,
            runs_prefix="rfdetr_views",
            save_to_run_folder=True,
            update_overall_best=False,  # Strictly PROTECT root best.pt!
        )
        hf_sync.start_watcher(poll_interval=10.0)

    # 3. Instantiate RF-DETR model variant
    size_map = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "large": "RFDETRLarge",
    }
    cls_name = size_map.get(args.model_size.lower(), "RFDETRMedium")
    model_cls = getattr(rfdetr, cls_name)

    model = model_cls(pretrain_weights=args.pretrain_weights)

    # 4. Launch training
    train_kwargs = {
        "dataset_dir": str(view_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "output_dir": str(run_dir),
    }
    if args.wandb:
        train_kwargs["wandb"] = True
        train_kwargs["project"] = args.wandb_project
        train_kwargs["run"] = run_name

    model.train(**train_kwargs)

    # 5. Finalize loggers & sync
    if hf_sync:
        hf_sync.stop_watcher()
        hf_sync.finish_training(save_dir=run_dir)

    best_pth = run_dir / "checkpoint_best_total.pth"
    wandb_logger.finish_training(weights_path=best_pth if best_pth.exists() else None)
    print(f"\n[+] Finished training RF-DETR for view [{view.upper()}]!")


def main():
    args = parse_args()
    views_to_run = ["front", "upper", "lower"] if args.view == "all" else [args.view]

    for v in views_to_run:
        train_single_rfdetr_view(v, args)


if __name__ == "__main__":
    main()

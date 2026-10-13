#!/usr/bin/env python3
"""CLI utility to train YOLO26 FDI Tooth Detector with single or multi-GPU DDP."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure dinodental package can be imported regardless of execution cwd or PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO26 FDI Tooth Detector")
    parser.add_argument("--data", type=str, default="configs/yolo_unified_32class.yaml", help="Path to YOLO data YAML")
    parser.add_argument("--model", type=str, default="yolo26m.pt", help="Base model weights (e.g. yolo26s.pt, yolo26m.pt, yolo26l.pt)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=32, help="Batch size across all GPUs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=str, default="0", help="GPU device(s), e.g. '0' or '0,1' for 2-GPU DDP or 'cpu'")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--project", type=str, default="runs/train", help="Save directory")
    parser.add_argument("--name", type=str, default="yolo26_teeth_fdi", help="Experiment name")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data).resolve()

    if not data_path.exists():
        print(f"[!] Error: Data config not found: {data_path}")
        sys.exit(1)

    print("=" * 70)
    print("         YOLO26 Dental FDI Tooth Detector Training")
    print("=" * 70)
    print(f"Data config:  {data_path}")
    print(f"Base model:   {args.model}")
    print(f"Epochs:       {args.epochs}")
    print(f"Batch size:   {args.batch}")
    print(f"Resolution:   {args.imgsz}")
    print(f"Device:       {args.device}")
    print("=" * 70)

    # Parse device for Ultralytics DDP: if '0,1' -> list of ints [0, 1]
    device = args.device
    if "," in device:
        device = [int(x.strip()) for x in device.split(",") if x.strip()]
    elif device.isdigit():
        device = int(device)

    model = YOLO(args.model)

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        resume=args.resume,
        # Medical / dental image augmentation hyperparameters
        mosaic=0.5,
        mixup=0.1,
        degrees=10.0,
        translate=0.08,
        scale=0.15,
        shear=2.0,
        flipud=0.0,  # Never flip vertically (upper vs lower arch must not be inverted)
        fliplr=0.0,  # Never flip horizontally (left vs right quadrants must not be inverted)
        hsv_h=0.015,
        hsv_s=0.2,
        hsv_v=0.2,
        save=True,
        save_period=10,
        verbose=True,
    )

    print(f"[+] Training completed. Best weights saved to: {results.save_dir}")


if __name__ == "__main__":
    main()

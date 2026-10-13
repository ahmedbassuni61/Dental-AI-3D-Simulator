#!/usr/bin/env python3
"""CLI utility to train 4 view-specific YOLO26n FDI Tooth Detectors.

Trains independent models for:
- 'front': 16 anterior/premolar classes
- 'upper': 16 maxillary classes
- 'lower': 16 mandibular classes
- 'right': 16 right-lateral classes (left buccal view reuses this model via mirror reflection)

Weights are saved to runs/yolo26n_views/<view>/ and optionally synced to
Hugging Face under the isolated 'yolo26n_views/' subfolder.
"""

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
from dinodental.utils.hf_hub import HuggingFaceSync

ALL_VIEWS = ("front", "upper", "lower", "right")


def parse_args():
    parser = argparse.ArgumentParser(description="Train View-Specific YOLO26n Dental FDI Detectors")
    parser.add_argument("--view", choices=["all", "front", "upper", "lower", "right"], default="all",
                        help="View to train ('all' runs all 4 sequentially)")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="Base model weights (default: yolo26n.pt)")
    parser.add_argument("--configs-dir", type=str, default="configs/yolo_views", help="Directory containing view YAMLs")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience epochs (default: 15)")
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate (default: YOLO auto-default)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size across all GPUs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=str, default="0", help="GPU device(s), e.g. '0' or '0,1' or 'cpu'")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--project", type=str, default=None, help="Save directory (default: runs/<model>_views)")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--sync-hf", action="store_true", help="Sync best checkpoints to Hugging Face Hub (<model>_views/ subfolder)")
    parser.add_argument("--repo-id", type=str, default="ahmedbassuni61/DinoDental", help="Hugging Face repo ID")
    return parser.parse_args()


def train_single_view(
    view_name: str,
    config_path: Path,
    args: argparse.Namespace,
    device: int | list[int] | str,
):
    model_tag = Path(args.model).stem
    project_dir = args.project or f"runs/{model_tag}_views"
    run_dir = Path(project_dir) / view_name

    print("=" * 70)
    print(f"      Training {model_tag.upper()} View-Specific Detector: [{view_name.upper()}]")
    print("=" * 70)
    print(f"Config:      {config_path}")
    print(f"Base model:  {args.model}")
    print(f"Epochs:      {args.epochs}")
    print(f"Batch size:  {args.batch}")
    print(f"Device:      {args.device}")
    print(f"Project:     {project_dir}/{view_name}")
    print("=" * 70)

    model = YOLO(args.model)

    # Hugging Face synchronization strictly in <model>_views/ subfolder
    hf_sync = None
    if args.sync_hf:
        try:
            hf_sync = HuggingFaceSync(
                run_dir=run_dir,
                repo_id=args.repo_id,
                run_name=f"{model_tag}_{view_name}",
                runs_prefix=f"{model_tag}_views",
                save_to_run_folder=True,
                update_overall_best=False,  # Strictly PROTECT root best.pt!
            )
            hf_sync.attach(model)
        except Exception as e:
            print(f"[!] Warning: Could not initialize HF sync for view '{view_name}': {e}")

    train_kwargs = dict(
        data=str(config_path),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        project=project_dir,
        name=view_name,
        resume=args.resume,
    )
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0

    results = model.train(
        **train_kwargs,
        # Medical intraoral photo augmentations
        mosaic=0.5,
        mixup=0.1,
        degrees=10.0,
        translate=0.08,
        scale=0.15,
        shear=2.0,
        flipud=0.0,  # Never flip vertically: preserves upper vs lower arch spatial priors
        fliplr=0.0,  # Never flip horizontally: preserves left vs right quadrant FDI labels
        hsv_h=0.015,
        hsv_s=0.2,
        hsv_v=0.2,
        save=True,
        save_period=10,
        verbose=True,
    )

    print(f"[+] Completed training for view: [{view_name}]. Best weights: {results.save_dir}")
    return results


def main():
    args = parse_args()

    # Parse device for Ultralytics DDP: if '0,1' -> list of ints [0, 1]
    device = args.device
    if "," in device:
        device = [int(x.strip()) for x in device.split(",") if x.strip()]
    elif device.isdigit():
        device = int(device)

    cfg_dir = Path(args.configs_dir).resolve()
    views_to_train = ALL_VIEWS if args.view == "all" else [args.view]

    for v in views_to_train:
        cfg_file = cfg_dir / f"{v}.yaml"
        if not cfg_file.exists():
            # Try alternate naming
            alt = "frontal.yaml" if v == "front" else ("lateral.yaml" if v == "right" else None)
            if alt and (cfg_dir / alt).exists():
                cfg_file = cfg_dir / alt
            else:
                print(f"[!] Error: View config not found: {cfg_file}")
                continue

        train_single_view(v, cfg_file, args, device)

    print("\n" + "=" * 70)
    print(" [✓] View-Specific YOLO26n Training Suite Finished.")
    print("=" * 70)


if __name__ == "__main__":
    main()

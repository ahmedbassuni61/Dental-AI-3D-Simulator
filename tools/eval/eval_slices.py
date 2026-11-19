#!/usr/bin/env python3
"""Per-view slice evaluation for DinoDental YOLO."""

import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="/nfs/slurm/alexgp008/DinoDental/runs/train_molora/unified_3expert/weights/best.pt")
    parser.add_argument("--img-dir", type=str, default="/scratch/alexgp008/yolo_unified/images/val")
    parser.add_argument("--data-yaml", type=str, default="/scratch/alexgp008/yolo_unified/data.yaml")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    scratch_dir = Path("/scratch/alexgp008/slice_eval")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    views = {
        "frontal": list(img_dir.glob("*_frontal.png")),
        "upper": list(img_dir.glob("*_upper_occlusal.png")),
        "lower": list(img_dir.glob("*_lower_occlusal.png")),
    }

    print("=" * 70)
    print("      DinoDental Per-View Slice Evaluation")
    print("=" * 70)
    for v, imgs in views.items():
        print(f"  - {v}: {len(imgs)} images")

    # Read base yaml
    import yaml
    with open(args.data_yaml) as f:
        cfg = yaml.safe_load(f)

    model = YOLO(args.weights)

    results = {}
    for v, imgs in views.items():
        list_file = scratch_dir / f"{v}.txt"
        with open(list_file, "w") as f:
            for p in imgs:
                f.write(f"{p.resolve()}\n")

        v_yaml = scratch_dir / f"data_{v}.yaml"
        v_cfg = dict(cfg)
        v_cfg["val"] = str(list_file)
        with open(v_yaml, "w") as f:
            yaml.dump(v_cfg, f)

        print(f"\n>>> Evaluating slice: {v.upper()} ({len(imgs)} images)...")
        metrics = model.val(
            data=str(v_yaml),
            batch=4,
            imgsz=1024,
            device=args.device,
            plots=False,
            save=False,
            verbose=False
        )
        results[v] = {
            "mAP50": metrics.box.map50,
            "mAP50-95": metrics.box.map,
            "precision": metrics.box.mp,
            "recall": metrics.box.mr,
        }

    print("\n" + "=" * 70)
    print(f"{'View Slice':<15} | {'mAP@50':<10} | {'mAP@50-95':<10} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 70)
    for v, m in results.items():
        print(f"{v.capitalize():<15} | {m['mAP50']*100:6.2f}%    | {m['mAP50-95']*100:6.2f}%    | {m['precision']*100:6.2f}%    | {m['recall']*100:6.2f}%")
    print("=" * 70)

if __name__ == "__main__":
    main()

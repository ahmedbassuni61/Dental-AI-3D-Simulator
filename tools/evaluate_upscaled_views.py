#!/usr/bin/env python3
"""Evaluate YOLO26m view models on downscaled and upscaled test sets.

Simulates lower-resolution image acquisition (e.g., 640x640) followed by
software upscaling (e.g., Bicubic / Lanczos to 1024x1024) to measure
accuracy recovery against native 1024x1024 and native 640x640 benchmarks.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import yaml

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

INTERPOLATIONS = {
    "cubic": cv2.INTER_CUBIC,
    "linear": cv2.INTER_LINEAR,
    "lanczos": cv2.INTER_LANCZOS4,
    "nearest": cv2.INTER_NEAREST,
}

# Verified Reference Baselines
NATIVE_1024_BASELINE = {
    "front": {"Precision": 0.9041, "Recall": 0.9362, "mAP50": 0.9597, "mAP50-95": 0.8820},
    "upper": {"Precision": 0.9827, "Recall": 0.9814, "mAP50": 0.9873, "mAP50-95": 0.9686},
    "lower": {"Precision": 0.9669, "Recall": 0.9267, "mAP50": 0.9449, "mAP50-95": 0.9292},
}

NATIVE_640_BASELINE = {
    "front": {"Precision": 0.8863, "Recall": 0.9145, "mAP50": 0.9374, "mAP50-95": 0.8341},
    "upper": {"Precision": 0.9760, "Recall": 0.9782, "mAP50": 0.9821, "mAP50-95": 0.9512},
    "lower": {"Precision": 0.9514, "Recall": 0.9128, "mAP50": 0.9321, "mAP50-95": 0.8984},
}


def download_weights(view: str) -> Path:
    local_path = CKPT_BASE / view / "best.pt"
    if local_path.exists() and local_path.stat().st_size > 10_000_000:
        return local_path

    print(f"[*] Downloading weights for {view} from Hugging Face ({REPO_ID})...")
    dl_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"yolo26m_views/{view}/best.pt",
        local_dir=REPO_ROOT / "ckpts",
    )
    return Path(dl_path)


def prepare_upscaled_dataset(
    view: str,
    base_dir: Path,
    downscale_res: int,
    upscale_res: int,
    interp_name: str,
) -> Path:
    """Downsample original test images to downscale_res, then upscale to upscale_res."""
    interp_flag = INTERPOLATIONS[interp_name]
    orig_img_dir = base_dir / "images" / "test"
    orig_lbl_dir = base_dir / "labels" / "test"

    tag = f"test_down{downscale_res}_up{upscale_res}_{interp_name}"
    upscaled_img_dir = base_dir / "images" / tag
    upscaled_lbl_dir = base_dir / "labels" / tag

    upscaled_img_dir.mkdir(parents=True, exist_ok=True)
    upscaled_lbl_dir.mkdir(parents=True, exist_ok=True)

    test_images = sorted(list(orig_img_dir.glob("*.jpg")) + list(orig_img_dir.glob("*.png")))
    if not test_images:
        raise FileNotFoundError(f"No test images found in {orig_img_dir}")

    print(f"[*] Processing {len(test_images)} test images for [{view}]: {orig_img_dir.name} -> {tag}")
    for img_path in test_images:
        dest_img_path = upscaled_img_dir / img_path.name
        if not dest_img_path.exists():
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            # Step 1: Downsample to simulate low-res acquisition
            img_down = cv2.resize(img, (downscale_res, downscale_res), interpolation=cv2.INTER_AREA)
            # Step 2: Upscale back to high-res via specified interpolation
            img_up = cv2.resize(img_down, (upscale_res, upscale_res), interpolation=interp_flag)
            cv2.imwrite(str(dest_img_path), img_up)

        # Mirror label file (normalized coordinates are resolution-invariant)
        src_lbl_path = orig_lbl_dir / f"{img_path.stem}.txt"
        dest_lbl_path = upscaled_lbl_dir / f"{img_path.stem}.txt"
        if src_lbl_path.exists() and not dest_lbl_path.exists():
            shutil.copy2(src_lbl_path, dest_lbl_path)

    # Remove any stale label cache in upscaled directory
    for cache_file in base_dir.glob(f"labels/{tag}*.cache"):
        try:
            cache_file.unlink()
        except OSError:
            pass

    return tag


def create_eval_yaml(view: str, base_dir: Path, tag: str) -> Path:
    orig_cfg = REPO_ROOT / "configs" / "yolo_views" / f"{view}.yaml"
    with open(orig_cfg, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Point test split to the upscaled directory
    data["path"] = str(base_dir.resolve())
    data["test"] = f"images/{tag}"

    out_cfg = REPO_ROOT / "configs" / "yolo_views" / f"{view}_{tag}.yaml"
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    with open(out_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    return out_cfg


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO26m on downscaled + upscaled images")
    parser.add_argument("--downscale-res", type=int, default=640, help="Downscale resolution (default: 640)")
    parser.add_argument("--upscale-res", type=int, default=1024, help="Upscale resolution for inference (default: 1024)")
    parser.add_argument("--interpolation", type=str, default="cubic", choices=list(INTERPOLATIONS.keys()), help="Interpolation algorithm")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device (default: 0)")
    parser.add_argument("--half", action="store_true", default=True, help="Use FP16 half precision")
    args = parser.parse_args()

    print("=" * 85)
    print(f"  YOLO26m Upscaling Experiment: {args.downscale_res}px -> {args.upscale_res}px [{args.interpolation.upper()}]")
    print("=" * 85)

    results = {}
    for view in VIEWS:
        # Check standard path locations
        base_dir = REPO_ROOT / "data" / "yolo_views" / view
        if not (base_dir / "images" / "test").exists():
            scratch_dir = Path("/scratch/alexgp008/yolo_views") / view
            if (scratch_dir / "images" / "test").exists():
                base_dir = scratch_dir

        if not (base_dir / "images" / "test").exists():
            print(f"[!] Test split not found for {view} at {base_dir}")
            continue

        tag = prepare_upscaled_dataset(
            view=view,
            base_dir=base_dir,
            downscale_res=args.downscale_res,
            upscale_res=args.upscale_res,
            interp_name=args.interpolation,
        )
        cfg_file = create_eval_yaml(view, base_dir, tag)
        weights = download_weights(view)

        print(f"\n[*] Evaluating [{view.upper()}] with weights: {weights} on {cfg_file}")
        model = YOLO(str(weights))

        metrics = model.val(
            data=str(cfg_file),
            split="test",
            imgsz=args.upscale_res,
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

        results[view] = {
            "Precision": p,
            "Recall": r,
            "mAP50": map50,
            "mAP50-95": map50_95,
        }
        print(f"[+] [{view.upper()}] Upscaled P: {p:.4f} | R: {r:.4f} | mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f}")

    print("\n" + "=" * 95)
    print(f"      COMPARATIVE BENCHMARK: Native 640 vs Upscaled ({args.downscale_res}->{args.upscale_res}) vs Native 1024")
    print("=" * 95)
    print(f"{'View':<8} | {'Metric':<10} | {'Native 640':<12} | {'Upscaled (640->1024)':<22} | {'Native 1024':<12} | {'Recovery Delta'}")
    print("-" * 95)

    for v, m in results.items():
        base640 = NATIVE_640_BASELINE.get(v, {})
        base1024 = NATIVE_1024_BASELINE.get(v, {})

        for metric in ["mAP50", "mAP50-95", "Precision", "Recall"]:
            val_up = m[metric]
            val_640 = base640.get(metric, 0.0)
            val_1024 = base1024.get(metric, 0.0)
            delta = val_up - val_640
            delta_str = f"{delta:+.4f} ({'+' if delta >= 0 else ''}{delta*100:.2f}%)"
            print(f"{v.upper():<8} | {metric:<10} | {val_640:<12.4f} | {val_up:<22.4f} | {val_1024:<12.4f} | {delta_str}")
        print("-" * 95)


if __name__ == "__main__":
    main()

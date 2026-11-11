#!/usr/bin/env python3
"""Evaluate Unsharp Masking and Edge-Preserving restoration on Frontal Intraoral View."""

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

REPO_ID = "ahmedbassuni61/DinoDental"
CKPT_BASE = REPO_ROOT / "ckpts" / "yolo26m_views" / "front"
CKPT_BASE.mkdir(parents=True, exist_ok=True)


def download_front_weights() -> Path:
    local_path = CKPT_BASE / "best.pt"
    if local_path.exists() and local_path.stat().st_size > 10_000_000:
        return local_path

    print(f"[*] Downloading front weights from Hugging Face ({REPO_ID})...")
    dl_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="yolo26m_views/front/best.pt",
        local_dir=REPO_ROOT / "ckpts",
    )
    return Path(dl_path)


def process_image(img_path: Path, method: str) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Could not read image {img_path}")

    # 1. Downscale to 640x640 (simulating low-res sensor)
    img_640 = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)

    # 2. Upscale to 1024x1024 via bicubic
    img_1024 = cv2.resize(img_640, (1024, 1024), interpolation=cv2.INTER_CUBIC)

    if method == "bicubic":
        return img_1024

    elif method == "unsharp":
        # Frequency domain unsharp masking to enhance tooth gaps
        blurred = cv2.GaussianBlur(img_1024, (0, 0), sigmaX=2.0)
        sharpened = cv2.addWeighted(img_1024, 1.5, blurred, -0.5, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    elif method == "edge_preserving":
        # Recursive bilateral edge-preserving filter
        edge_pres = cv2.edgePreservingFilter(img_1024, flags=1, sigma_s=50, sigma_r=0.3)
        blurred = cv2.GaussianBlur(edge_pres, (0, 0), sigmaX=2.0)
        enhanced = cv2.addWeighted(edge_pres, 1.3, blurred, -0.3, 0)
        return np.clip(enhanced, 0, 255).astype(np.uint8)

    else:
        raise ValueError(f"Unknown restoration method: {method}")


def prepare_dataset(base_dir: Path, method: str) -> str:
    orig_img_dir = base_dir / "images" / "test"
    orig_lbl_dir = base_dir / "labels" / "test"

    tag = f"test_front_{method}"
    out_img_dir = base_dir / "images" / tag
    out_lbl_dir = base_dir / "labels" / tag

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    test_images = sorted(list(orig_img_dir.glob("*.jpg")) + list(orig_img_dir.glob("*.png")))
    print(f"[*] Preprocessing {len(test_images)} test images for method: [{method.upper()}]...")

    for p in test_images:
        dest_img = out_img_dir / p.name
        if not dest_img.exists():
            processed = process_image(p, method)
            cv2.imwrite(str(dest_img), processed)

        # Copy normalized labels
        src_lbl = orig_lbl_dir / f"{p.stem}.txt"
        dest_lbl = out_lbl_dir / f"{p.stem}.txt"
        if src_lbl.exists() and not dest_lbl.exists():
            shutil.copy2(src_lbl, dest_lbl)

    # Clear stale cache
    for c in base_dir.glob(f"labels/{tag}*.cache"):
        try:
            c.unlink()
        except OSError:
            pass

    return tag


def create_yaml(base_dir: Path, tag: str) -> Path:
    orig_cfg = REPO_ROOT / "configs" / "yolo_views" / "front.yaml"
    with open(orig_cfg, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    data["path"] = str(base_dir.resolve())
    data["test"] = f"images/{tag}"

    out_cfg = REPO_ROOT / "configs" / "yolo_views" / f"front_{tag}.yaml"
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    with open(out_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    return out_cfg


def main():
    parser = argparse.ArgumentParser(description="Evaluate Front restoration pipelines")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    args = parser.parse_args()

    base_dir = REPO_ROOT / "data" / "yolo_views" / "front"
    if not (base_dir / "images" / "test").exists():
        scratch_dir = Path("/scratch/alexgp008/yolo_views/front")
        if (scratch_dir / "images" / "test").exists():
            base_dir = scratch_dir

    weights = download_front_weights()
    model = YOLO(str(weights))

    methods = ["unsharp", "edge_preserving"]
    results = {}

    for m in methods:
        print(f"\n{'='*80}\n[*] Running Front Evaluation with: {m.upper()}\n{'='*80}")
        tag = prepare_dataset(base_dir, m)
        cfg_file = create_yaml(base_dir, tag)

        metrics = model.val(
            data=str(cfg_file),
            split="test",
            imgsz=1024,
            batch=args.batch,
            device=args.device,
            half=True,
            plots=True,
            save_json=False,
        )

        results[m] = {
            "Precision": float(metrics.box.mp),
            "Recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
        }

    print("\n" + "=" * 90)
    print("      FRONT VIEW RESTORATION COMPARISON SUMMARY")
    print("=" * 90)
    print(f"{'Condition':<25} | {'mAP@50':<10} | {'mAP@50-95':<10} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 90)
    print(f"{'Native 640':<25} | 0.9374     | 0.8341     | 0.8863     | 0.9145")
    print(f"{'Bicubic 640->1024':<25} | 0.9073     | 0.7924     | 0.8362     | 0.8670")
    for m, vals in results.items():
        name = "Unsharp Masking" if m == "unsharp" else "Edge-Preserving"
        print(f"{name:<25} | {vals['mAP50']:<10.4f} | {vals['mAP50-95']:<10.4f} | {vals['Precision']:<10.4f} | {vals['Recall']:<10.4f}")
    print(f"{'Native 1024 (Ground Truth)':<25} | 0.9597     | 0.8820     | 0.9041     | 0.9362")
    print("=" * 90)


if __name__ == "__main__":
    main()

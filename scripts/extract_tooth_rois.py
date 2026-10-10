#!/usr/bin/env python3
"""CLI utility to extract cropped tooth ROIs for downstream fault detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure dinodental package can be imported regardless of execution cwd or PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
from tqdm import tqdm

from dinodental.data.adapter import discover_patient
from dinodental.data.rasterize import rasterize_contours
from dinodental.models.fault_encoder import ToothRoiExtractor


def parse_args():
    parser = argparse.ArgumentParser(description="Extract tooth ROIs for dental fault analysis")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing Patient_* folders")
    parser.add_argument("--out-dir", type=str, default="data/tooth_rois", help="Output directory for cropped ROIs")
    parser.add_argument("--target-size", type=int, default=224, help="Crop target resolution (square)")
    parser.add_argument("--padding", type=float, default=0.15, help="Context padding ratio")
    parser.add_argument("--mask-bg", action="store_true", help="Neutralize background outside tooth mask")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extractor = ToothRoiExtractor(
        target_size=(args.target_size, args.target_size),
        padding_ratio=args.padding,
        mask_background=args.mask_bg,
    )

    metadata_list = []
    patient_dirs = sorted(list(data_dir.glob("Patient_*")))
    print(f"[*] Extracting tooth crops from {len(patient_dirs)} patients...")

    for pdir in tqdm(patient_dirs, desc="Extracting ROIs"):
        prec = discover_patient(pdir)
        if prec is None:
            continue

        for view_label, im_rec in prec.images.items():
            if not im_rec.is_complete or im_rec.image_path is None:
                continue

            img = cv2.imread(str(im_rec.image_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            for inst in im_rec.instances:
                if inst.fdi is None:
                    continue

                mask = rasterize_contours(inst.contours, h, w)
                patch = extractor.extract_crop(
                    image_bgr=img,
                    bbox=inst.bbox,
                    mask=mask,
                    fdi=inst.fdi,
                    view_label=view_label,
                    patient_id=prec.patient_id,
                )

                crop_filename = f"{prec.patient_key}_{view_label}_FDI_{inst.fdi}_{inst.appearance_idx}.png"
                crop_path = out_dir / crop_filename

                cv2.imwrite(str(crop_path), cv2.cvtColor(patch.crop_rgb, cv2.COLOR_RGB2BGR))

                metadata_list.append({
                    "crop_file": crop_filename,
                    "patient_id": prec.patient_id,
                    "view_label": view_label,
                    "fdi": inst.fdi,
                    "arch": inst.arch,
                    "quadrant": inst.quadrant,
                    "bbox": inst.bbox,
                })

    meta_path = out_dir / "roi_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata_list, fh, indent=2)

    print(f"[+] Extracted {len(metadata_list)} tooth ROIs to: {out_dir}")


if __name__ == "__main__":
    main()

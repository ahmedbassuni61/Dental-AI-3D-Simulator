#!/usr/bin/env python3
"""CLI utility to evaluate tooth detection & segmentation against test split."""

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

import cv2
import numpy as np
from tqdm import tqdm

from dinodental.data.adapter import discover_patient, load_dataset_config
from dinodental.data.rasterize import rasterize_contours
from dinodental.evaluation.matching import match_instances
from dinodental.evaluation.metrics import BenchmarkReport
from dinodental.models.sam_segmenter import SamToothSegmenter
from dinodental.models.tooth_pipeline import ToothFdiPipeline
from dinodental.models.yolo_detector import YoloToothDetector
from dinodental.postprocess.rules import PostProcessParams
from dinodental.utils.visualization import overlay_tooth_predictions


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FDI tooth instance segmentation on test split")
    parser.add_argument("--test-dir", type=str, required=True, help="Directory containing test Patient_* folders")
    parser.add_argument("--yolo-weights", type=str, required=True, help="Trained YOLO26 weights (e.g. best.pt)")
    parser.add_argument("--sam-weights", type=str, default="sam_b.pt", help="SAM weights (e.g. sam_b.pt or mobile_sam.pt)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    parser.add_argument("--iou-threshold", type=float, default=0.50, help="Hungarian matching IoU threshold")
    parser.add_argument("--save-vis", type=str, default=None, help="Directory to save visual qualitative panels")
    return parser.parse_args()


def main():
    args = parse_args()
    test_dir = Path(args.test_dir).resolve()
    report = BenchmarkReport()

    print("[*] Initializing YOLO26 + SAM Tooth Pipeline...")
    detector = YoloToothDetector(weights=args.yolo_weights, device=args.device)
    segmenter = SamToothSegmenter(weights=args.sam_weights, device=args.device)
    pipeline = ToothFdiPipeline(detector=detector, segmenter=segmenter, postprocess_params=PostProcessParams())

    patient_dirs = sorted(list(test_dir.glob("Patient_*")))
    print(f"[*] Found {len(patient_dirs)} patients in test directory.")

    vis_dir = Path(args.save_vis).resolve() if args.save_vis else None
    if vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for pdir in tqdm(patient_dirs, desc="Evaluating test cohort"):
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

            # 1. Ground truth masks
            gt_masks = [rasterize_contours(t.contours, h, w) for t in im_rec.instances if t.fdi is not None]
            gt_fdis = [t.fdi for t in im_rec.instances if t.fdi is not None]

            # 2. Pipeline prediction
            pred = pipeline.predict(img, view_label=view_label, apply_postprocessing=True)
            pred_masks = pred.masks
            pred_fdis = pred.fdis

            # 3. Hungarian matching at IoU >= 0.50
            match_res = match_instances(
                gt_masks=gt_masks,
                gt_fdis=gt_fdis,
                pred_masks=pred_masks,
                pred_fdis=pred_fdis,
                iou_threshold=args.iou_threshold,
            )

            report.record(view_label, match_res)

            # Optional visualization
            if vis_dir:
                vis_img = overlay_tooth_predictions(img, pred.instances)
                out_path = vis_dir / f"{prec.patient_key}_{view_label}_pred.jpg"
                cv2.imwrite(str(out_path), vis_img)

    report.print_summary()


if __name__ == "__main__":
    main()

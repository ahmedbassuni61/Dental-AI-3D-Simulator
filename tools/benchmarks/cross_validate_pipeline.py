#!/usr/bin/env python3
"""DinoDental Production 5-Fold Cross-Validation Pipeline with Frozen MobileSAM.

- Model: YOLO26m (yolo26m.pt) trained from scratch across 5 patient-disjoint folds.
- Loss: WisdomWeightedFocalBCE (wisdom classes weighted 2.5x, gamma=1.5).
- SAM: mobile_sam.pt (COMPLETELY FROZEN, zero training).
- Clinical Post-Processing: Conf >= 0.20, FDI deduplication, midline mirror swap.
- Evaluation: Detection metrics (P, R, mAP50, mAP50-95) + Per-pixel Dice Similarity (DSC) on both Val (180 patients) and Holdout Test (100 patients).
- View Chaining: Runs upper (all 5 folds) -> lower (all 5 folds) -> front (all 5 folds).
- Space Efficiency: Saves only best.pt / last.pt (save_period=0).
"""

import argparse
import copy
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ultralytics import YOLO, SAM
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

from dinodental.data.adapter import parse_annotation
from dinodental.data.converter_yolo import ALL_FDI_LABELS, VIEW_CLASS_TO_FDI, VIEW_FDI_LABELS
from dinodental.models.sam_segmenter import load_ultralytics_sam

# Paper benchmarks from SegmentAnyTooth (Zhang et al.)
PAPER_BENCHMARKS = {
    "upper": {"Mean": 0.983, "SD": 0.036, "Median": 0.995, "IQR": 0.004},
    "lower": {"Mean": 0.973, "SD": 0.060, "Median": 0.993, "IQR": 0.007},
    "front": {"Mean": 0.920, "SD": 0.063, "Median": 0.931, "IQR": 0.073},
}

VIEW_FILE_TOKENS = {
    "front": "Center",
    "upper": "Upper",
    "lower": "Down",
}

WISDOM_INDICES_BY_VIEW = {
    "upper": [0, 15],          # FDI 18 (0), FDI 28 (15)
    "lower": [0, 15],          # FDI 48 (0), FDI 38 (15)
    "front": [0, 15, 16, 31],  # FDI 18 (0), FDI 28 (15), FDI 38 (16), FDI 48 (31)
}

WISDOM_FDIS = {18, 28, 38, 48}


# =============================================================================
# 1. WISDOM-WEIGHTED FOCAL LOSS
# =============================================================================
class WisdomWeightedFocalBCE(nn.Module):
    """Focal Loss with per-class positive weighting for wisdom teeth."""
    def __init__(self, nc: int, wisdom_indices: list[int], wisdom_weight: float = 2.5, gamma: float = 1.5):
        super().__init__()
        self.nc = nc
        self.gamma = gamma
        weights = torch.ones(nc, dtype=torch.float32)
        for idx in wisdom_indices:
            if idx < nc:
                weights[idx] = float(wisdom_weight)
        self.register_buffer("class_weights", weights)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(pred_scores, target_scores)
        p = torch.sigmoid(pred_scores)
        p_t = p * target_scores + (1.0 - p) * (1.0 - target_scores)
        focal_factor = (1.0 - p_t).clamp_(min=0.0, max=1.0) ** self.gamma
        cw = self.class_weights.view(1, 1, -1).to(pred_scores.device)
        return bce_loss * focal_factor * cw


def inject_wisdom_loss(view: str, wisdom_weight: float = 2.5, gamma: float = 1.5):
    """Patch Ultralytics DetectionModel to apply WisdomWeightedFocalBCE."""
    indices = WISDOM_INDICES_BY_VIEW.get(view.lower(), [0, 15])
    orig_init_criterion = DetectionModel.init_criterion

    def custom_init_criterion(self):
        crit = orig_init_criterion(self)
        if isinstance(crit, E2ELoss):
            nc = getattr(crit.one2many, "nc", 16)
            custom_bce = WisdomWeightedFocalBCE(nc, indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.one2many.bce = custom_bce
            crit.one2one.bce = custom_bce
        elif isinstance(crit, v8DetectionLoss):
            nc = getattr(crit, "nc", 16)
            custom_bce = WisdomWeightedFocalBCE(nc, indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.bce = custom_bce
        return crit

    DetectionModel.init_criterion = custom_init_criterion
    print(f"[+] Injected WisdomWeightedFocalBCE for [{view.upper()}] (wisdom indices={indices}, weight={wisdom_weight}x, gamma={gamma})")


# =============================================================================
# 2. CLINICAL POST-PROCESSING & SAM SEGMENTATION EVALUATION
# =============================================================================
def load_gt_polygons(json_path: Path, h: int, w: int) -> Dict[int, np.ndarray]:
    """Parse IOP-Compass ground truth JSON and rasterize per-FDI binary masks."""
    if not json_path.exists():
        return {}
    _, _, instances = parse_annotation(json_path)
    gt_masks: Dict[int, np.ndarray] = {}
    for inst in instances:
        if inst.fdi is None or not inst.contours:
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in inst.contours:
            pts = np.array(poly, dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [pts], 1)
        if np.sum(mask) == 0:
            continue
        if inst.fdi in gt_masks:
            gt_masks[inst.fdi] = np.maximum(gt_masks[inst.fdi], mask)
        else:
            gt_masks[inst.fdi] = mask
    return gt_masks


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute per-pixel Dice Similarity Coefficient."""
    intersection = np.sum((pred_mask > 0) & (gt_mask > 0))
    total = np.sum(pred_mask > 0) + np.sum(gt_mask > 0)
    if total == 0:
        return 1.0
    return float((2.0 * intersection) / total)


def apply_clinical_postproc(
    boxes: np.ndarray,
    scores: np.ndarray,
    fdis: list[int | None],
    view: str,
    conf_thresh: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, list[int | None]]:
    """DinoDental clinical box-level post-processing.
    1. Confidence thresholding (conf >= 0.20).
    2. FDI deduplication (highest confidence detection kept per tooth).
    3. Bilateral midline mirror swap correction (11 <-> 21, 41 <-> 31).
    """
    if len(boxes) == 0:
        return boxes, scores, fdis

    # 1. Filter by confidence
    keep = [i for i, s in enumerate(scores) if s >= conf_thresh]
    if not keep:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32), []

    boxes = boxes[keep].copy()
    scores = scores[keep].copy()
    fdis = [fdis[i] for i in keep]

    # 2. Deduplicate per FDI
    seen: dict[int, int] = {}
    dedup_keep: list[int] = []
    for idx in np.argsort(-scores):
        fdi = fdis[int(idx)]
        if fdi is None or fdi not in seen:
            if fdi is not None:
                seen[fdi] = int(idx)
            dedup_keep.append(int(idx))

    dedup_keep.sort()
    boxes = boxes[dedup_keep]
    scores = scores[dedup_keep]
    fdis = [fdis[i] for i in dedup_keep]

    # 3. Bilateral midline swap check (patient right is on image left: 11 < 21, 41 < 31)
    pairs = [(11, 21), (41, 31)] if view == "front" else ([(11, 21)] if view == "upper" else [(41, 31)])
    for right_fdi, left_fdi in pairs:
        i_r = next((i for i, f in enumerate(fdis) if f == right_fdi), None)
        i_l = next((i for i, f in enumerate(fdis) if f == left_fdi), None)
        if i_r is not None and i_l is not None:
            xr = (boxes[i_r, 0] + boxes[i_r, 2]) * 0.5
            xl = (boxes[i_l, 0] + boxes[i_l, 2]) * 0.5
            if xr > xl:
                fdis[i_r], fdis[i_l] = fdis[i_l], fdis[i_r]

    return boxes, scores, fdis


def evaluate_yolo_sam_cohort(
    yolo_model: YOLO,
    sam_model: SAM,
    img_paths: list[Path],
    view: str,
    raw_iop_dir: Path,
    device: str = "0",
    imgsz: int = 1024,
) -> dict:
    """Evaluate YOLO predicted boxes + frozen MobileSAM masks against IOP-Compass ground truth."""
    token = VIEW_FILE_TOKENS[view]
    patient_dices: list[float] = []
    fdi_dices: dict[int, list[float]] = {}

    det_names = getattr(yolo_model.model, "names", {})
    if isinstance(det_names, list):
        det_names = {i: name for i, name in enumerate(det_names)}

    for img_path in img_paths:
        m = re.match(r"^Patient_(\d+)_", img_path.name)
        if not m:
            continue
        pid = m.group(1)

        p_dir = raw_iop_dir / f"Patient_{pid}"
        json_candidates = [
            p_dir / f"IOP_{token}_{pid}.json",
            p_dir / f"IOP_{token}_RawImage_{pid}.json",
        ]
        json_path = next((p for p in json_candidates if p.exists()), None)
        if not json_path:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_masks = load_gt_polygons(json_path, h, w)
        if not gt_masks:
            continue

        # Predict YOLO boxes at low initial confidence
        det_res = yolo_model.predict(
            img,
            imgsz=imgsz,
            conf=0.12,
            iou=0.70,
            device=device,
            half=True,
            verbose=False
        )[0]

        pred_fdi_masks: dict[int, np.ndarray] = {}

        if det_res.boxes is not None and len(det_res.boxes) > 0:
            raw_boxes = det_res.boxes.xyxy.cpu().numpy()
            raw_scores = det_res.boxes.conf.cpu().numpy()
            raw_classes = det_res.boxes.cls.cpu().numpy().astype(int)

            raw_fdis: list[int | None] = []
            for c in raw_classes:
                cls_str = det_names.get(c, str(c))
                fdi_val = None
                try:
                    fdi_val = int(str(cls_str)[-2:])
                except (ValueError, TypeError):
                    pass
                if fdi_val is None or fdi_val < 11 or fdi_val > 48:
                    fdi_val = VIEW_CLASS_TO_FDI.get(view, {}).get(c)
                raw_fdis.append(fdi_val)

            # Apply clinical post-processing
            boxes, scores, fdis = apply_clinical_postproc(
                raw_boxes, raw_scores, raw_fdis, view=view, conf_thresh=0.20
            )

            # Prompt MobileSAM if detections exist
            if len(boxes) > 0:
                sam_res = sam_model(str(img_path), bboxes=boxes, device=device, verbose=False)[0]
                if sam_res.masks is not None:
                    raw_sam = sam_res.masks.data.cpu().numpy()
                    for mask, fdi in zip(raw_sam, fdis):
                        if fdi is None:
                            continue
                        m_bin = mask > 0.5 if mask.dtype != bool else mask
                        if m_bin.shape != (h, w):
                            m_bin = cv2.resize(m_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        m_u8 = m_bin.astype(np.uint8)
                        fdi_int = int(fdi)
                        if fdi_int in pred_fdi_masks:
                            pred_fdi_masks[fdi_int] = np.maximum(pred_fdi_masks[fdi_int], m_u8)
                        else:
                            pred_fdi_masks[fdi_int] = m_u8

        # Calculate DSC for every tooth present in GT
        per_tooth_dsc: dict[int, float] = {}
        for fdi, gt_m in gt_masks.items():
            pred_m = pred_fdi_masks.get(fdi, np.zeros((h, w), dtype=np.uint8))
            dsc = compute_dice(pred_m, gt_m)
            per_tooth_dsc[fdi] = dsc
            if fdi not in fdi_dices:
                fdi_dices[fdi] = []
            fdi_dices[fdi].append(dsc)

        patient_avg = float(np.mean(list(per_tooth_dsc.values()))) if per_tooth_dsc else 0.0
        patient_dices.append(patient_avg)

    if not patient_dices:
        return {"Mean_DSC": 0.0, "Std_DSC": 0.0, "Median_DSC": 0.0, "IQR_DSC": 0.0, "Count": 0}

    wisdom_stats = {}
    for wf in sorted(WISDOM_FDIS):
        vals = fdi_dices.get(wf, [])
        if vals:
            wisdom_stats[str(wf)] = {
                "Mean_DSC": float(np.mean(vals)),
                "Median_DSC": float(np.median(vals)),
                "Count": len(vals),
            }

    return {
        "Mean_DSC": float(np.mean(patient_dices)),
        "Std_DSC": float(np.std(patient_dices)),
        "Median_DSC": float(np.median(patient_dices)),
        "IQR_DSC": float(np.percentile(patient_dices, 75) - np.percentile(patient_dices, 25)),
        "Count": len(patient_dices),
        "Wisdom_Teeth": wisdom_stats,
    }


# =============================================================================
# 3. CROSS-VALIDATION ORCHESTRATOR
# =============================================================================
def run_cross_validation(args):
    raw_iop_dir = Path(args.raw_iop_dir)
    kfold_dir = Path(args.kfold_dir)
    scratch_run_root = Path(args.scratch_run_dir)
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("   DINODENTAL 5-FOLD CROSS-VALIDATION PIPELINE")
    print(f"   Views: {args.views}")
    print(f"   Splits: {args.n_splits} Folds | Epochs: {args.epochs} | Patience: {args.patience}")
    print(f"   Base YOLO: {args.base_model} | Frozen SAM: {args.sam_weights}")
    print(f"   Resolution: {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Device: {args.device}")
    print(f"   Wisdom Boost: {args.wisdom_boost} (Weight={args.wisdom_weight}x, Gamma={args.focal_gamma})")
    print("=" * 80)

    # Pre-load MobileSAM (frozen, zero gradients)
    print(f"[*] Pre-loading frozen MobileSAM: {args.sam_weights} on device {args.device}...")
    sam_model = load_ultralytics_sam(args.sam_weights)

    all_views_summary = {}

    for view in args.views:
        print(f"\n{'='*80}")
        print(f"   STARTING 5-FOLD CROSS-VALIDATION FOR VIEW: [{view.upper()}]")
        print(f"{'='*80}")

        # Patch wisdom loss for this view
        if args.wisdom_boost:
            inject_wisdom_loss(view=view, wisdom_weight=args.wisdom_weight, gamma=args.focal_gamma)

        view_summary_dir = summary_dir / view
        view_summary_dir.mkdir(parents=True, exist_ok=True)
        view_manifest_file = kfold_dir / view / "test.txt"
        test_img_paths = [Path(line.strip()) for line in view_manifest_file.read_text().splitlines() if line.strip()]

        fold_results_list = []

        for k in range(args.n_splits):
            fold_name = f"fold_{k}"
            fold_json_file = view_summary_dir / f"{fold_name}.json"

            # Check if fold already completed
            if fold_json_file.exists():
                try:
                    with open(fold_json_file, "r", encoding="utf-8") as f:
                        saved_res = json.load(f)
                    if "SAM_Val" in saved_res and "SAM_Test" in saved_res:
                        print(f"[+] Fold {k} for [{view.upper()}] already completed! Loaded cached results.")
                        fold_results_list.append(saved_res)
                        continue
                except Exception:
                    pass

            print(f"\n--- [{view.upper()}] Fold {k}/{args.n_splits-1} ---")
            data_yaml = kfold_dir / view / f"data_fold_{k}.yaml"
            if not data_yaml.exists():
                raise FileNotFoundError(f"Missing config: {data_yaml}")

            val_manifest_file = kfold_dir / view / f"fold_{k}_val.txt"
            val_img_paths = [Path(line.strip()) for line in val_manifest_file.read_text().splitlines() if line.strip()]

            # 1. Train YOLO26m from base weights
            fold_scratch_dir = scratch_run_root / view / fold_name
            fold_scratch_dir.mkdir(parents=True, exist_ok=True)

            print(f"[*] Training YOLO26m on Fold {k} training set (720 patients)...")
            base_model_path = Path(args.base_model)
            if not base_model_path.is_absolute() and (REPO_ROOT / base_model_path).exists():
                base_model_path = REPO_ROOT / base_model_path

            yolo = YOLO(str(base_model_path))
            train_res = yolo.train(
                data=str(data_yaml),
                epochs=args.epochs,
                patience=args.patience,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                project=str(scratch_run_root / view),
                name=fold_name,
                exist_ok=True,
                save=True,
                save_period=0,   # Save ONLY best.pt and last.pt to conserve disk space
                plots=True,
                mosaic=0.5,
                mixup=0.1,
                degrees=10.0,
                translate=0.2,
                scale=0.15,
                shear=2.0,
                flipud=0.0,
                fliplr=0.0,     # Bilateral FDI compliance
                workers=4,
            )

            # Retrieve best weights
            candidate_dirs = [
                Path(getattr(train_res, "save_dir", "")),
                Path(getattr(getattr(yolo, "trainer", None), "save_dir", "")),
                scratch_run_root / view / fold_name,
                scratch_run_root / view / f"{fold_name}2",
            ]
            best_weights = None
            for c_dir in candidate_dirs:
                if (c_dir / "weights" / "best.pt").exists():
                    best_weights = c_dir / "weights" / "best.pt"
                    break
                elif (c_dir / "weights" / "last.pt").exists():
                    best_weights = c_dir / "weights" / "last.pt"
                    break

            if best_weights is None:
                raise FileNotFoundError(f"No checkpoint found in candidate directories: {candidate_dirs}")

            # Copy canonical best weights to repo runs directory
            canonical_fold_ckpt_dir = REPO_ROOT / "runs" / "kfold" / view / fold_name
            canonical_fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
            canonical_best = canonical_fold_ckpt_dir / "best.pt"
            shutil.copy2(best_weights, canonical_best)
            print(f"[+] Canonical best weights saved: {canonical_best}")

            # 2. YOLO-only Validation on Fold k Val Set
            print(f"[*] Running YOLO Validation on Fold {k} Val Set (180 patients)...")
            val_model = YOLO(str(canonical_best))
            val_metrics = val_model.val(
                data=str(data_yaml),
                split="val",
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                plots=False,
            )

            yolo_metrics = {
                "Precision": float(val_metrics.box.mp),
                "Recall": float(val_metrics.box.mr),
                "mAP50": float(val_metrics.box.map50),
                "mAP50_95": float(val_metrics.box.map),
                "Fitness": float(0.1 * val_metrics.box.map50 + 0.9 * val_metrics.box.map),
            }
            print(f"[+] YOLO Fold {k} Val: P={yolo_metrics['Precision']:.4f}, R={yolo_metrics['Recall']:.4f}, mAP50={yolo_metrics['mAP50']:.4f}, mAP50-95={yolo_metrics['mAP50_95']:.4f}")

            # 3. Frozen MobileSAM Evaluation on Fold k Val Set (180 patients)
            print(f"[*] Evaluating Frozen MobileSAM on Fold {k} Val Set ({len(val_img_paths)} patients)...")
            sam_val_res = evaluate_yolo_sam_cohort(
                yolo_model=val_model,
                sam_model=sam_model,
                img_paths=val_img_paths,
                view=view,
                raw_iop_dir=raw_iop_dir,
                device=args.device,
                imgsz=args.imgsz,
            )
            print(f"[+] MobileSAM Fold {k} Val DSC: Mean={sam_val_res['Mean_DSC']:.4f} ± {sam_val_res['Std_DSC']:.4f}, Median={sam_val_res['Median_DSC']:.4f}, IQR={sam_val_res['IQR_DSC']:.4f}")

            # 4. Frozen MobileSAM Evaluation on 100 Holdout Test Patients
            print(f"[*] Evaluating Frozen MobileSAM on 100 Holdout Test Patients ({len(test_img_paths)} patients)...")
            sam_test_res = evaluate_yolo_sam_cohort(
                yolo_model=val_model,
                sam_model=sam_model,
                img_paths=test_img_paths,
                view=view,
                raw_iop_dir=raw_iop_dir,
                device=args.device,
                imgsz=args.imgsz,
            )
            print(f"[+] MobileSAM Fold {k} Test DSC: Mean={sam_test_res['Mean_DSC']:.4f} ± {sam_test_res['Std_DSC']:.4f}, Median={sam_test_res['Median_DSC']:.4f}, IQR={sam_test_res['IQR_DSC']:.4f}")

            epochs_done = getattr(getattr(yolo, "trainer", None), "epoch", args.epochs)
            fold_record = {
                "view": view,
                "fold": k,
                "epochs_trained": epochs_done,
                "YOLO_Val": yolo_metrics,
                "SAM_Val": sam_val_res,
                "SAM_Test": sam_test_res,
            }

            with open(fold_json_file, "w", encoding="utf-8") as f:
                json.dump(fold_record, f, indent=2)

            fold_results_list.append(fold_record)

        # Aggregate metrics across all 5 folds for this view
        print(f"\n{'='*80}")
        print(f"   5-FOLD AGGREGATED BENCHMARKS FOR VIEW: [{view.upper()}]")
        print(f"{'='*80}")

        val_map50 = [f["YOLO_Val"]["mAP50"] for f in fold_results_list]
        val_map50_95 = [f["YOLO_Val"]["mAP50_95"] for f in fold_results_list]
        val_p = [f["YOLO_Val"]["Precision"] for f in fold_results_list]
        val_r = [f["YOLO_Val"]["Recall"] for f in fold_results_list]

        sam_val_mean = [f["SAM_Val"]["Mean_DSC"] for f in fold_results_list]
        sam_val_med = [f["SAM_Val"]["Median_DSC"] for f in fold_results_list]
        sam_val_iqr = [f["SAM_Val"]["IQR_DSC"] for f in fold_results_list]

        sam_test_mean = [f["SAM_Test"]["Mean_DSC"] for f in fold_results_list]
        sam_test_med = [f["SAM_Test"]["Median_DSC"] for f in fold_results_list]
        sam_test_iqr = [f["SAM_Test"]["IQR_DSC"] for f in fold_results_list]

        view_summary = {
            "view": view,
            "n_splits": args.n_splits,
            "paper_benchmark": PAPER_BENCHMARKS.get(view, {}),
            "YOLO_Detection": {
                "mAP50_mean": float(np.mean(val_map50)),
                "mAP50_std": float(np.std(val_map50)),
                "mAP50_95_mean": float(np.mean(val_map50_95)),
                "mAP50_95_std": float(np.std(val_map50_95)),
                "Precision_mean": float(np.mean(val_p)),
                "Precision_std": float(np.std(val_p)),
                "Recall_mean": float(np.mean(val_r)),
                "Recall_std": float(np.std(val_r)),
            },
            "MobileSAM_Val_DSC": {
                "Mean_DSC_mean": float(np.mean(sam_val_mean)),
                "Mean_DSC_std": float(np.std(sam_val_mean)),
                "Median_DSC_mean": float(np.mean(sam_val_med)),
                "Median_DSC_std": float(np.std(sam_val_med)),
                "IQR_DSC_mean": float(np.mean(sam_val_iqr)),
                "IQR_DSC_std": float(np.std(sam_val_iqr)),
            },
            "MobileSAM_Test_DSC": {
                "Mean_DSC_mean": float(np.mean(sam_test_mean)),
                "Mean_DSC_std": float(np.std(sam_test_mean)),
                "Median_DSC_mean": float(np.mean(sam_test_med)),
                "Median_DSC_std": float(np.std(sam_test_med)),
                "IQR_DSC_mean": float(np.mean(sam_test_iqr)),
                "IQR_DSC_std": float(np.std(sam_test_iqr)),
            },
            "individual_folds": fold_results_list,
        }

        view_summary_file = view_summary_dir / "view_summary.json"
        with open(view_summary_file, "w", encoding="utf-8") as f:
            json.dump(view_summary, f, indent=2)

        all_views_summary[view] = view_summary

        print(f"[{view.upper()}] Detection mAP50:    {view_summary['YOLO_Detection']['mAP50_mean']:.4f} ± {view_summary['YOLO_Detection']['mAP50_std']:.4f}")
        print(f"[{view.upper()}] Detection mAP50-95: {view_summary['YOLO_Detection']['mAP50_95_mean']:.4f} ± {view_summary['YOLO_Detection']['mAP50_95_std']:.4f}")
        print(f"[{view.upper()}] SAM Val Mean DSC:   {view_summary['MobileSAM_Val_DSC']['Mean_DSC_mean']:.4f} ± {view_summary['MobileSAM_Val_DSC']['Mean_DSC_std']:.4f}")
        print(f"[{view.upper()}] SAM Test Mean DSC:  {view_summary['MobileSAM_Test_DSC']['Mean_DSC_mean']:.4f} ± {view_summary['MobileSAM_Test_DSC']['Mean_DSC_std']:.4f}")
        paper_m = PAPER_BENCHMARKS.get(view, {}).get("Mean", 0.0)
        print(f"[{view.upper()}] Paper Benchmark:   {paper_m:.3f}")

    # Write global Markdown Cross-Validation Report
    generate_markdown_report(all_views_summary, summary_dir / "cross_validation_report.md")
    print("\n[+] Full 5-Fold Cross-Validation Pipeline Completed Successfully!\n")


def generate_markdown_report(summaries: dict, report_path: Path):
    """Generate Markdown cross-validation report with comparison against SegmentAnyTooth paper."""
    lines = [
        "# DinoDental 5-Fold Cross-Validation Benchmark Report",
        "",
        "## 1. Executive Summary",
        "",
        "This report documents the rigorous **5-Fold Cross-Validation** of the **DinoDental YOLO26m** tooth localization and anatomical FDI identification models paired with the **frozen MobileSAM (`mobile_sam.pt`)** instance segmentation pipeline.",
        "",
        "- **Dataset**: IOP-Compass (1,000 patients total).",
        "- **Holdout Test Cohort**: Exactly 100 patients held out strictly as an unseen blind test set across all folds.",
        "- **Train/Val Cohort**: Remaining 900 patients partitioned into 5 patient-disjoint folds (720 train / 180 val per fold).",
        "- **Zero SAM Training**: MobileSAM evaluated in zero-shot frozen mode using YOLO predicted bounding boxes with clinical post-processing (conf >= 0.20, FDI deduplication, midline mirror swap).",
        "",
        "## 2. Global View Benchmark vs. SegmentAnyTooth Paper",
        "",
        "| Intraoral View | Paper Mean DSC | Paper Median (IQR) | DinoDental Val Mean DSC (5-Fold $\\mu \\pm \\sigma$) | DinoDental Val Median (IQR) | DinoDental Test Mean DSC (Holdout 100) | Test Median (IQR) | Detection mAP50 | Detection mAP50-95 |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for view, sm in summaries.items():
        pb = sm.get("paper_benchmark", {})
        p_mean = f"{pb.get('Mean', 0.0):.3f} ± {pb.get('SD', 0.0):.3f}"
        p_med = f"{pb.get('Median', 0.0):.3f} ({pb.get('IQR', 0.0):.3f})"

        sam_v = sm["MobileSAM_Val_DSC"]
        v_mean = f"{sam_v['Mean_DSC_mean']:.4f} ± {sam_v['Mean_DSC_std']:.4f}"
        v_med = f"{sam_v['Median_DSC_mean']:.4f} ({sam_v['IQR_DSC_mean']:.4f})"

        sam_t = sm["MobileSAM_Test_DSC"]
        t_mean = f"{sam_t['Mean_DSC_mean']:.4f} ± {sam_t['Mean_DSC_std']:.4f}"
        t_med = f"{sam_t['Median_DSC_mean']:.4f} ({sam_t['IQR_DSC_mean']:.4f})"

        det = sm["YOLO_Detection"]
        d_m50 = f"{det['mAP50_mean']:.4f} ± {det['mAP50_std']:.4f}"
        d_m95 = f"{det['mAP50_95_mean']:.4f} ± {det['mAP50_95_std']:.4f}"

        lines.append(f"| **{view.capitalize()}** | {p_mean} | {p_med} | **{v_mean}** | {v_med} | **{t_mean}** | {t_med} | {d_m50} | {d_m95} |")

    lines.extend([
        "",
        "## 3. Detailed Per-Fold Breakdown",
        "",
    ])

    for view, sm in summaries.items():
        lines.extend([
            f"### View: {view.capitalize()}",
            "",
            "| Fold | Epochs | YOLO Precision | YOLO Recall | YOLO mAP50 | YOLO mAP50-95 | SAM Val Mean DSC | SAM Val Median DSC | SAM Test Mean DSC | SAM Test Median DSC |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for f in sm.get("individual_folds", []):
            k = f["fold"]
            ep = f.get("epochs_trained", "N/A")
            y_val = f["YOLO_Val"]
            s_val = f["SAM_Val"]
            s_test = f["SAM_Test"]
            lines.append(
                f"| Fold {k} | {ep} | {y_val['Precision']:.4f} | {y_val['Recall']:.4f} | {y_val['mAP50']:.4f} | {y_val['mAP50_95']:.4f} | {s_val['Mean_DSC']:.4f} | {s_val['Median_DSC']:.4f} | {s_test['Mean_DSC']:.4f} | {s_test['Median_DSC']:.4f} |"
            )
        lines.append("")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[+] Markdown Cross-Validation Report saved at: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="DinoDental 5-Fold Cross-Validation Pipeline with Frozen MobileSAM")
    parser.add_argument("--views", nargs="+", default=["upper", "lower", "front"], help="Views to process sequentially")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of folds")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image resolution")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--base-model", type=str, default="yolo26m.pt", help="Base model weights")
    parser.add_argument("--sam-weights", type=str, default="mobile_sam.pt", help="Frozen SAM weights")
    parser.add_argument("--raw-iop-dir", type=str, default="/scratch/alexgp008/IOP-Compass", help="Raw IOP-Compass directory")
    parser.add_argument("--kfold-dir", type=str, default="/scratch/alexgp008/yolo_views/kfold", help="KFold directory with text manifests")
    parser.add_argument("--scratch-run-dir", type=str, default="/scratch/alexgp008/DinoDental_runs/kfold", help="Scratch directory for training runs")
    parser.add_argument("--summary-dir", type=str, default="/nfs/slurm/alexgp008/DinoDental/runs/kfold_summary", help="Directory for summary reports")
    parser.add_argument("--wisdom-boost", action="store_true", default=True, help="Enable Wisdom-Weighted Focal Loss")
    parser.add_argument("--no-wisdom-boost", dest="wisdom_boost", action="store_false", help="Disable Wisdom Boost")
    parser.add_argument("--wisdom-weight", type=float, default=2.5, help="Wisdom loss weight multiplier")
    parser.add_argument("--focal-gamma", type=float, default=1.5, help="Focal loss gamma parameter")
    args = parser.parse_args()

    run_cross_validation(args)


if __name__ == "__main__":
    main()

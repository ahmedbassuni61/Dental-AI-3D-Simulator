#!/usr/bin/env python3
"""Evaluate End-to-End Pipeline: View Classifier (view.pt) + 3 Separate YOLO Models + MobileSAM.

Accurately measures real-world clinical performance by routing unclassified test images
through DentalViewClassifier (EfficientNet-B3 view.pt) before passing them to the
corresponding specialized YOLO26m view model (front, upper, lower) and MobileSAM.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO, SAM

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dinodental.data.adapter import parse_annotation
from dinodental.data.converter_yolo import ALL_FDI_LABELS, VIEW_CLASS_TO_FDI
from dinodental.models.sam_segmenter import load_ultralytics_sam
try:
    from tools.benchmarks.legacy_view_classifier import DentalViewClassifier, TARGET_3VIEWS
except ImportError:
    try:
        from dinodental.models.view_classifier import DentalViewClassifier, TARGET_3VIEWS
    except ImportError:
        DentalViewClassifier = None
        TARGET_3VIEWS = ("front", "upper", "lower")
from dinodental.postprocess.rules import PostProcessParams, postprocess_instances

WISDOM_FDIS = {18, 28, 38, 48}

VIEW_FILE_TOKENS = {
    "front": "Center",
    "upper": "Upper",
    "lower": "Down",
}


def load_gt_polygons(json_path: Path, h: int, w: int) -> Dict[int, np.ndarray]:
    """Parse IOP-Compass JSON and rasterize per-FDI binary ground truth masks."""
    if not json_path.exists():
        return {}

    _, _, instances = parse_annotation(json_path)
    gt_masks = {}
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
    """Compute Dice Similarity Coefficient between two binary masks."""
    intersection = np.sum((pred_mask > 0) & (gt_mask > 0))
    total = np.sum(pred_mask > 0) + np.sum(gt_mask > 0)
    if total == 0:
        return 1.0
    return float((2.0 * intersection) / total)


def _resolve_fdi(det_names: dict, cls_id: int, view: str) -> int | None:
    """Resolve canonical FDI tooth number from YOLO prediction class ID."""
    cls_name = det_names.get(cls_id, str(cls_id))
    fdi = None
    try:
        fdi = int(str(cls_name)[-2:])
    except (ValueError, TypeError):
        pass
    if fdi is None or fdi < 11 or fdi > 48:
        fdi = VIEW_CLASS_TO_FDI.get(view, {}).get(cls_id)
    return fdi


def _apply_detection_postproc(
    boxes: np.ndarray,
    scores: np.ndarray,
    fdis: list[int | None],
    view: str,
) -> tuple[np.ndarray, np.ndarray, list[int | None]]:
    """Dental anatomical post-processing on bounding boxes."""
    if len(boxes) == 0:
        return boxes, scores, fdis

    valid_mask = [f is not None for f in fdis]
    if not all(valid_mask):
        boxes = boxes[valid_mask]
        scores = scores[valid_mask]
        fdis = [f for f, v in zip(fdis, valid_mask) if v]

    # Duplicate resolution: keep highest confidence
    seen: dict[int, int] = {}
    keep = []
    for i, fdi in enumerate(fdis):
        if fdi not in seen:
            seen[fdi] = i
            keep.append(i)
        elif scores[i] > scores[seen[fdi]]:
            keep.remove(seen[fdi])
            seen[fdi] = i
            keep.append(i)

    keep.sort()
    boxes = boxes[keep]
    scores = scores[keep]
    fdis = [fdis[i] for i in keep]

    # Cross-quadrant swap sanity check on central incisors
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


def _segment_and_score(
    sam: SAM,
    img_path: Path,
    boxes: np.ndarray,
    fdis: list[int | None],
    scores: np.ndarray,
    h: int,
    w: int,
    gt_masks: dict[int, np.ndarray],
    view: str,
    use_postproc: bool,
    pp_params: PostProcessParams,
    device: str,
) -> tuple[float, dict[int, float]]:
    """Run MobileSAM on prompt boxes, post-process masks, and compute per-tooth DSC."""
    if len(boxes) == 0:
        return 0.0, {fdi: 0.0 for fdi in gt_masks}

    sam_res = sam(str(img_path), bboxes=boxes, device=device, verbose=False)[0]
    if sam_res.masks is None:
        return 0.0, {fdi: 0.0 for fdi in gt_masks}

    raw_sam = sam_res.masks.data.cpu().numpy()
    masks_bool: list[np.ndarray] = []
    for mask in raw_sam:
        m_bin = mask > 0.5 if mask.dtype != bool else mask
        if m_bin.shape != (h, w):
            m_bin = cv2.resize(m_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        masks_bool.append(m_bin)

    pred_fdi_masks: dict[int, np.ndarray] = {}
    if use_postproc:
        clean_masks, clean_fdis, _, _ = postprocess_instances(
            masks=masks_bool,
            fdis=fdis,
            scores=scores.tolist(),
            params=pp_params,
            view_label=view,
        )
        for m_bool, fdi in zip(clean_masks, clean_fdis):
            if fdi is not None:
                pred_fdi_masks[int(fdi)] = m_bool.astype(np.uint8)
    else:
        for m_bool, fdi in zip(masks_bool, fdis):
            if fdi is None:
                continue
            m_u8 = m_bool.astype(np.uint8)
            fdi_i = int(fdi)
            pred_fdi_masks[fdi_i] = np.maximum(pred_fdi_masks[fdi_i], m_u8) if fdi_i in pred_fdi_masks else m_u8

    per_fdi: dict[int, float] = {}
    for fdi, gt_m in gt_masks.items():
        pred_m = pred_fdi_masks.get(fdi, np.zeros((h, w), dtype=np.uint8))
        per_fdi[fdi] = compute_dice(pred_m, gt_m)

    patient_dsc = float(np.mean(list(per_fdi.values()))) if per_fdi else 0.0
    return patient_dsc, per_fdi


def _summarize_metrics(patient_dices: list[float], fdi_dices: dict[int, list[float]]) -> dict:
    if not patient_dices:
        return {"Mean_DSC": 0.0, "Std_DSC": 0.0, "Median_DSC": 0.0, "IQR_DSC": 0.0, "Count": 0, "Wisdom_Teeth": {}}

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


def main():
    parser = argparse.ArgumentParser(description="Evaluate View Classifier + 3 YOLO Models + MobileSAM")
    parser.add_argument("--view-classifier-weights", type=str, default="weights/view_classifier/view.pt", help="View classifier weights path")
    parser.add_argument("--weights-dir", type=str, default="weights/yolo_views", help="Directory containing front/best.pt, upper/best.pt, lower/best.pt")
    parser.add_argument("--sam-weights", type=str, default="weights/sam/mobile_sam.pt", help="MobileSAM weights")
    parser.add_argument("--max-patients", type=int, default=100, help="Test patients per view")
    parser.add_argument("--imgsz", type=int, default=1024, help="Inference resolution")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--out-prefix", type=str, default="baseline_view_classifier_3models", help="Output prefix")
    args = parser.parse_args()

    print("=" * 100)
    print("   END-TO-END BENCHMARK: VIEW CLASSIFIER (view.pt) + 3 SEPARATE YOLO MODELS + MOBILESAM")
    print(f"   View Classifier: {args.view_classifier_weights}")
    print(f"   YOLO Models Dir: {args.weights_dir}")
    print(f"   MobileSAM:       {args.sam_weights}")
    print(f"   Resolution:      {args.imgsz}x{args.imgsz} | Max Patients per view: {args.max_patients}")
    print("=" * 100)

    raw_dir = Path("/scratch/alexgp008/IOP-Compass")
    yolo_views_dir = Path("/scratch/alexgp008/yolo_views")
    out_dir = REPO_ROOT / "runs" / "mobilesam_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load View Classifier
    vc_path = Path(args.view_classifier_weights) if Path(args.view_classifier_weights).is_absolute() else REPO_ROOT / args.view_classifier_weights
    print(f"[*] Loading View Classifier: {vc_path}...")
    device_str = f"cuda:{args.device}" if args.device.isdigit() else args.device
    view_classifier = DentalViewClassifier(weights_path=str(vc_path), device=device_str)

    # 2. Load 3 YOLO models
    yolo_models = {}
    weights_dir = Path(args.weights_dir) if Path(args.weights_dir).is_absolute() else REPO_ROOT / args.weights_dir
    for v in ["front", "upper", "lower"]:
        w_path = weights_dir / v / "best.pt"
        if not w_path.exists():
            w_path = weights_dir / v / "yolo26m_run" / "weights" / "best.pt"
        print(f"[*] Loading YOLO [{v.upper()}]: {w_path}...")
        yolo_models[v] = YOLO(str(w_path))

    # 3. Load MobileSAM
    sam_path = Path(args.sam_weights) if Path(args.sam_weights).is_absolute() else REPO_ROOT / args.sam_weights
    print(f"[*] Loading MobileSAM: {sam_path}...")
    sam = load_ultralytics_sam(str(sam_path))

    pp_params = PostProcessParams()

    views = ["lower", "front", "upper"]
    overall_classification_results = {"correct": 0, "total": 0, "confusion_matrix": {gt: {pred: 0 for pred in views} for gt in views}}
    
    results_by_view = {}
    comparison_by_view = {}

    all_raw_dices = []
    all_post_dices = []

    for gt_view in views:
        token = VIEW_FILE_TOKENS[gt_view]
        test_img_dir = yolo_views_dir / gt_view / "images" / "test"
        if not test_img_dir.exists():
            print(f"[!] Test dir not found for {gt_view}: {test_img_dir}")
            continue

        test_img_paths = sorted(list(test_img_dir.glob("*.png")) + list(test_img_dir.glob("*.jpg")))
        if args.max_patients > 0:
            test_img_paths = test_img_paths[:args.max_patients]

        print(f"\n[*] Evaluating Ground Truth View: [{gt_view.upper()}] ({len(test_img_paths)} images) through View Classifier...")

        view_correct = 0
        raw_dices: list[float] = []
        raw_fdi_dices: dict[int, list[float]] = {}
        post_dices: list[float] = []
        post_fdi_dices: dict[int, list[float]] = {}
        routing_log = []

        for img_idx, img_path in enumerate(test_img_paths):
            m = re.match(r"^Patient_(\d+)_", img_path.name)
            if not m:
                continue
            pid = m.group(1)

            p_dir = raw_dir / f"Patient_{pid}"
            json_candidates = [
                p_dir / f"IOP_{token}_{pid}.json",
                p_dir / f"{token}_{pid}.json",
                p_dir / f"Patient_{pid}_{token}.json",
            ]
            json_path = next((p for p in json_candidates if p.exists()), None)
            if not json_path:
                continue

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            gt_masks = load_gt_polygons(json_path, h, w)
            if not gt_masks:
                continue

            # Step 1: Run DentalViewClassifier
            pred_view, conf_pct, probs_3, _ = view_classifier.classify_3view(img_bgr)
            is_correct = (pred_view == gt_view)
            if is_correct:
                view_correct += 1
                overall_classification_results["correct"] += 1
            overall_classification_results["total"] += 1
            overall_classification_results["confusion_matrix"][gt_view][pred_view] += 1

            routing_log.append({
                "patient": pid,
                "gt_view": gt_view,
                "pred_view": pred_view,
                "confidence": conf_pct,
                "is_correct": is_correct,
            })

            # Step 2: Route to the predicted YOLO model
            active_yolo = yolo_models[pred_view]
            det_names = active_yolo.model.names if hasattr(active_yolo, "model") else {}

            # Step 3: Run YOLO Detection
            det_res = active_yolo(str(img_path), imgsz=args.imgsz, conf=0.15, device=args.device, verbose=False)[0]
            if len(det_res.boxes) > 0:
                raw_boxes = det_res.boxes.xyxy.cpu().numpy()
                raw_scores = det_res.boxes.conf.cpu().numpy()
                raw_cls = det_res.boxes.cls.cpu().numpy().astype(int)
                raw_fdis = [_resolve_fdi(det_names, c, pred_view) for c in raw_cls]
            else:
                raw_boxes = np.zeros((0, 4), dtype=np.float32)
                raw_scores = np.zeros((0,), dtype=np.float32)
                raw_fdis = []

            # Step 4: Segment and Score RAW
            raw_patient_dsc, raw_fdi_map = _segment_and_score(
                sam, img_path, raw_boxes, raw_fdis, raw_scores, h, w, gt_masks,
                view=pred_view, use_postproc=False, pp_params=pp_params, device=args.device
            )
            raw_dices.append(raw_patient_dsc)
            for fdi, d in raw_fdi_map.items():
                raw_fdi_dices.setdefault(fdi, []).append(d)

            # Step 5: Post-processed detection + segmentation
            pp_boxes, pp_scores, pp_fdis = _apply_detection_postproc(raw_boxes.copy(), raw_scores.copy(), list(raw_fdis), view=pred_view)
            post_patient_dsc, post_fdi_map = _segment_and_score(
                sam, img_path, pp_boxes, pp_fdis, pp_scores, h, w, gt_masks,
                view=pred_view, use_postproc=True, pp_params=pp_params, device=args.device
            )
            post_dices.append(post_patient_dsc)
            for fdi, d in post_fdi_map.items():
                post_fdi_dices.setdefault(fdi, []).append(d)

            if (img_idx + 1) % 25 == 0 or (img_idx + 1) == len(test_img_paths):
                acc = (view_correct / (img_idx + 1)) * 100.0
                print(f"  [{img_idx + 1}/{len(test_img_paths)}] View Acc: {acc:.1f}% | Raw DSC: {np.mean(raw_dices):.4f} | Post DSC: {np.mean(post_dices):.4f}")

        acc_pct = (view_correct / len(test_img_paths)) * 100.0 if test_img_paths else 0.0
        print(f"\n[+] [{gt_view.upper()}] Routing Accuracy: {view_correct}/{len(test_img_paths)} ({acc_pct:.2f}%)")
        print(f"    Raw Mean DSC:      {np.mean(raw_dices):.4f} ± {np.std(raw_dices):.4f} (Median: {np.median(raw_dices):.4f})")
        print(f"    PostProc Mean DSC: {np.mean(post_dices):.4f} ± {np.std(post_dices):.4f} (Median: {np.median(post_dices):.4f})")

        all_raw_dices.extend(raw_dices)
        all_post_dices.extend(post_dices)

        results_by_view[gt_view] = _summarize_metrics(post_dices, post_fdi_dices)
        results_by_view[gt_view]["Routing_Accuracy"] = acc_pct
        comparison_by_view[gt_view] = {
            "Raw": _summarize_metrics(raw_dices, raw_fdi_dices),
            "PostProc": _summarize_metrics(post_dices, post_fdi_dices),
            "Routing_Accuracy": acc_pct,
        }

    overall_acc = (overall_classification_results["correct"] / overall_classification_results["total"]) * 100.0 if overall_classification_results["total"] else 0.0
    summary = {
        "pipeline": "View Classifier (view.pt) + 3 Separate YOLO Models + MobileSAM",
        "overall_routing_accuracy": overall_acc,
        "confusion_matrix": overall_classification_results["confusion_matrix"],
        "overall_raw_mean_dsc": float(np.mean(all_raw_dices)),
        "overall_raw_median_dsc": float(np.median(all_raw_dices)),
        "overall_postproc_mean_dsc": float(np.mean(all_post_dices)),
        "overall_postproc_median_dsc": float(np.median(all_post_dices)),
        "by_view": comparison_by_view,
    }

    report_file = out_dir / f"{args.out_prefix}_summary.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 120)
    print("   FINAL COMPARISON: VIEW CLASSIFIER + 3 SEPARATE YOLO MODELS + MOBILESAM")
    print("=" * 120)
    print(f"Overall View Classifier Routing Accuracy: {overall_acc:.2f}% ({overall_classification_results['correct']}/{overall_classification_results['total']})")
    print(f"Overall Raw Mean DSC:      {np.mean(all_raw_dices):.4f} (Median: {np.median(all_raw_dices):.4f})")
    print(f"Overall PostProc Mean DSC: {np.mean(all_post_dices):.4f} (Median: {np.median(all_post_dices):.4f})")
    print("-" * 120)
    for v in views:
        res = comparison_by_view.get(v, {})
        acc = res.get("Routing_Accuracy", 0.0)
        p_mean = res.get("PostProc", {}).get("Mean_DSC", 0.0)
        p_med = res.get("PostProc", {}).get("Median_DSC", 0.0)
        print(f"View [{v.upper()}]: Routing Acc: {acc:5.1f}% | PostProc Mean DSC: {p_mean:.4f} | Median: {p_med:.4f}")
    print("=" * 120)
    print(f"[+] Saved summary to {report_file}")


if __name__ == "__main__":
    main()

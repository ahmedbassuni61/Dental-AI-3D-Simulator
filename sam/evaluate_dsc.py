#!/usr/bin/env python3
"""Evaluate End-to-End YOLO26m + MobileSAM on IOP-Compass Test Cohort.

Calculates realistic per-pixel Dice Similarity Coefficient (DSC)
and compares directly with SegmentAnyTooth published paper benchmarks.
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

def _get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return p.parents[4]

REPO_ROOT = _get_repo_root()
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dinodental.data.adapter import parse_annotation
from dinodental.data.converter_yolo import ALL_FDI_LABELS, VIEW_CLASS_TO_FDI, VIEW_FDI_LABELS
from dinodental.models.sam.segmenter import load_ultralytics_sam
from dinodental.postprocess.rules import PostProcessParams, postprocess_instances

WISDOM_FDIS = {18, 28, 38, 48}

# View token mappings in IOP-Compass
VIEW_FILE_TOKENS = {
    "front": "Center",
    "lower": "Down",
    "upper": "Upper",
    "right": "Right",
    "left": "Left",
}

VIEW_IMAGE_NAMES = {
    "front": "frontal",
    "lower": "lower_occlusal",
    "upper": "upper_occlusal",
    "right": "right_buccal",
    "left": "left_buccal",
}

PAPER_BENCHMARKS = {
    "front": {"Mean": 0.920, "SD": 0.063, "Median": 0.931, "IQR": 0.073},
    "lower": {"Mean": 0.973, "SD": 0.060, "Median": 0.993, "IQR": 0.007},
    "upper": {"Mean": 0.983, "SD": 0.036, "Median": 0.995, "IQR": 0.004},
    "right": {"Mean": 0.000, "SD": 0.000, "Median": 0.000, "IQR": 0.000},
    "left": {"Mean": 0.000, "SD": 0.000, "Median": 0.000, "IQR": 0.000},
}
PAPER_MEAN_DSC = {k: v["Mean"] for k, v in PAPER_BENCHMARKS.items()}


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
        return 1.0  # Both empty -> perfect agreement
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
    """Apply DinoDental clinical box-level post-processing.

    1. Unified confidence threshold: >=0.20 for all FDI teeth (including wisdom 18, 28, 38, 48).
    2. Unique tooth deduplication: retain highest confidence detection per FDI.
    3. Bilateral midline mirror swap correction (11<->21 and 41<->31).
    """
    if len(boxes) == 0:
        return boxes, scores, fdis

    # 1. Confidence threshold (0.20 across all teeth)
    keep = [i for i, s in enumerate(scores) if s >= 0.20]
    if not keep:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32), []

    boxes = boxes[keep].copy()
    scores = scores[keep].copy()
    fdis = [fdis[i] for i in keep]

    # 2. Deduplicate per FDI (highest confidence wins)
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

    # 3. Bilateral midline swap check (patient right on image left: 11 < 21, 41 < 31)
    if view in ("front", "upper", "lower"):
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
    """Run MobileSAM on prompt boxes, optionally post-process masks, and compute per-tooth DSC."""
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
    """Compute Mean, SD, Median, IQR, and wisdom-tooth summary."""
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
    parser = argparse.ArgumentParser(description="Evaluate YOLO + MobileSAM DSC on test set")
    parser.add_argument(
        "--views",
        nargs="+",
        default=["front", "lower", "upper", "right", "left"],
        help="Views to evaluate in order (default: front lower upper right left)",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        default="/scratch/alexgp008/yolo_unified_5views/images/test",
        help="Path to unified test images directory containing all 5 views",
    )
    parser.add_argument("--weights", type=str, default=None, help="Explicit path to YOLO weights")
    parser.add_argument("--weights-dir", type=str, default=None, help="Directory containing <view>/best.pt")
    parser.add_argument("--max-patients", type=int, default=100, help="Number of test patients to evaluate")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--imgsz", type=int, default=1024, help="YOLO inference resolution (default: 1024)")
    parser.add_argument("--sam-weights", type=str, default="mobile_sam.pt", help="SAM checkpoint path/name")
    parser.add_argument("--out-prefix", type=str, default="mobilesam", help="Output JSON filename prefix")
    parser.add_argument("--postproc", action="store_true", help="Apply DinoDental FDI + mask post-processing")
    parser.add_argument("--compare-postproc", action="store_true", help="Evaluate both Raw and Post-Processed side-by-side")
    parser.add_argument("--save-visuals", action="store_true", default=True, help="Save overlay visualizations")
    args = parser.parse_args()

    print("=" * 100)
    print(f"   Evaluating YOLO26m (imgsz={args.imgsz}) + {args.sam_weights} End-to-End Pixel DSC on Test Set")
    print(f"   Evaluation Order: {' -> '.join(args.views)}")
    print("=" * 100)

    raw_dir = Path("/scratch/alexgp008/IOP-Compass")
    yolo_views_dir = Path("/scratch/alexgp008/yolo_views")
    test_dir_path = Path(args.test_dir) if args.test_dir else None
    out_dir = REPO_ROOT / "runs" / "mobilesam_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    report_file = out_dir / f"{args.out_prefix}_dsc_summary.json"
    results_by_view = {}
    if report_file.exists():
        try:
            with open(report_file, "r", encoding="utf-8") as f:
                results_by_view = json.load(f)
        except Exception:
            results_by_view = {}

    cmp_file = out_dir / f"{args.out_prefix}_1024_postproc_comparison.json"
    comparison_by_view = {}
    if cmp_file.exists():
        try:
            with open(cmp_file, "r", encoding="utf-8") as f:
                comparison_by_view = json.load(f)
        except Exception:
            comparison_by_view = {}
    pp_params = PostProcessParams()

    # Load SAM once
    print(f"[*] Loading SAM model: {args.sam_weights}...")
    sam = load_ultralytics_sam(args.sam_weights)

    run_raw = not args.postproc or args.compare_postproc
    run_post = args.postproc or args.compare_postproc

    for view in args.views:
        if view not in VIEW_FILE_TOKENS:
            print(f"[!] Warning: Unknown view '{view}', skipping.")
            continue

        token = VIEW_FILE_TOKENS[view]
        img_suffix = VIEW_IMAGE_NAMES.get(view, view)

        if args.weights:
            weights = Path(args.weights)
        elif args.weights_dir:
            weights = Path(args.weights_dir) / view / "best.pt"
            if not weights.exists():
                weights = Path(args.weights_dir) / view / "yolo26m_run" / "weights" / "best.pt"
        else:
            weights = REPO_ROOT / "runs" / "train_scratch" / view / "best.pt"
            if not weights.exists():
                weights = REPO_ROOT / "ckpts" / "yolo26m_views" / view / "best.pt"

        if not weights.exists():
            print(f"[!] Checkpoint not found: {weights}")
            continue

        test_img_paths = []
        if test_dir_path and test_dir_path.exists():
            test_img_paths = sorted(
                list(test_dir_path.glob(f"*_{img_suffix}.png")) +
                list(test_dir_path.glob(f"*_{img_suffix}.jpg"))
            )
        if not test_img_paths and (yolo_views_dir / view / "images" / "test").exists():
            test_img_dir = yolo_views_dir / view / "images" / "test"
            test_img_paths = sorted(list(test_img_dir.glob("*.png")) + list(test_img_dir.glob("*.jpg")))

        if not test_img_paths:
            print(f"[!] Test images directory not found for view [{view}] (checked {args.test_dir})")
            continue

        if args.max_patients > 0:
            test_img_paths = test_img_paths[:args.max_patients]

        print(f"\n[*] Evaluating View: [{view.upper()}] on {len(test_img_paths)} test images (imgsz={args.imgsz}) with {weights}...")
        yolo = YOLO(str(weights))

        raw_dices: list[float] = []
        raw_fdi_dices: dict[int, list[float]] = {}
        post_dices: list[float] = []
        post_fdi_dices: dict[int, list[float]] = {}
        outlier_log: list[tuple[float, str, int, int, int, float]] = []

        for img_idx, img_path in enumerate(test_img_paths):
            m = re.match(r"^Patient_(\d+)_", img_path.name)
            if not m:
                continue
            pid = m.group(1)

            p_dir = raw_dir / f"Patient_{pid}"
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

            # Run YOLO once at low conf=0.12 so adaptive filter can inspect third molars (18, 28, 38, 48)
            base_conf = 0.12 if run_post else 0.25
            det_res = yolo.predict(img, imgsz=args.imgsz, conf=base_conf, iou=0.70, device=args.device, half=True, verbose=False)[0]

            if det_res.boxes is not None and len(det_res.boxes) > 0:
                boxes_all = det_res.boxes.xyxy.cpu().numpy()
                scores_all = det_res.boxes.conf.cpu().numpy()
                classes_all = det_res.boxes.cls.cpu().numpy().astype(int)
                fdis_all = [_resolve_fdi(det_res.names, int(c), view) for c in classes_all]
            else:
                boxes_all = np.zeros((0, 4), dtype=np.float32)
                scores_all = np.zeros(0, dtype=np.float32)
                fdis_all = []

            raw_dsc_val = 0.0
            post_dsc_val = 0.0
            n_raw = 0
            n_post = 0

            if run_raw:
                raw_keep = [i for i, s in enumerate(scores_all) if s >= 0.25]
                raw_boxes = boxes_all[raw_keep] if raw_keep else np.zeros((0, 4), dtype=np.float32)
                raw_scores = scores_all[raw_keep] if raw_keep else np.zeros(0, dtype=np.float32)
                raw_fdis = [fdis_all[i] for i in raw_keep]
                n_raw = len(raw_boxes)
                raw_dsc_val, raw_per_fdi = _segment_and_score(
                    sam, img_path, raw_boxes, raw_fdis, raw_scores, h, w, gt_masks, view, False, pp_params, args.device
                )
                raw_dices.append(raw_dsc_val)
                for fdi, d in raw_per_fdi.items():
                    raw_fdi_dices.setdefault(fdi, []).append(d)

            if run_post:
                pp_boxes, pp_scores, pp_fdis = _apply_detection_postproc(boxes_all, scores_all, fdis_all, view)
                n_post = len(pp_boxes)
                post_dsc_val, pp_per_fdi = _segment_and_score(
                    sam, img_path, pp_boxes, pp_fdis, pp_scores, h, w, gt_masks, view, True, pp_params, args.device
                )
                post_dices.append(post_dsc_val)
                for fdi, d in pp_per_fdi.items():
                    post_fdi_dices.setdefault(fdi, []).append(d)

            track_dsc = post_dsc_val if run_post else raw_dsc_val
            outlier_log.append((track_dsc, pid, len(gt_masks), n_raw, n_post, raw_dsc_val))

            if (img_idx + 1) % 25 == 0 or (img_idx + 1) == len(test_img_paths):
                msg = f"  [{img_idx + 1}/{len(test_img_paths)}]"
                if run_raw:
                    msg += f" Raw Mean DSC: {np.mean(raw_dices):.4f}"
                if run_post:
                    msg += f" | PostProc Mean DSC: {np.mean(post_dices):.4f}"
                print(msg)

        raw_sum = _summarize_metrics(raw_dices, raw_fdi_dices) if run_raw else None
        post_sum = _summarize_metrics(post_dices, post_fdi_dices) if run_post else None

        if post_sum is not None:
            results_by_view[view] = post_sum
        elif raw_sum is not None:
            results_by_view[view] = raw_sum

        comparison_by_view[view] = {
            "raw_1024": raw_sum,
            "postproc_1024": post_sum,
            "paper_table1": PAPER_BENCHMARKS.get(view, {}),
        }

        if raw_sum:
            print(f"[+] [{view.upper()}] RAW {args.imgsz} Mean: {raw_sum['Mean_DSC']:.4f} ± {raw_sum['Std_DSC']:.4f} | Median: {raw_sum['Median_DSC']:.4f} | IQR: {raw_sum['IQR_DSC']:.4f} (N={raw_sum['Count']})")
            if raw_sum["Wisdom_Teeth"]:
                print(f"    Raw Wisdom DSC: {raw_sum['Wisdom_Teeth']}")
        if post_sum:
            print(f"[+] [{view.upper()}] POST-PROC {args.imgsz} Mean: {post_sum['Mean_DSC']:.4f} ± {post_sum['Std_DSC']:.4f} | Median: {post_sum['Median_DSC']:.4f} | IQR: {post_sum['IQR_DSC']:.4f} (N={post_sum['Count']})")
            if post_sum["Wisdom_Teeth"]:
                print(f"    PostProc Wisdom DSC: {post_sum['Wisdom_Teeth']}")

        outlier_log.sort(key=lambda x: x[0])
        print(f"    Lowest 5 patients for [{view.upper()}]: " + ", ".join(
            f"P{pid}(GT={ngt},Raw={nr}->{raw_v:.3f},Post={np_v}->{dsc:.3f})"
            for dsc, pid, ngt, nr, np_v, raw_v in outlier_log[:5]
        ))

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(results_by_view, f, indent=2)
    with open(cmp_file, "w", encoding="utf-8") as f:
        json.dump(comparison_by_view, f, indent=2)
    print(f"\n[+] Saved DSC summary to {report_file}")
    print(f"[+] Saved 1024 + PostProc comparison to {cmp_file}")

    print("\n" + "=" * 125)
    print("   END-TO-END SEGMENTATION COMPARISON: RAW 1024 vs. POST-PROCESSED 1024 vs. SEGMENTANYTOOTH PAPER (TABLE 1)")
    print("=" * 125)
    print(f"{'View':<8} | {'Raw 1024 Mean (Med)':<23} | {'PostProc 1024 Mean (Med)':<26} | {'Paper Mean (Med)':<22} | {'Post-Paper Mean':<16} | {'Post-Paper Med'}")
    print("-" * 125)
    for v in args.views:
        cmp_data = comparison_by_view.get(v, {})
        p = PAPER_BENCHMARKS.get(v, {"Mean": 0.0, "Median": 0.0})
        r = cmp_data.get("raw_1024") or {}
        pp = cmp_data.get("postproc_1024") or r
        r_str = f"{r.get('Mean_DSC', 0):.4f} ({r.get('Median_DSC', 0):.4f})" if r else "N/A"
        pp_mean = pp.get("Mean_DSC", 0.0) if pp else 0.0
        pp_med = pp.get("Median_DSC", 0.0) if pp else 0.0
        pp_str = f"{pp_mean:.4f} ({pp_med:.4f})" if pp else "N/A"
        if p["Mean"] > 0:
            pap_str = f"{p['Mean']:.4f} ({p['Median']:.4f})"
            d_mean = (pp_mean - p["Mean"]) * 100
            d_med = (pp_med - p["Median"]) * 100
            diff_str = f"{'+' if d_mean >= 0 else ''}{d_mean:.2f}%          | {'+' if d_med >= 0 else ''}{d_med:.2f}%"
        else:
            pap_str = "N/A (Lateral)"
            diff_str = "N/A (New View)      | N/A"
        print(f"{v.upper():<8} | {r_str:<23} | {pp_str:<26} | {pap_str:<22} | {diff_str}")
    print("=" * 125)


if __name__ == "__main__":
    main()

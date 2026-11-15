"""Exhaustive Clinical Diagnostic Benchmark for Lower Arch YOLO Model.

Diagnoses root causes of lower arch accuracy drops and evaluates:
1. RAW YOLO (pure detector proposals at conf=0.15)
2. POST-PROCESSED YOLO (deduplication + midline swap check)
3. ARCH-FILTERED YOLO (parabolic polynomial arch fit + off-arch outlier rejection)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

# Lower arch FDI classes in order of YOLO class index 0..15
LOWER_CLASSES = [
    "48", "47", "46", "45", "44", "43", "42", "41",
    "31", "32", "33", "34", "35", "36", "37", "38"
]
CLASS_TO_FDI = {i: int(c) for i, c in enumerate(LOWER_CLASSES)}
FDI_TO_CLASS = {int(c): i for i, c in enumerate(LOWER_CLASSES)}

# Anatomical quadrants
Q4_FDIS = [48, 47, 46, 45, 44, 43, 42, 41]
Q3_FDIS = [31, 32, 33, 34, 35, 36, 37, 38]


def box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return float(inter / union) if union > 0 else 0.0


def match_boxes_hungarian(
    gt_boxes: np.ndarray,
    gt_fdis: list[int],
    pred_boxes: np.ndarray,
    pred_fdis: list[int],
    pred_confs: list[float],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Perform Hungarian 1-to-1 matching at IoU >= iou_thresh."""
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)

    if n_gt == 0 and n_pred == 0:
        return {
            "matches": [],
            "unmatched_gt": [],
            "unmatched_pred": [],
            "n_gt": 0,
            "n_pred": 0,
        }

    if n_gt == 0:
        return {
            "matches": [],
            "unmatched_gt": [],
            "unmatched_pred": list(range(n_pred)),
            "n_gt": 0,
            "n_pred": n_pred,
        }

    if n_pred == 0:
        return {
            "matches": [],
            "unmatched_gt": list(range(n_gt)),
            "unmatched_pred": [],
            "n_gt": n_gt,
            "n_pred": 0,
        }

    # IoU cost matrix
    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float32)
    for g_idx in range(n_gt):
        for p_idx in range(n_pred):
            iou_mat[g_idx, p_idx] = box_iou(gt_boxes[g_idx], pred_boxes[p_idx])

    row_ind, col_ind = linear_sum_assignment(-iou_mat)

    matches = []
    matched_gt = set()
    matched_pred = set()

    for r, c in zip(row_ind, col_ind):
        iou = float(iou_mat[r, c])
        if iou >= iou_thresh:
            matches.append({
                "gt_idx": int(r),
                "pred_idx": int(c),
                "gt_fdi": gt_fdis[r],
                "pred_fdi": pred_fdis[c],
                "conf": float(pred_confs[c]),
                "iou": iou,
                "correct": (gt_fdis[r] == pred_fdis[c]),
            })
            matched_gt.add(int(r))
            matched_pred.add(int(c))

    unmatched_gt = [i for i in range(n_gt) if i not in matched_gt]
    unmatched_pred = [i for i in range(n_pred) if i not in matched_pred]

    return {
        "matches": matches,
        "unmatched_gt": unmatched_gt,
        "unmatched_pred": unmatched_pred,
        "n_gt": n_gt,
        "n_pred": n_pred,
    }


def apply_postprocessing(
    boxes: np.ndarray,
    fdis: list[int],
    scores: list[float],
    conf_thresh: float = 0.15,
) -> tuple[np.ndarray, list[int], list[float]]:
    """Clinical box-level post-processing: deduplication + midline swap check."""
    if len(boxes) == 0:
        return boxes, fdis, scores

    # 1. Filter by confidence
    keep = [i for i, s in enumerate(scores) if s >= conf_thresh]
    if not keep:
        return np.zeros((0, 4), dtype=np.float32), [], []

    boxes = boxes[keep].copy()
    scores = [scores[i] for i in keep]
    fdis = [fdis[i] for i in keep]

    # 2. Retain highest confidence per FDI
    seen: dict[int, int] = {}
    dedup_keep: list[int] = []
    for idx in np.argsort(-np.array(scores)):
        fdi = fdis[int(idx)]
        if fdi not in seen:
            seen[fdi] = int(idx)
            dedup_keep.append(int(idx))

    dedup_keep.sort()
    boxes = boxes[dedup_keep]
    scores = [scores[i] for i in dedup_keep]
    fdis = [fdis[i] for i in dedup_keep]

    # 3. Bilateral midline swap check (41 <-> 31)
    i_41 = next((i for i, f in enumerate(fdis) if f == 41), None)
    i_31 = next((i for i, f in enumerate(fdis) if f == 31), None)
    if i_41 is not None and i_31 is not None:
        x_41 = (boxes[i_41, 0] + boxes[i_41, 2]) * 0.5
        x_31 = (boxes[i_31, 0] + boxes[i_31, 2]) * 0.5
        if x_41 > x_31:
            fdis[i_41], fdis[i_31] = 31, 41

    return boxes, fdis, scores


def filter_teeth_by_arch_polynomial(
    boxes: np.ndarray,
    fdis: list[int],
    scores: list[float],
    max_dist_ratio: float = 0.85,
    min_teeth_to_fit: int = 5,
) -> tuple[np.ndarray, list[int], list[float], list[dict[str, Any]]]:
    """Fit a 2nd degree parabolic arch curve and remove teeth that fall off the dental arch."""
    if len(boxes) < min_teeth_to_fit:
        return boxes, fdis, scores, []

    centers = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
    diagonals = np.sqrt((boxes[:, 2] - boxes[:, 0])**2 + (boxes[:, 3] - boxes[:, 1])**2)
    median_diag = float(np.median(diagonals)) if len(diagonals) > 0 else 50.0
    max_allowed_dist = max_dist_ratio * median_diag

    # Pass 1: Initial least-squares parabola fit
    try:
        poly = np.polyfit(centers[:, 0], centers[:, 1], 2)
        p = np.poly1d(poly)
    except Exception:
        return boxes, fdis, scores, []

    # Pass 2: Outlier rejection to prevent severe off-arch phantoms from distorting parabola fit
    coarse_res = np.abs(centers[:, 1] - p(centers[:, 0]))
    inlier_mask = coarse_res < 2.0 * median_diag
    if inlier_mask.sum() >= 4 and inlier_mask.sum() < len(centers):
        try:
            poly = np.polyfit(centers[inlier_mask, 0], centers[inlier_mask, 1], 2)
            p = np.poly1d(poly)
        except Exception:
            pass

    # Sample fitted curve densely
    min_x, max_x = np.min(centers[:, 0]) - 60, np.max(centers[:, 0]) + 60
    xs = np.linspace(min_x, max_x, 1000)
    ys = p(xs)
    curve_pts = np.column_stack([xs, ys])

    # Orthogonal Euclidean distance to the arch curve
    keep_indices = []
    removed_info = []
    for i, (c, fdi, sc) in enumerate(zip(centers, fdis, scores)):
        dist = float(np.min(np.linalg.norm(curve_pts - c, axis=1)))
        if dist <= max_allowed_dist:
            keep_indices.append(i)
        else:
            removed_info.append({
                "idx": i,
                "fdi": fdi,
                "score": float(sc),
                "dist": dist,
                "threshold": max_allowed_dist,
            })

    if not keep_indices:
        return boxes, fdis, scores, []

    filtered_boxes = boxes[keep_indices]
    filtered_fdis = [fdis[i] for i in keep_indices]
    filtered_scores = [scores[i] for i in keep_indices]
    return filtered_boxes, filtered_fdis, filtered_scores, removed_info


def detect_cascading_shifts(
    matches: list[dict[str, Any]],
    unmatched_gt_fdis: list[int],
) -> tuple[bool, list[str]]:
    """Detect if >=2 consecutive teeth in a quadrant are shifted by +/-1 FDI."""
    cascades = []
    gt_to_pred = {m["gt_fdi"]: m["pred_fdi"] for m in matches}

    for quad_name, quad_fdis in [("Q4", Q4_FDIS), ("Q3", Q3_FDIS)]:
        for i in range(len(quad_fdis) - 1):
            t1, t2 = quad_fdis[i], quad_fdis[i+1]
            if t1 in gt_to_pred and t2 in gt_to_pred:
                p1, p2 = gt_to_pred[t1], gt_to_pred[t2]
                shift1 = p1 - t1
                shift2 = p2 - t2
                if shift1 != 0 and shift1 == shift2 and abs(shift1) == 1:
                    cascades.append(f"{quad_name}: {t1}->{p1} & {t2}->{p2} (shift {shift1:+d})")
                if i < len(quad_fdis) - 2:
                    t3 = quad_fdis[i+2]
                    if t3 in gt_to_pred:
                        p3 = gt_to_pred[t3]
                        shift3 = p3 - t3
                        if shift1 != 0 and shift1 == shift2 == shift3 and abs(shift1) == 1:
                            cascades.append(f"{quad_name} (3-tooth): {t1}->{p1}, {t2}->{p2}, {t3}->{p3}")

    return (len(cascades) > 0), cascades


def load_gt_annotations(label_path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, list[int]]:
    """Load normalized YOLO txt annotations and convert to pixel [x1, y1, x2, y2] boxes."""
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), []

    boxes = []
    fdis = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                c_idx = int(parts[0])
                xc = float(parts[1]) * img_w
                yc = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h

                x1 = max(0.0, xc - w / 2.0)
                y1 = max(0.0, yc - h / 2.0)
                x2 = min(float(img_w), xc + w / 2.0)
                y2 = min(float(img_h), yc + h / 2.0)

                boxes.append([x1, y1, x2, y2])
                fdis.append(CLASS_TO_FDI[c_idx])

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), []

    return np.array(boxes, dtype=np.float32), fdis


def render_diagnostic_card(
    image_path: Path,
    gt_boxes: np.ndarray,
    gt_fdis: list[int],
    pred_boxes: np.ndarray,
    pred_fdis: list[int],
    pred_confs: list[float],
    match_res: dict[str, Any],
    cascades: list[str],
    missing_wisdom: list[int],
    missing_intermediate: list[int],
    save_path: Path,
    mode_tag: str = "RAW",
    removed_off_arch: list[dict[str, Any]] | None = None,
):
    """Render side-by-side Ground Truth vs YOLO Prediction with detailed clinical error tags."""
    orig_bgr = cv2.imread(str(image_path))
    if orig_bgr is None:
        return

    h, w = orig_bgr.shape[:2]
    banner_h = 100
    canvas_w = w * 2
    canvas_h = h + banner_h

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:banner_h, :] = (25, 25, 28)

    gt_panel = orig_bgr.copy()
    pred_panel = orig_bgr.copy()

    # Draw Ground Truth on Left Panel
    for b, fdi in zip(gt_boxes, gt_fdis):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(gt_panel, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            gt_panel, f"GT:{fdi}", (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA
        )

    matched_pred_indices = {m["pred_idx"]: m for m in match_res["matches"]}

    # Draw Predictions on Right Panel
    for p_idx, (b, fdi, conf) in enumerate(zip(pred_boxes, pred_fdis, pred_confs)):
        x1, y1, x2, y2 = map(int, b)
        if p_idx in matched_pred_indices:
            m = matched_pred_indices[p_idx]
            if m["correct"]:
                color = (0, 220, 0)
                label = f"{fdi} ({conf:.2f})"
            else:
                color = (0, 0, 255)
                label = f"PRED:{fdi} [GT:{m['gt_fdi']}] {conf:.2f}"
                cv2.rectangle(pred_panel, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 0, 255), 3)
        else:
            color = (255, 255, 0)  # Cyan
            label = f"PHANTOM:{fdi} ({conf:.2f})"

        cv2.rectangle(pred_panel, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            pred_panel, label, (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )

    # Highlight Missed Ground Truth (Orange dashed)
    for g_idx in match_res["unmatched_gt"]:
        b = gt_boxes[g_idx]
        fdi = gt_fdis[g_idx]
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(pred_panel, (x1, y1), (x2, y2), (0, 140, 255), 2, cv2.LINE_4)
        cv2.putText(
            pred_panel, f"MISSED GT:{fdi}", (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2, cv2.LINE_AA
        )

    canvas[banner_h:, :w] = gt_panel
    canvas[banner_h:, w:] = pred_panel

    cv2.putText(canvas, "GROUND TRUTH ARCH", (20, banner_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(canvas, f"YOLO PREDICTION [{mode_tag}]", (w + 20, banner_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)

    fn_count = len(match_res["unmatched_gt"])
    mislabels = [m for m in match_res["matches"] if not m["correct"]]
    mislabel_count = len(mislabels)
    fp_count = len(match_res["unmatched_pred"])

    pat_id = image_path.stem
    rem_txt = f" | Arch Pruned: {len(removed_off_arch)}" if removed_off_arch else ""
    line1 = f"Case: {pat_id} | GT Teeth: {len(gt_boxes)} | Mode: {mode_tag}{rem_txt}"
    
    missing_str = []
    if missing_wisdom:
        missing_str.append(f"Wisdom Absent: {missing_wisdom}")
    if missing_intermediate:
        missing_str.append(f"Intermediate Missing: {missing_intermediate}")
    if not missing_str:
        missing_str.append("Full Dentition (16 teeth)")
    line2 = f"Dentition: {'; '.join(missing_str)}"

    cascade_txt = "CASCADE: YES -> " + ", ".join(cascades) if cascades else "CASCADE: NO"
    line3 = f"Errors: FN(Undetected)={fn_count} | Mislabel={mislabel_count} | FP(Phantom)={fp_count} | {cascade_txt}"

    cv2.putText(canvas, line1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(canvas, line2, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
    
    err_color = (80, 80, 255) if cascades else (80, 220, 255)
    cv2.putText(canvas, line3, (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.65, err_color, 2)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), canvas)


def run_diagnosis(
    weights_path: str,
    data_dir: str,
    output_dir: str,
    conf_thresh: float = 0.15,
    imgsz: int = 1024,
    device: str = "0",
) -> dict[str, Any]:
    """Execute 3-way comparative evaluation across the 100 hold-out test images."""
    data_path = Path(data_dir)
    img_dir = data_path / "images" / "test"
    lbl_dir = data_path / "labels" / "test"

    out_path = Path(output_dir)
    raw_failures_dir = out_path / "raw_failures"
    pp_failures_dir = out_path / "postprocessed_failures"
    arch_failures_dir = out_path / "arch_poly_failures"
    raw_failures_dir.mkdir(parents=True, exist_ok=True)
    pp_failures_dir.mkdir(parents=True, exist_ok=True)
    arch_failures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[+] Loading Lower YOLO model from {weights_path}...")
    model = YOLO(weights_path)

    image_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    total_cases = len(image_files)
    print(f"[+] Found {total_cases} test cases in {img_dir}")

    summary = {
        "total_test_cases": total_cases,
        "conf_threshold": conf_thresh,
        "raw_yolo": {
            "total_gt_teeth": 0, "total_pred_teeth": 0, "true_positives_fdi": 0,
            "detected_teeth": 0, "undetected_teeth": 0, "mislabeled_teeth": 0,
            "phantom_teeth": 0, "cascading_cases": 0, "failed_cases_count": 0,
            "undetected_by_fdi": {c: 0 for c in LOWER_CLASSES},
            "mislabeled_by_fdi": {c: 0 for c in LOWER_CLASSES},
            "confusion_pairs": {},
        },
        "postproc_yolo": {
            "total_gt_teeth": 0, "total_pred_teeth": 0, "true_positives_fdi": 0,
            "detected_teeth": 0, "undetected_teeth": 0, "mislabeled_teeth": 0,
            "phantom_teeth": 0, "cascading_cases": 0, "failed_cases_count": 0,
            "undetected_by_fdi": {c: 0 for c in LOWER_CLASSES},
            "mislabeled_by_fdi": {c: 0 for c in LOWER_CLASSES},
            "confusion_pairs": {},
        },
        "arch_poly_yolo": {
            "total_gt_teeth": 0, "total_pred_teeth": 0, "true_positives_fdi": 0,
            "detected_teeth": 0, "undetected_teeth": 0, "mislabeled_teeth": 0,
            "phantom_teeth": 0, "cascading_cases": 0, "failed_cases_count": 0,
            "total_off_arch_removed": 0,
            "cases_with_off_arch_removed": 0,
            "undetected_by_fdi": {c: 0 for c in LOWER_CLASSES},
            "mislabeled_by_fdi": {c: 0 for c in LOWER_CLASSES},
            "confusion_pairs": {},
        },
        "missing_teeth_analysis": {
            "cases_full_dentition_16": 0,
            "cases_missing_wisdom_only": 0,
            "cases_missing_intermediate": 0,
            "cases_missing_both": 0,
        }
    }

    ALL_LOWER_FDI = set(CLASS_TO_FDI.values())

    for idx, img_p in enumerate(image_files):
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        img_temp = cv2.imread(str(img_p))
        if img_temp is None:
            continue
        h, w = img_temp.shape[:2]

        gt_boxes, gt_fdis = load_gt_annotations(lbl_p, w, h)
        gt_fdi_set = set(gt_fdis)

        missing_all = ALL_LOWER_FDI - gt_fdi_set
        missing_wisdom = [f for f in [38, 48] if f in missing_all]
        missing_intermediate = [f for f in sorted(missing_all) if f not in (38, 48)]

        if len(missing_all) == 0:
            summary["missing_teeth_analysis"]["cases_full_dentition_16"] += 1
        elif len(missing_wisdom) > 0 and len(missing_intermediate) == 0:
            summary["missing_teeth_analysis"]["cases_missing_wisdom_only"] += 1
        elif len(missing_intermediate) > 0 and len(missing_wisdom) == 0:
            summary["missing_teeth_analysis"]["cases_missing_intermediate"] += 1
        else:
            summary["missing_teeth_analysis"]["cases_missing_both"] += 1

        # YOLO Inference
        pred_res = model.predict(
            str(img_p), imgsz=imgsz, conf=conf_thresh, iou=0.70, device=device, half=True, verbose=False
        )[0]

        raw_boxes = []
        raw_fdis = []
        raw_confs = []
        if pred_res.boxes is not None and len(pred_res.boxes) > 0:
            b_xyxy = pred_res.boxes.xyxy.cpu().numpy()
            c_cls = pred_res.boxes.cls.cpu().numpy().astype(int)
            c_conf = pred_res.boxes.conf.cpu().numpy()
            for b, c, score in zip(b_xyxy, c_cls, c_conf):
                raw_boxes.append(b)
                raw_fdis.append(CLASS_TO_FDI[c])
                raw_confs.append(float(score))

        raw_boxes = np.array(raw_boxes, dtype=np.float32) if raw_boxes else np.zeros((0, 4), dtype=np.float32)

        # 1. RAW YOLO EVALUATION
        match_raw = match_boxes_hungarian(gt_boxes, gt_fdis, raw_boxes, raw_fdis, raw_confs, iou_thresh=0.50)
        has_cascade_raw, cascades_raw = detect_cascading_shifts(match_raw["matches"], [gt_fdis[i] for i in match_raw["unmatched_gt"]])

        raw_fn = len(match_raw["unmatched_gt"])
        raw_mislabels = [m for m in match_raw["matches"] if not m["correct"]]
        raw_mislabel_cnt = len(raw_mislabels)
        raw_fp = len(match_raw["unmatched_pred"])
        raw_tp_fdi = sum(1 for m in match_raw["matches"] if m["correct"])

        s_raw = summary["raw_yolo"]
        s_raw["total_gt_teeth"] += len(gt_boxes)
        s_raw["total_pred_teeth"] += len(raw_boxes)
        s_raw["true_positives_fdi"] += raw_tp_fdi
        s_raw["detected_teeth"] += len(match_raw["matches"])
        s_raw["undetected_teeth"] += raw_fn
        s_raw["mislabeled_teeth"] += raw_mislabel_cnt
        s_raw["phantom_teeth"] += raw_fp

        for g_idx in match_raw["unmatched_gt"]:
            s_raw["undetected_by_fdi"][str(gt_fdis[g_idx])] += 1
        for m in raw_mislabels:
            gt_f, pr_f = str(m["gt_fdi"]), str(m["pred_fdi"])
            s_raw["mislabeled_by_fdi"][gt_f] += 1
            pair = f"{gt_f}->{pr_f}"
            s_raw["confusion_pairs"][pair] = s_raw["confusion_pairs"].get(pair, 0) + 1

        if has_cascade_raw:
            s_raw["cascading_cases"] += 1
        if raw_fn > 0 or raw_mislabel_cnt > 0 or raw_fp > 0:
            s_raw["failed_cases_count"] += 1

        # 2. STANDARD POST-PROCESSED YOLO
        pp_boxes, pp_fdis, pp_confs = apply_postprocessing(raw_boxes, raw_fdis, raw_confs, conf_thresh=conf_thresh)
        match_pp = match_boxes_hungarian(gt_boxes, gt_fdis, pp_boxes, pp_fdis, pp_confs, iou_thresh=0.50)
        has_cascade_pp, cascades_pp = detect_cascading_shifts(match_pp["matches"], [gt_fdis[i] for i in match_pp["unmatched_gt"]])

        pp_fn = len(match_pp["unmatched_gt"])
        pp_mislabels = [m for m in match_pp["matches"] if not m["correct"]]
        pp_mislabel_cnt = len(pp_mislabels)
        pp_fp = len(match_pp["unmatched_pred"])
        pp_tp_fdi = sum(1 for m in match_pp["matches"] if m["correct"])

        s_pp = summary["postproc_yolo"]
        s_pp["total_gt_teeth"] += len(gt_boxes)
        s_pp["total_pred_teeth"] += len(pp_boxes)
        s_pp["true_positives_fdi"] += pp_tp_fdi
        s_pp["detected_teeth"] += len(match_pp["matches"])
        s_pp["undetected_teeth"] += pp_fn
        s_pp["mislabeled_teeth"] += pp_mislabel_cnt
        s_pp["phantom_teeth"] += pp_fp

        for g_idx in match_pp["unmatched_gt"]:
            s_pp["undetected_by_fdi"][str(gt_fdis[g_idx])] += 1
        for m in pp_mislabels:
            gt_f, pr_f = str(m["gt_fdi"]), str(m["pred_fdi"])
            s_pp["mislabeled_by_fdi"][gt_f] += 1
            pair = f"{gt_f}->{pr_f}"
            s_pp["confusion_pairs"][pair] = s_pp["confusion_pairs"].get(pair, 0) + 1

        if has_cascade_pp:
            s_pp["cascading_cases"] += 1
        if pp_fn > 0 or pp_mislabel_cnt > 0 or pp_fp > 0:
            s_pp["failed_cases_count"] += 1

        # 3. ARCH-FILTERED YOLO (Standard Post-Processing + Parabolic Arch Inlier Filter)
        arch_boxes, arch_fdis, arch_confs, removed_off_arch = filter_teeth_by_arch_polynomial(
            pp_boxes, pp_fdis, pp_confs, max_dist_ratio=0.85
        )
        match_arch = match_boxes_hungarian(gt_boxes, gt_fdis, arch_boxes, arch_fdis, arch_confs, iou_thresh=0.50)
        has_cascade_arch, cascades_arch = detect_cascading_shifts(match_arch["matches"], [gt_fdis[i] for i in match_arch["unmatched_gt"]])

        arch_fn = len(match_arch["unmatched_gt"])
        arch_mislabels = [m for m in match_arch["matches"] if not m["correct"]]
        arch_mislabel_cnt = len(arch_mislabels)
        arch_fp = len(match_arch["unmatched_pred"])
        arch_tp_fdi = sum(1 for m in match_arch["matches"] if m["correct"])

        s_arch = summary["arch_poly_yolo"]
        s_arch["total_gt_teeth"] += len(gt_boxes)
        s_arch["total_pred_teeth"] += len(arch_boxes)
        s_arch["true_positives_fdi"] += arch_tp_fdi
        s_arch["detected_teeth"] += len(match_arch["matches"])
        s_arch["undetected_teeth"] += arch_fn
        s_arch["mislabeled_teeth"] += arch_mislabel_cnt
        s_arch["phantom_teeth"] += arch_fp
        s_arch["total_off_arch_removed"] += len(removed_off_arch)
        if len(removed_off_arch) > 0:
            s_arch["cases_with_off_arch_removed"] += 1

        for g_idx in match_arch["unmatched_gt"]:
            s_arch["undetected_by_fdi"][str(gt_fdis[g_idx])] += 1
        for m in arch_mislabels:
            gt_f, pr_f = str(m["gt_fdi"]), str(m["pred_fdi"])
            s_arch["mislabeled_by_fdi"][gt_f] += 1
            pair = f"{gt_f}->{pr_f}"
            s_arch["confusion_pairs"][pair] = s_arch["confusion_pairs"].get(pair, 0) + 1

        if has_cascade_arch:
            s_arch["cascading_cases"] += 1
        arch_is_failed = (arch_fn > 0 or arch_mislabel_cnt > 0 or arch_fp > 0)
        if arch_is_failed:
            s_arch["failed_cases_count"] += 1
            save_name = arch_failures_dir / f"{img_p.stem}_arch_fail.jpg"
            render_diagnostic_card(
                img_p, gt_boxes, gt_fdis, arch_boxes, arch_fdis, arch_confs,
                match_arch, cascades_arch, missing_wisdom, missing_intermediate,
                save_name, mode_tag="ARCH-POLY-FILTERED", removed_off_arch=removed_off_arch
            )

        if (idx + 1) % 20 == 0 or (idx + 1) == total_cases:
            print(f"[{idx+1:3d}/{total_cases}] Evaluated {img_p.name} (Arch-Filtered Failures: {s_arch['failed_cases_count']})")

    for k in ["raw_yolo", "postproc_yolo", "arch_poly_yolo"]:
        m = summary[k]
        tot_gt = m["total_gt_teeth"]
        tot_err = m["undetected_teeth"] + m["mislabeled_teeth"] + m["phantom_teeth"]
        m["fdi_accuracy_rate"] = float(m["true_positives_fdi"] / tot_gt) if tot_gt > 0 else 0.0
        m["geometric_detection_rate"] = float(m["detected_teeth"] / tot_gt) if tot_gt > 0 else 0.0
        m["fn_pct_of_all_errors"] = float(m["undetected_teeth"] / tot_err * 100.0) if tot_err > 0 else 0.0
        m["mislabel_pct_of_all_errors"] = float(m["mislabeled_teeth"] / tot_err * 100.0) if tot_err > 0 else 0.0
        m["fp_pct_of_all_errors"] = float(m["phantom_teeth"] / tot_err * 100.0) if tot_err > 0 else 0.0
        m["failed_cases_percentage"] = float(m["failed_cases_count"] / total_cases * 100.0) if total_cases > 0 else 0.0
        m["cascading_case_percentage"] = float(m["cascading_cases"] / total_cases * 100.0) if total_cases > 0 else 0.0

    return summary


def main():
    parser = argparse.ArgumentParser(description="Lower Arch YOLO Diagnostic Evaluation with Arch Polynomial Filter")
    parser.add_argument("--weights", type=str, default="weights/yolo_views/lower/best.pt")
    parser.add_argument("--data-dir", type=str, default="/scratch/alexgp008/yolo_views/lower")
    parser.add_argument("--output-dir", type=str, default="scratch/lower_yolo_failures")
    parser.add_argument("--report-json", type=str, default="runs/lower_yolo_diagnosis.json")
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    results = run_diagnosis(
        weights_path=args.weights,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        conf_thresh=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )

    report_p = Path(args.report_json)
    report_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[+] Full diagnostic report saved to {report_p}")

    raw = results["raw_yolo"]
    pp = results["postproc_yolo"]
    arch = results["arch_poly_yolo"]

    print("\n" + "="*95)
    print("      LOWER ARCH YOLO POST-PROCESSING COMPARISON: RAW vs STANDARD vs ARCH-POLYNOMIAL")
    print("="*95)
    print(f"Total Test Patients:             {results['total_test_cases']}")
    print(f"Total Ground Truth Teeth:        {raw['total_gt_teeth']}")
    print(f"Operating Threshold (conf):      {results['conf_threshold']}")
    print("-"*95)
    print(f"{'METRIC':<32} | {'RAW YOLO':<16} | {'STANDARD POSTPROC':<18} | {'ARCH-POLY FILTER':<18}")
    print("-"*95)
    print(f"{'FDI-Accurate Teeth (TP)':<32} | {raw['true_positives_fdi']:<16} | {pp['true_positives_fdi']:<18} | {arch['true_positives_fdi']:<18}")
    print(f"{'FDI Accuracy (%)':<32} | {raw['fdi_accuracy_rate']*100:.2f}%{'':<10} | {pp['fdi_accuracy_rate']*100:.2f}%{'':<12} | {arch['fdi_accuracy_rate']*100:.2f}%")
    print(f"{'Detection Recall (%)':<32} | {raw['geometric_detection_rate']*100:.2f}%{'':<10} | {pp['geometric_detection_rate']*100:.2f}%{'':<12} | {arch['geometric_detection_rate']*100:.2f}%")
    print(f"{'Undetected Teeth (FN)':<32} | {raw['undetected_teeth']:<16} | {pp['undetected_teeth']:<18} | {arch['undetected_teeth']:<18}")
    print(f"{'Mislabeled FDI (Class Err)':<32} | {raw['mislabeled_teeth']:<16} | {pp['mislabeled_teeth']:<18} | {arch['mislabeled_teeth']:<18}")
    print(f"{'Phantom Teeth (False Pos)':<32} | {raw['phantom_teeth']:<16} | {pp['phantom_teeth']:<18} | {arch['phantom_teeth']:<18}")
    print(f"{'Failed Cases (>=1 error)':<32} | {raw['failed_cases_count']}/100 ({raw['failed_cases_percentage']:.1f}%){'':<2} | {pp['failed_cases_count']}/100 ({pp['failed_cases_percentage']:.1f}%){'':<4} | {arch['failed_cases_count']}/100 ({arch['failed_cases_percentage']:.1f}%)")
    print(f"{'Cascading Index Shift Cases':<32} | {raw['cascading_cases']}/100 ({raw['cascading_case_percentage']:.1f}%){'':<2} | {pp['cascading_cases']}/100 ({pp['cascading_case_percentage']:.1f}%){'':<4} | {arch['cascading_cases']}/100 ({arch['cascading_case_percentage']:.1f}%)")
    print("-"*95)
    print(f"[+] Off-Arch Phantoms Removed by Polynomial Filter: {arch['total_off_arch_removed']} teeth across {arch['cases_with_off_arch_removed']} patient cases.")
    print("="*95 + "\n")


if __name__ == "__main__":
    main()

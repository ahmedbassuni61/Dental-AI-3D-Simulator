#!/usr/bin/env python3
"""
Calculate Class-Agnostic Binary Caries Detection Accuracy (Merging 'd' and 'D').

Evaluates:
1. Lesion-Level Binary COCO Benchmark (mAP@50, mAP@50-95, Recall)
2. Lesion-Level Clinical Metrics (Precision, Recall, F1-Score across thresholds)
3. Image-Level Patient Screening Accuracy (Sensitivity, Specificity, Accuracy)
"""

import argparse
import copy
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate class-agnostic caries accuracy (d vs D merged)")
    parser.add_argument(
        "--results-pkl",
        type=str,
        default="/kaggle/working/work_dirs/dinov3b_caries_zenodo/test_results.pkl",
        help="Path to dumped test_results.pkl",
    )
    parser.add_argument(
        "--ann-file",
        type=str,
        default=None,
        help="Path to clean sanitized annotations JSON",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="/kaggle/working/work_dirs/dinov3b_caries_zenodo",
        help="Working directory",
    )
    return parser.parse_args()


def format_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format headers and rows into clean GitHub markdown table without external dependencies."""
    col_widths = [len(h) for h in headers]
    for r in rows:
        for idx, val in enumerate(r):
            col_widths[idx] = max(col_widths[idx], len(str(val)))

    header_line = "| " + " | ".join(f"{h:<{w}}" for h, w in zip(headers, col_widths)) + " |"
    sep_line = "| " + " | ".join("-" * w for w in col_widths) + " |"
    row_lines = [
        "| " + " | ".join(f"{str(v):<{w}}" for v, w in zip(r, col_widths)) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line] + row_lines)


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute IoU between two sets of boxes [N, 4] and [M, 4] in xyxy format."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    w = np.maximum(0.0, x2 - x1)
    h = np.maximum(0.0, y2 - y1)
    inter = w * h

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter

    return inter / np.maximum(union, 1e-6)


def extract_preds(res):
    """Extract bboxes, scores, labels, and img_id from a result item."""
    if hasattr(res, "pred_instances"):
        pi = res.pred_instances
        bboxes = pi.bboxes.cpu().numpy() if hasattr(pi.bboxes, "cpu") else np.array(pi.bboxes)
        scores = pi.scores.cpu().numpy() if hasattr(pi.scores, "cpu") else np.array(pi.scores)
        labels = pi.labels.cpu().numpy() if hasattr(pi.labels, "cpu") else np.array(pi.labels)
    elif isinstance(res, dict) and "pred_instances" in res:
        pi = res["pred_instances"]
        bboxes = np.array(pi.get("bboxes", []))
        scores = np.array(pi.get("scores", []))
        labels = np.array(pi.get("labels", []))
    else:
        bboxes, scores, labels = np.zeros((0, 4)), np.zeros(0), np.zeros(0)

    img_id = getattr(res, "img_id", None)
    if img_id is None and hasattr(res, "metainfo"):
        img_id = res.metainfo.get("img_id")
    if img_id is None and isinstance(res, dict):
        img_id = res.get("img_id") or res.get("metainfo", {}).get("img_id")

    return img_id, bboxes, scores, labels


def main():
    args = parse_args()
    results_pkl = Path(args.results_pkl)

    # 1. Resolve Annotation File
    ann_file = None
    if args.ann_file and Path(args.ann_file).exists():
        ann_file = Path(args.ann_file)
    else:
        candidates = [
            Path("/kaggle/working/caries_coco/valid_clean.json"),
            Path("/kaggle/working/caries_coco/test_clean.json"),
            Path("/kaggle/working/caries_coco/valid.json"),
            Path("/kaggle/working/caries_coco/test.json"),
            Path("data/caries_coco/valid.json"),
        ]
        for c in candidates:
            if c.exists():
                ann_file = c
                break

    if not ann_file or not ann_file.exists():
        raise FileNotFoundError("Could not locate ground truth annotation JSON.")

    if not results_pkl.exists():
        raise FileNotFoundError(f"Could not locate test_results.pkl at {results_pkl}")

    print("=" * 80)
    print("🦷 BINARY CARIES DETECTION ACCURACY (CLASS-AGNOSTIC: 'd' + 'D' MERGED)")
    print(f"   • Results: {results_pkl}")
    print(f"   • Annotations: {ann_file}")
    print("=" * 80)

    # 2. Load and Build Binary Ground Truth COCO
    with open(ann_file, "r", encoding="utf-8") as f:
        raw_gt = json.load(f)

    binary_gt = copy.deepcopy(raw_gt)
    binary_gt["categories"] = [{"id": 1, "name": "caries", "supercategory": "none"}]
    for ann in binary_gt["annotations"]:
        ann["category_id"] = 1  # merge all decay into single class 'caries'
        if "ignore" in ann:
            ann["ignore"] = int(ann["ignore"])
        if "iscrowd" in ann:
            ann["iscrowd"] = int(ann["iscrowd"])

    coco_gt = COCO()
    coco_gt.dataset = binary_gt
    coco_gt.createIndex()

    # 3. Load Predictions from PKL
    with open(results_pkl, "rb") as f:
        pred_results = pickle.load(f)

    dt_anns = []
    preds_by_img: dict[int, dict[str, np.ndarray]] = {}
    img_ids_in_gt = list(coco_gt.imgs.keys())

    for idx, res in enumerate(pred_results):
        img_id, bboxes, scores, labels = extract_preds(res)
        if img_id is None:
            img_id = img_ids_in_gt[idx] if idx < len(img_ids_in_gt) else idx

        img_id = int(img_id)
        preds_by_img[img_id] = {"bboxes": bboxes, "scores": scores, "labels": labels}

        for box, score in zip(bboxes, scores):
            x1, y1, x2, y2 = [float(v) for v in box]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            dt_anns.append({
                "image_id": img_id,
                "category_id": 1,
                "bbox": [x1, y1, w, h],
                "score": float(score),
            })

    # 4. Run Binary COCOeval (Class-Agnostic mAP@50 and mAP@50-95)
    coco_dt = coco_gt.loadRes(dt_anns)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.catIds = [1]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    bin_map = float(coco_eval.stats[0])
    bin_map50 = float(coco_eval.stats[1])
    bin_map75 = float(coco_eval.stats[2])
    bin_mar = float(coco_eval.stats[8])

    # 5. Compute Lesion-Level Threshold Sweep (Precision, Recall, F1 @ IoU >= 0.50)
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    thresh_headers = [
        "Confidence Thr",
        "TP",
        "FP",
        "FN",
        "Precision",
        "Recall (Sens)",
        "F1-Score",
    ]
    thresh_rows = []

    for thr in thresholds:
        tp_total = 0
        fp_total = 0
        fn_total = 0

        for img_id in img_ids_in_gt:
            gt_ann_ids = coco_gt.getAnnIds(imgIds=img_id, iscrowd=False)
            img_gts = coco_gt.loadAnns(gt_ann_ids)
            gt_boxes_xyxy = []
            for g in img_gts:
                gx, gy, gw, gh = g["bbox"]
                gt_boxes_xyxy.append([gx, gy, gx + gw, gy + gh])
            gt_boxes = np.array(gt_boxes_xyxy, dtype=np.float32).reshape(-1, 4)

            pred_data = preds_by_img.get(img_id, {"bboxes": np.zeros((0, 4)), "scores": np.zeros(0)})
            keep = pred_data["scores"] >= thr
            pred_boxes = pred_data["bboxes"][keep]

            if len(gt_boxes) == 0:
                fp_total += len(pred_boxes)
                continue
            if len(pred_boxes) == 0:
                fn_total += len(gt_boxes)
                continue

            ious = box_iou(pred_boxes, gt_boxes)
            matched_gt = set()

            sub_scores = pred_data["scores"][keep]
            sort_order = np.argsort(-sub_scores)

            for p_idx in sort_order:
                best_gt = -1
                best_iou = 0.50
                for g_idx in range(len(gt_boxes)):
                    if g_idx in matched_gt:
                        continue
                    if ious[p_idx, g_idx] >= best_iou:
                        best_iou = ious[p_idx, g_idx]
                        best_gt = g_idx

                if best_gt >= 0:
                    matched_gt.add(best_gt)
                    tp_total += 1
                else:
                    fp_total += 1

            fn_total += (len(gt_boxes) - len(matched_gt))

        p = tp_total / max(1, tp_total + fp_total)
        r = tp_total / max(1, tp_total + fn_total)
        f1 = (2 * p * r) / max(1e-6, p + r)

        thresh_rows.append([
            f"{thr:.2f}",
            str(tp_total),
            str(fp_total),
            str(fn_total),
            f"{p:.1%}",
            f"{r:.1%}",
            f"{f1:.3f} ({f1*100:.1f}%)",
        ])

    table_markdown = format_markdown_table(thresh_headers, thresh_rows)

    # 6. Compute Image-Level Patient Screening Accuracy (Has Caries vs. Healthy)
    conf_screen = 0.25
    img_tp, img_tn, img_fp, img_fn = 0, 0, 0, 0

    for img_id in img_ids_in_gt:
        gt_count = len(coco_gt.getAnnIds(imgIds=img_id, iscrowd=False))
        pred_data = preds_by_img.get(img_id, {"bboxes": np.zeros((0, 4)), "scores": np.zeros(0)})
        has_pred = np.any(pred_data["scores"] >= conf_screen)
        has_gt = gt_count > 0

        if has_gt and has_pred:
            img_tp += 1
        elif not has_gt and not has_pred:
            img_tn += 1
        elif not has_gt and has_pred:
            img_fp += 1
        elif has_gt and not has_pred:
            img_fn += 1

    total_imgs = len(img_ids_in_gt)
    img_sens = img_tp / max(1, img_tp + img_fn)
    img_spec = img_tn / max(1, img_tn + img_fp)
    img_acc = (img_tp + img_tn) / max(1, total_imgs)
    bal_acc = (img_sens + img_spec) / 2.0

    # 7. Print Clinical Benchmark Summary
    summary_lines = [
        "# 🦷 Clinical Diagnostic Accuracy: Caries Detection at All ('d' + 'D' Merged)\n",
        "Evaluates the model's ability to detect active dental caries lesions regardless of whether",
        "the tooth is pediatric (`d`) or permanent (`D`).\n",
        "## 1. Class-Agnostic Bounding-Box Detection Metrics\n",
        "| Metric | Score | Clinical Meaning |",
        "| :--- | :---: | :--- |",
        f"| **Binary Caries mAP@50** | **{bin_map50:.4f}** ({bin_map50*100:.1f}%) | Detection rate at standard IoU=0.50 threshold |",
        f"| **Binary Caries mAP@50-95** | **{bin_map:.4f}** ({bin_map*100:.1f}%) | Primary strict COCO benchmark across all IoUs |",
        f"| **Binary Caries mAP@75** | **{bin_map75:.4f}** ({bin_map75*100:.1f}%) | High-precision boundary alignment |",
        f"| **Maximum Cavity Recall** | **{bin_mar:.4f}** ({bin_mar*100:.1f}%) | Upper sensitivity bound for lesion detection |\n",
        "## 2. Lesion-Level Accuracy Across Confidence Thresholds (IoU ≥ 0.50)\n",
        table_markdown,
        "\n",
        "## 3. Image-Level Patient Screening Performance (Threshold = 0.25)\n",
        "Measures accuracy at classifying whether a patient photograph contains active dental decay:\n",
        "| Diagnostic Metric | Score | Clinical Description |",
        "| :--- | :---: | :--- |",
        f"| **Overall Screening Accuracy** | **{img_acc:.1%}** | Correct identification of healthy vs diseased mouths |",
        f"| **Patient Sensitivity** | **{img_sens:.1%}** | Detection of patients with active cavities (TP rate) |",
        f"| **Patient Specificity** | **{img_spec:.1%}** | Avoidance of false alarms on healthy teeth (TN rate) |",
        f"| **Balanced Accuracy** | **{bal_acc:.1%}** | Balanced sensitivity and specificity |",
    ]

    report_text = "\n".join(summary_lines)
    out_report = Path(args.work_dir) / "binary_caries_accuracy_report.md"
    out_report.write_text(report_text, encoding="utf-8")

    print("\n" + "=" * 80)
    print(report_text)
    print("=" * 80)
    print(f"\n✅ Report written to: {out_report}")


if __name__ == "__main__":
    main()

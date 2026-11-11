#!/usr/bin/env python3
"""Fast YOLO-only (imgsz=1024) threshold sweep across all 100 hold-out test patients per view."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from dinodental.data.converter_yolo import VIEW_FDI_LABELS
from evaluate_mobilesam_dsc import (
    VIEW_FILE_TOKENS,
    WISDOM_FDIS,
    _resolve_fdi,
    load_gt_polygons,
)


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def _build_configs() -> list[dict]:
    """Build raw baseline and post-processing threshold configurations."""
    configs = [
        {"name": "raw_0.25", "conf_main": 0.25, "conf_wisdom": 0.25, "iou_thr": None, "dedup": False, "midline": False, "view_filter": False},
        {"name": "raw_0.20", "conf_main": 0.20, "conf_wisdom": 0.20, "iou_thr": None, "dedup": False, "midline": False, "view_filter": False},
        {"name": "post_base_0.25_0.12_iou0.45", "conf_main": 0.25, "conf_wisdom": 0.12, "iou_thr": 0.45, "dedup": True, "midline": True, "view_filter": True},
    ]
    for conf_main in (0.15, 0.18, 0.20, 0.25, 0.30, 0.35):
        for conf_wisdom in (0.08, 0.12, 0.15, 0.20):
            if conf_wisdom > conf_main:
                continue
            for iou_thr in (0.45, 0.65, 0.75, 0.85, None):
                lbl = "off" if iou_thr is None else f"{iou_thr:.2f}"
                name = f"pp_{conf_main:.2f}_{conf_wisdom:.2f}_iou{lbl}"
                if name == "pp_0.25_0.12_iou0.45":
                    continue
                configs.append({
                    "name": name,
                    "conf_main": conf_main,
                    "conf_wisdom": conf_wisdom,
                    "iou_thr": iou_thr,
                    "dedup": True,
                    "midline": True,
                    "view_filter": True,
                })
    return configs


def _eval_image(
    boxes_all: np.ndarray,
    scores_all: np.ndarray,
    fdis_all: list[int | None],
    gt_boxes: np.ndarray,
    gt_fdis: list[int],
    view: str,
    cfg: dict,
) -> dict:
    """Evaluate one threshold configuration against ground-truth tooth boxes."""
    allowed = set(VIEW_FDI_LABELS.get(view, []))
    keep = []
    for i, (s, fdi) in enumerate(zip(scores_all, fdis_all)):
        if cfg["view_filter"] and allowed and (fdi is not None and fdi not in allowed):
            continue
        thr = cfg["conf_wisdom"] if fdi in WISDOM_FDIS else cfg["conf_main"]
        if s >= thr:
            keep.append(i)

    if not keep:
        w_gt = sum(1 for f in gt_fdis if f in WISDOM_FDIS)
        return {"gt": len(gt_fdis), "pred": 0, "tp_fdi": 0, "mis": 0, "fn": len(gt_fdis), "fp": 0, "iou_sum": 0.0, "w_gt": w_gt, "w_tp": 0, "w_fp": 0}

    boxes = boxes_all[keep].copy()
    scores = scores_all[keep].copy()
    fdis = [fdis_all[i] for i in keep]

    if cfg["midline"]:
        pairs = [(11, 21), (41, 31)] if view == "front" else ([(11, 21)] if view == "upper" else [(41, 31)])
        for right_fdi, left_fdi in pairs:
            ir = next((idx for idx, f in enumerate(fdis) if f == right_fdi), None)
            il = next((idx for idx, f in enumerate(fdis) if f == left_fdi), None)
            if ir is not None and il is not None:
                xr = (boxes[ir, 0] + boxes[ir, 2]) * 0.5
                xl = (boxes[il, 0] + boxes[il, 2]) * 0.5
                if xr > xl:
                    fdis[ir], fdis[il] = fdis[il], fdis[ir]

    if cfg["dedup"]:
        seen = {}
        dedup_idx = []
        for idx in np.argsort(-scores):
            f = fdis[int(idx)]
            if f is None or f not in seen:
                if f is not None:
                    seen[f] = int(idx)
                dedup_idx.append(int(idx))
        dedup_idx.sort()
        boxes = boxes[dedup_idx]
        scores = scores[dedup_idx]
        fdis = [fdis[i] for i in dedup_idx]

    if cfg["iou_thr"] is not None and len(boxes) > 1:
        box_iou = _box_iou_matrix(boxes, boxes)
        order = np.argsort(-scores)
        kept = []
        for idx in order:
            idx_i = int(idx)
            if not any(box_iou[idx_i, k] > cfg["iou_thr"] for k in kept):
                kept.append(idx_i)
        kept.sort()
        boxes = boxes[kept]
        scores = scores[kept]
        fdis = [fdis[i] for i in kept]

    # Match against GT boxes via Hungarian on box IoU >= 0.50
    iou_mat = _box_iou_matrix(gt_boxes, boxes)
    r_ind, c_ind = linear_sum_assignment(-iou_mat)
    tp_fdi = 0
    mis = 0
    iou_sum = 0.0
    matched_gt = set()
    matched_pred = set()
    w_tp = 0
    for r, c in zip(r_ind, c_ind):
        if iou_mat[r, c] >= 0.50:
            matched_gt.add(int(r))
            matched_pred.add(int(c))
            if fdis[c] is not None and int(gt_fdis[r]) == int(fdis[c]):
                tp_fdi += 1
                iou_sum += float(iou_mat[r, c])
                if gt_fdis[r] in WISDOM_FDIS:
                    w_tp += 1
            else:
                mis += 1

    w_gt = sum(1 for f in gt_fdis if f in WISDOM_FDIS)
    w_pred = sum(1 for f in fdis if f in WISDOM_FDIS)
    w_fp = max(0, w_pred - w_tp)
    return {
        "gt": len(gt_fdis),
        "pred": len(boxes),
        "tp_fdi": tp_fdi,
        "mis": mis,
        "fn": len(gt_fdis) - len(matched_gt),
        "fp": len(boxes) - len(matched_pred),
        "iou_sum": iou_sum,
        "w_gt": w_gt,
        "w_tp": w_tp,
        "w_fp": w_fp,
    }


def main():
    parser = argparse.ArgumentParser(description="Fast YOLO-only 1024 threshold sweep on 100 test patients")
    parser.add_argument("--views", nargs="+", default=["lower", "front", "upper"])
    parser.add_argument("--max-patients", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    t0 = time.time()
    raw_dir = Path("/scratch/alexgp008/IOP-Compass")
    yolo_views_dir = Path("/scratch/alexgp008/yolo_views")
    out_dir = REPO_ROOT / "runs" / "mobilesam_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = _build_configs()
    all_views = {}

    for view in args.views:
        yolo = YOLO(str(REPO_ROOT / "runs" / "train_scratch" / view / "best.pt"))
        token = VIEW_FILE_TOKENS[view]
        img_dir = yolo_views_dir / view / "images" / "test"
        img_paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))[: args.max_patients]

        acc = {
            c["name"]: {"gt": 0, "pred": 0, "tp_fdi": 0, "mis": 0, "fn": 0, "fp": 0, "iou_sum": 0.0, "w_gt": 0, "w_tp": 0, "w_fp": 0}
            for c in configs
        }

        for img_path in img_paths:
            m = re.match(r"^Patient_(\d+)_", img_path.name)
            if not m:
                continue
            pid = m.group(1)
            p_dir = raw_dir / f"Patient_{pid}"
            json_path = next(
                (p for p in [p_dir / f"IOP_{token}_{pid}.json", p_dir / f"IOP_{token}_RawImage_{pid}.json"] if p.exists()),
                None,
            )
            if not json_path:
                continue

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            gt_map = load_gt_polygons(json_path, h, w)
            if not gt_map:
                continue

            gt_fdis = sorted(gt_map.keys())
            gt_boxes_list = []
            for f in gt_fdis:
                ys, xs = np.where(gt_map[f] > 0)
                gt_boxes_list.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
            gt_boxes = np.array(gt_boxes_list, dtype=np.float32)

            det_res = yolo.predict(img_bgr, imgsz=args.imgsz, conf=0.05, iou=0.70, device=args.device, half=True, verbose=False)[0]
            if det_res.boxes is not None and len(det_res.boxes) > 0:
                boxes_all = det_res.boxes.xyxy.cpu().numpy()
                scores_all = det_res.boxes.conf.cpu().numpy()
                classes_all = det_res.boxes.cls.cpu().numpy().astype(int)
                fdis_all = [_resolve_fdi(det_res.names, int(c), view) for c in classes_all]
            else:
                boxes_all = np.zeros((0, 4), dtype=np.float32)
                scores_all = np.zeros(0, dtype=np.float32)
                fdis_all = []

            for cfg in configs:
                res = _eval_image(boxes_all, scores_all, fdis_all, gt_boxes, gt_fdis, view, cfg)
                a = acc[cfg["name"]]
                for k in a:
                    a[k] += res[k]

        rows = []
        for cfg in configs:
            a = acc[cfg["name"]]
            p = a["tp_fdi"] / max(1, a["pred"])
            r = a["tp_fdi"] / max(1, a["gt"])
            f1 = 2 * p * r / max(1e-9, p + r)
            w_r = a["w_tp"] / max(1, a["w_gt"])
            rows.append({
                "name": cfg["name"],
                "fdi_precision": p,
                "fdi_recall": r,
                "fdi_f1": f1,
                "mean_tp_box_iou": a["iou_sum"] / max(1, a["tp_fdi"]),
                "wisdom_recall": w_r,
                "wisdom_fp": a["w_fp"],
                **a,
            })
        rows.sort(key=lambda x: x["fdi_f1"], reverse=True)
        all_views[view] = rows

        print(f"\n=== [{view.upper()}] TOP 8 BY FDI F1 (N={len(img_paths)}) ===")
        for row in rows[:8]:
            print(f"  {row['name']:<30} F1={row['fdi_f1']:.4f} (P={row['fdi_precision']:.4f} R={row['fdi_recall']:.4f}) | TP={row['tp_fdi']}/{row['gt']} Mis={row['mis']} FN={row['fn']} FP={row['fp']} | WisR={row['wisdom_recall']:.4f}")
        for bname in ("raw_0.25", "post_base_0.25_0.12_iou0.45"):
            brow = next(r for r in rows if r["name"] == bname)
            if brow not in rows[:8]:
                print(f"  {brow['name']:<30} F1={brow['fdi_f1']:.4f} (P={brow['fdi_precision']:.4f} R={brow['fdi_recall']:.4f}) | TP={brow['tp_fdi']}/{brow['gt']} Mis={brow['mis']} FN={brow['fn']} FP={brow['fp']} | WisR={brow['wisdom_recall']:.4f}")

    # Macro average across all 3 views
    cfg_names = [c["name"] for c in configs]
    combined = []
    for nm in cfg_names:
        per_v = {v: next(r for r in all_views[v] if r["name"] == nm) for v in args.views}
        combined.append({
            "name": nm,
            "avg_fdi_f1": float(np.mean([per_v[v]["fdi_f1"] for v in args.views])),
            "avg_fdi_precision": float(np.mean([per_v[v]["fdi_precision"] for v in args.views])),
            "avg_fdi_recall": float(np.mean([per_v[v]["fdi_recall"] for v in args.views])),
            "total_tp_fdi": sum(per_v[v]["tp_fdi"] for v in args.views),
            "total_gt": sum(per_v[v]["gt"] for v in args.views),
            "total_mis": sum(per_v[v]["mis"] for v in args.views),
            "total_fn": sum(per_v[v]["fn"] for v in args.views),
            "total_fp": sum(per_v[v]["fp"] for v in args.views),
            "by_view": {v: {"f1": per_v[v]["fdi_f1"], "p": per_v[v]["fdi_precision"], "r": per_v[v]["fdi_recall"]} for v in args.views},
        })
    combined.sort(key=lambda x: x["avg_fdi_f1"], reverse=True)

    out_path = out_dir / "yolo_only_1024_sweep.json"
    out_path.write_text(json.dumps({"combined": combined, "by_view": all_views}, indent=2), encoding="utf-8")
    print(f"\n[+] TOP 10 OVERALL (300 images, elapsed {time.time() - t0:.1f}s):")
    for row in combined[:10]:
        print(f"  {row['name']:<30} AvgF1={row['avg_fdi_f1']:.4f} (P={row['avg_fdi_precision']:.4f} R={row['avg_fdi_recall']:.4f}) | TP={row['total_tp_fdi']}/{row['total_gt']} Mis={row['total_mis']} FN={row['total_fn']} FP={row['total_fp']}")
    for bname in ("raw_0.25", "post_base_0.25_0.12_iou0.45"):
        brow = next(r for r in combined if r["name"] == bname)
        if brow not in combined[:10]:
            print(f"  {brow['name']:<30} AvgF1={brow['avg_fdi_f1']:.4f} (P={brow['avg_fdi_precision']:.4f} R={brow['avg_fdi_recall']:.4f}) | TP={brow['total_tp_fdi']}/{brow['total_gt']} Mis={brow['total_mis']} FN={brow['total_fn']} FP={brow['total_fp']}")
    print(f"[+] Saved results to {out_path}")


if __name__ == "__main__":
    main()

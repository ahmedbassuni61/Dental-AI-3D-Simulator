#!/usr/bin/env python3
"""Run YOLO26m (imgsz=1024) + MobileSAM + DinoDental Post-Processing on 10 test images
and render consolidated visual prediction grids and DSC bar charts.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO, SAM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from dinodental.models.tooth_pipeline import ToothInstancePrediction
from dinodental.postprocess.rules import PostProcessParams, postprocess_instances
from dinodental.utils.visualization import get_fdi_color
from evaluate_mobilesam_dsc import (
    PAPER_BENCHMARKS,
    VIEW_FILE_TOKENS,
    _apply_detection_postproc,
    _resolve_fdi,
    compute_dice,
    load_gt_polygons,
)

DEFAULT_SAMPLE_PLAN = [
    ("front", 5),
    ("front", 28),
    ("front", 58),
    ("front", 85),
    ("upper", 10),
    ("upper", 45),
    ("upper", 90),
    ("lower", 15),
    ("lower", 50),
    ("lower", 92),
]


def _predict_view_sample(
    yolo: YOLO,
    sam: SAM,
    img_path: Path,
    view: str,
    raw_dir: Path,
    pp_params: PostProcessParams,
    imgsz: int = 1024,
    device: str = "0",
):
    """Run raw and post-processed prediction + overlay rendering on one test image."""
    m = re.match(r"^Patient_(\d+)_", img_path.name)
    pid = m.group(1) if m else img_path.stem
    token = VIEW_FILE_TOKENS[view]

    p_dir = raw_dir / f"Patient_{pid}"
    json_path = next(
        (p for p in [p_dir / f"IOP_{token}_{pid}.json", p_dir / f"IOP_{token}_RawImage_{pid}.json"] if p.exists()),
        None,
    )

    img_bgr = cv2.imread(str(img_path))
    h, w = img_bgr.shape[:2]
    gt_masks = load_gt_polygons(json_path, h, w) if json_path else {}

    det_res = yolo.predict(img_bgr, imgsz=imgsz, conf=0.12, iou=0.70, device=device, half=True, verbose=False)[0]
    if det_res.boxes is not None and len(det_res.boxes) > 0:
        boxes_all = det_res.boxes.xyxy.cpu().numpy()
        scores_all = det_res.boxes.conf.cpu().numpy()
        classes_all = det_res.boxes.cls.cpu().numpy().astype(int)
        fdis_all = [_resolve_fdi(det_res.names, int(c), view) for c in classes_all]
    else:
        boxes_all = np.zeros((0, 4), dtype=np.float32)
        scores_all = np.zeros(0, dtype=np.float32)
        fdis_all = []

    # Branch A: Raw (>= 0.25)
    raw_keep = [i for i, s in enumerate(scores_all) if s >= 0.25]
    raw_boxes = boxes_all[raw_keep] if raw_keep else np.zeros((0, 4), dtype=np.float32)
    raw_fdis = [fdis_all[i] for i in raw_keep]
    raw_dsc = 0.0
    if len(raw_boxes) > 0 and gt_masks:
        sam_raw = sam(str(img_path), bboxes=raw_boxes, device=device, verbose=False)[0]
        raw_pred_map = {}
        if sam_raw.masks is not None:
            for mask, fdi in zip(sam_raw.masks.data.cpu().numpy(), raw_fdis):
                if fdi is None:
                    continue
                m_bin = (mask > 0.5) if mask.dtype != bool else mask
                if m_bin.shape != (h, w):
                    m_bin = cv2.resize(m_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                m_u8 = m_bin.astype(np.uint8)
                raw_pred_map[int(fdi)] = np.maximum(raw_pred_map[int(fdi)], m_u8) if int(fdi) in raw_pred_map else m_u8
        raw_dsc = float(np.mean([compute_dice(raw_pred_map.get(f, np.zeros((h, w), dtype=np.uint8)), g) for f, g in gt_masks.items()]))

    # Branch B: Post-Processed
    pp_boxes, pp_scores, pp_fdis = _apply_detection_postproc(boxes_all, scores_all, fdis_all, view)
    clean_instances = []
    post_pred_map = {}
    if len(pp_boxes) > 0:
        sam_pp = sam(str(img_path), bboxes=pp_boxes, device=device, verbose=False)[0]
        if sam_pp.masks is not None:
            masks_bool = []
            for mask in sam_pp.masks.data.cpu().numpy():
                m_bin = (mask > 0.5) if mask.dtype != bool else mask
                if m_bin.shape != (h, w):
                    m_bin = cv2.resize(m_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                masks_bool.append(m_bin)

            clean_masks, clean_fdis, clean_scores, _ = postprocess_instances(
                masks=masks_bool,
                fdis=pp_fdis,
                scores=pp_scores.tolist(),
                params=pp_params,
                view_label=view,
            )
            for m_bool, fdi, sc in zip(clean_masks, clean_fdis, clean_scores):
                if not m_bool.any():
                    continue
                ys, xs = np.where(m_bool)
                bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
                clean_instances.append(ToothInstancePrediction(mask=m_bool, fdi=fdi, score=sc, bbox=bbox))
                if fdi is not None:
                    post_pred_map[int(fdi)] = m_bool.astype(np.uint8)

    post_dsc = 0.0
    if gt_masks:
        post_dsc = float(np.mean([compute_dice(post_pred_map.get(f, np.zeros((h, w), dtype=np.uint8)), g) for f, g in gt_masks.items()]))

    # Render crisp tile overlay at target width so masks, contours, and FDI numbers stay legible in a 5x2 grid
    target_w = 880
    scale = min(1.0, target_w / max(1, w))
    disp_w = int(round(w * scale))
    disp_h = int(round(h * scale))
    vis_bgr = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr.copy()
    mask_layer = vis_bgr.copy()

    scaled_items = []
    for inst in clean_instances:
        m_disp = (
            cv2.resize(inst.mask.astype(np.uint8), (disp_w, disp_h), interpolation=cv2.INTER_NEAREST) > 0
            if scale < 1.0
            else inst.mask
        )
        if not m_disp.any():
            continue
        color = get_fdi_color(inst.fdi)
        mask_layer[m_disp] = color
        scaled_items.append((m_disp, inst.fdi, color))

    overlay_bgr = cv2.addWeighted(mask_layer, 0.42, vis_bgr, 0.58, 0.0)
    for m_disp, fdi, color in scaled_items:
        contours, _ = cv2.findContours(m_disp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_bgr, contours, -1, color, 2, cv2.LINE_AA)
        if fdi is not None:
            ys, xs = np.where(m_disp)
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            label = str(fdi)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.48
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
            tx = max(2, min(disp_w - tw - 2, cx - tw // 2))
            ty = max(th + 2, min(disp_h - 4, cy + th // 2))
            cv2.putText(overlay_bgr, label, (tx, ty), font, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(overlay_bgr, label, (tx, ty), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    return {
        "view": view,
        "patient_id": pid,
        "image_name": img_path.name,
        "n_gt": len(gt_masks),
        "n_raw": len(raw_boxes),
        "n_post": len(clean_instances),
        "raw_dsc": raw_dsc,
        "post_dsc": post_dsc,
        "overlay_rgb": cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
    }


def main():
    parser = argparse.ArgumentParser(description="Test 10 hold-out images on HPC and generate 5x2 concatenated plot")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    raw_dir = Path("/scratch/alexgp008/IOP-Compass")
    yolo_views_dir = Path("/scratch/alexgp008/yolo_views")
    out_dir = REPO_ROOT / "runs" / "test_10_plot"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[*] Loading MobileSAM and View-Specific YOLO26m checkpoints...")
    sam = SAM("mobile_sam.pt")
    pp_params = PostProcessParams()
    yolos = {}
    view_imgs = {}
    for v in ("front", "upper", "lower"):
        yolos[v] = YOLO(str(REPO_ROOT / "runs" / "train_scratch" / v / "best.pt"))
        img_dir = yolo_views_dir / v / "images" / "test"
        view_imgs[v] = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))

    records = []
    for idx, (view, img_i) in enumerate(DEFAULT_SAMPLE_PLAN, start=1):
        imgs = view_imgs[view]
        img_path = imgs[min(img_i, len(imgs) - 1)]
        print(f"  [{idx}/10] Testing {view.upper()}: {img_path.name}")
        rec = _predict_view_sample(
            yolos[view], sam, img_path, view, raw_dir, pp_params, imgsz=args.imgsz, device=args.device
        )
        tile_path = out_dir / f"sample_{idx:02d}_{view}_P{rec['patient_id']}.jpg"
        cv2.imwrite(str(tile_path), cv2.cvtColor(rec["overlay_rgb"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        rec["tile_file"] = tile_path.name
        records.append(rec)
        print(f"       GT={rec['n_gt']} | Raw={rec['n_raw']} ({rec['raw_dsc']:.4f}) | Post={rec['n_post']} ({rec['post_dsc']:.4f})")

    # Build 5x2 (5 rows x 2 columns) tightly concatenated plot image
    n_rows, n_cols = 5, 2
    row_aspects = []
    for r in range(n_rows):
        pair = records[r * n_cols : (r + 1) * n_cols]
        max_aspect = max(rec["overlay_rgb"].shape[0] / max(1, rec["overlay_rgb"].shape[1]) for rec in pair)
        row_aspects.append(max_aspect)

    col_w_in = 7.8
    fig_w_in = col_w_in * n_cols + 0.6
    row_heights_in = [col_w_in * a + 0.55 for a in row_aspects]
    fig_h_in = sum(row_heights_in) + 1.3

    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    gs = fig.add_gridspec(
        n_rows,
        n_cols,
        height_ratios=row_heights_in,
        left=0.015,
        right=0.985,
        top=0.945,
        bottom=0.012,
        wspace=0.035,
        hspace=0.17,
    )

    for idx, rec in enumerate(records):
        r, c = divmod(idx, n_cols)
        ax = fig.add_subplot(gs[r, c])
        ax.set_facecolor("#0f172a")
        ax.imshow(rec["overlay_rgb"])
        ax.set_title(
            f"#{idx + 1} {rec['view'].upper()} | Patient {rec['patient_id']}  —  "
            f"Teeth: {rec['n_post']}/{rec['n_gt']} | Raw DSC: {rec['raw_dsc']:.3f} | Post DSC: {rec['post_dsc']:.3f}",
            color="#f8fafc",
            fontsize=11.5,
            fontweight="bold",
            pad=6,
        )
        ax.axis("off")

    mean_raw = float(np.mean([r["raw_dsc"] for r in records]))
    mean_post = float(np.mean([r["post_dsc"] for r in records]))
    fig.suptitle(
        "DinoDental 10-Photo Hold-Out Test (YOLO26m 1024 + MobileSAM + Post-Processing)  [5×2 Grid]\n"
        f"Mean Raw DSC: {mean_raw:.4f}   |   Mean Post-Proc DSC: {mean_post:.4f}",
        color="#38bdf8",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    grid_path = out_dir / "plot_10_5x2.png"
    fig.savefig(grid_path, facecolor=fig.get_facecolor(), dpi=120)
    plt.close(fig)

    json_records = [{k: v for k, v in r.items() if k != "overlay_rgb"} for r in records]
    summary = {
        "count": len(json_records),
        "layout": "5x2",
        "imgsz": args.imgsz,
        "mean_raw_dsc": mean_raw,
        "mean_post_dsc": mean_post,
        "output_image": grid_path.name,
        "samples": json_records,
    }
    (out_dir / "summary_10.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[+] Saved 5x2 concatenated plot to {grid_path}")
    print(f"[+] Mean Raw DSC: {mean_raw:.4f} | Mean Post-Proc DSC: {mean_post:.4f}")


if __name__ == "__main__":
    main()

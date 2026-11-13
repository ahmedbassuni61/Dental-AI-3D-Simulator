#!/usr/bin/env python3
"""Head-to-head FDI-24 benchmark: DinoDental (YOLO26m + untrained SAM 2.1 Tiny) vs Bitemark (YOLO11m-seg).

Both models run unmodified inference on their native architectures:
  - DinoDental runs view-specific YOLO26m (full classes) + post_0.15_0.15_iou_off + sam2.1_t.pt
  - Bitemark runs pooled YOLO11m-seg (native 24 classes) without DinoDental view/midline heuristics

Ground truth and surviving predictions from BOTH pipelines are strictly filtered to the
24 overlapping FDI classes (11..16, 21..26, 31..36, 41..46) before computing metrics.
"""

from __future__ import annotations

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

from dinodental.models.sam2_finetune import load_ultralytics_sam
from dinodental.postprocess.rules import PostProcessParams, clean_single_mask
from evaluate_mobilesam_dsc import VIEW_FILE_TOKENS, _resolve_fdi, load_gt_polygons
from sweep_postproc_thresholds import (
    _apply_box_postproc_indices,
    _compute_gt_candidate_stats_and_matrices,
    _mask_stats,
    _score_filtered_candidates,
)

BITEMARK_FDI24: tuple[int, ...] = (
    11, 12, 13, 14, 15, 16,
    21, 22, 23, 24, 25, 26,
    31, 32, 33, 34, 35, 36,
    41, 42, 43, 44, 45, 46,
)
BITEMARK_FDI24_SET = set(BITEMARK_FDI24)


def _new_bucket() -> dict:
    """Create an empty metric accumulator for a single model configuration."""
    return {
        "f24_dsc": [],
        "f24_gt": 0,
        "f24_pred": 0,
        "f24_tp": 0,
        "matched_dices": [],
        "agnostic_dsc": [],
        "time_s": 0.0,
        "n_images": 0,
    }


def _dedup_native_fdi24(
    fdis: list[int | None],
    scores: np.ndarray,
    conf_thr: float,
) -> list[int]:
    """Keep top-scoring predictions >= conf_thr per FDI class inside BITEMARK_FDI24_SET."""
    best_by_fdi: dict[int, tuple[int, float]] = {}
    for idx, (fdi, sc) in enumerate(zip(fdis, scores)):
        if fdi is None or int(fdi) not in BITEMARK_FDI24_SET or float(sc) < conf_thr:
            continue
        f_int = int(fdi)
        if f_int not in best_by_fdi or float(sc) > best_by_fdi[f_int][1]:
            best_by_fdi[f_int] = (idx, float(sc))
    return sorted(v[0] for v in best_by_fdi.values())


def _record_fdi24_from_matrices(
    bucket: dict,
    cand_fdis: list[int | None],
    gt_fdis: list[int],
    gt_cand_iou: np.ndarray,
    gt_cand_dice: np.ndarray,
    elapsed_s: float,
) -> None:
    """Record strict FDI-24, matched-tooth DSC, and class-agnostic Hungarian mask DSC."""
    dsc_24, per_fdi_24, n_gt, n_pr, tp_24 = _score_filtered_candidates(
        cand_fdis, gt_fdis, gt_cand_iou, gt_cand_dice
    )
    bucket["f24_dsc"].append(dsc_24)
    bucket["f24_gt"] += n_gt
    bucket["f24_pred"] += n_pr
    bucket["f24_tp"] += tp_24
    bucket["time_s"] += elapsed_s
    bucket["n_images"] += 1

    for d_val in per_fdi_24.values():
        if d_val > 0.0:
            bucket["matched_dices"].append(d_val)

    if len(gt_fdis) > 0 and len(cand_fdis) > 0:
        r_ind, c_ind = linear_sum_assignment(-gt_cand_iou)
        agn = np.zeros(len(gt_fdis), dtype=np.float64)
        for r, c in zip(r_ind, c_ind):
            agn[r] = float(gt_cand_dice[r, c])
        bucket["agnostic_dsc"].append(float(np.mean(agn)))
    else:
        bucket["agnostic_dsc"].append(0.0)


def _summarize_bucket(b: dict) -> dict:
    """Compute final summary statistics for a metric bucket."""
    n_gt, n_pred, tp = b["f24_gt"], b["f24_pred"], b["f24_tp"]
    p = tp / n_pred if n_pred > 0 else 0.0
    r = tp / n_gt if n_gt > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    f24_arr = np.asarray(b["f24_dsc"], dtype=np.float64) if b["f24_dsc"] else np.zeros(1)
    m_arr = np.asarray(b["matched_dices"], dtype=np.float64) if b["matched_dices"] else np.zeros(1)
    a_arr = np.asarray(b["agnostic_dsc"], dtype=np.float64) if b["agnostic_dsc"] else np.zeros(1)
    return {
        "n_images": b["n_images"],
        "ms_per_img": round(1000.0 * b["time_s"] / max(1, b["n_images"]), 1),
        "fdi24": {
            "mean_dsc": round(float(np.mean(f24_arr)), 4),
            "median_dsc": round(float(np.median(f24_arr)), 4),
            "iqr_dsc": round(float(np.percentile(f24_arr, 75) - np.percentile(f24_arr, 25)), 4),
            "fdi_p": round(p, 4),
            "fdi_r": round(r, 4),
            "fdi_f1": round(f1, 4),
            "gt_teeth": n_gt,
            "pred_teeth": n_pred,
            "tp_fdi": tp,
        },
        "matched_mean_dsc": round(float(np.mean(m_arr)), 4),
        "agnostic_mean_dsc": round(float(np.mean(a_arr)), 4),
    }


def _extract_yoloseg_masks(res, h: int, w: int) -> tuple[np.ndarray, list[int | None], list[np.ndarray]]:
    """Extract confidences, integer FDI labels, and full-image binary masks from a YOLO-seg result."""
    if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
        return np.zeros(0, dtype=np.float32), [], []
    scores = res.boxes.conf.cpu().numpy()
    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
    fdis: list[int | None] = [int(str(res.names[int(c)]).strip()[-2:]) for c in cls_ids]
    masks_raw = res.masks.data.cpu().numpy()
    masks: list[np.ndarray] = []
    for m in masks_raw:
        mb = m > 0.5
        if mb.shape != (h, w):
            mb = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        masks.append(mb)
    n = min(len(scores), len(masks))
    return scores[:n], fdis[:n], masks[:n]


def _print_view_summary(view: str, model_keys: list[str], vres: dict) -> None:
    """Print formatted strict FDI-24 benchmark table for one completed view."""
    n_img = vres[model_keys[0]]["n_images"]
    print(f"\n--- VIEW: {view.upper()} (N={n_img}, STRICT FDI-24) ---", flush=True)
    print(
        f"{'Model / Config':<34} | {'FDI-24 DSC':<10} | {'Med DSC':<8} | {'FDI-24 F1':<9} | {'Matched DSC':<11} | {'Agnostic DSC':<12} | {'ms/img'}",
        flush=True,
    )
    print("-" * 108, flush=True)
    for mk in model_keys:
        r = vres[mk]
        print(
            f"{mk:<34} | {r['fdi24']['mean_dsc']:<10.4f} | {r['fdi24']['median_dsc']:<8.4f} | "
            f"{r['fdi24']['fdi_f1']:<9.4f} | {r['matched_mean_dsc']:<11.4f} | "
            f"{r['agnostic_mean_dsc']:<12.4f} | {r['ms_per_img']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict FDI-24 Benchmark: DinoDental vs Bitemark YOLO11m-seg")
    parser.add_argument("--views", nargs="+", default=["front", "upper", "lower"])
    parser.add_argument("--max-patients", type=int, default=100)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--bitemark-weights",
        type=Path,
        default=Path("/nfs/slurm/alexgp008/bitemark/models/final2/w/yolo11m.pt"),
    )
    parser.add_argument("--sam-weights", type=str, default="sam2.1_t.pt")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "runs" / "bitemark_compare" / "results_fdi24.json",
    )
    args = parser.parse_args()

    raw_dir = Path("/scratch/alexgp008/IOP-Compass")
    yolo_views_dir = Path("/scratch/alexgp008/yolo_views")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    bitemark_model = YOLO(str(args.bitemark_weights))
    print(f"[*] Loaded Bitemark YOLO11m-seg: {args.bitemark_weights} (task={bitemark_model.task}, nc={len(bitemark_model.names)})", flush=True)
    sam = load_ultralytics_sam(args.sam_weights)
    print(f"[*] Loaded DinoDental untrained SAM: {args.sam_weights}", flush=True)
    pp_params = PostProcessParams()

    model_keys = [
        "dinodental_yolo26m_sam2t_1024",
        "bitemark_yolo11m_768_conf0.20",
        "bitemark_yolo11m_768_conf0.15",
        "bitemark_yolo11m_1024_conf0.15",
    ]
    results: dict[str, dict] = {}

    for view in args.views:
        dino_yolo = YOLO(str(REPO_ROOT / "runs" / "train_scratch" / view / "best.pt"))
        token = VIEW_FILE_TOKENS[view]
        img_dir = yolo_views_dir / view / "images" / "test"
        img_paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))[: args.max_patients]
        buckets = {k: _new_bucket() for k in model_keys}

        print(f"\n[*] Benchmarking [{view.upper()}] strictly on FDI-24 across {len(img_paths)} hold-out images...", flush=True)
        for idx, img_path in enumerate(img_paths):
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
            gt_fdis = sorted(f for f in gt_map if f in BITEMARK_FDI24_SET)
            if not gt_fdis:
                continue
            gt_masks = [(gt_map[f] > 0) for f in gt_fdis]
            gt_stats = [_mask_stats(gm) for gm in gt_masks]

            # 1. DinoDental: native full-class YOLO26m + postproc, then filtered to FDI-24 for SAM & scoring
            t0 = time.perf_counter()
            det_res = dino_yolo.predict(img_bgr, imgsz=1024, conf=0.15, iou=0.70, device=args.device, half=True, verbose=False)[0]
            if det_res.boxes is not None and len(det_res.boxes) > 0:
                boxes_d = det_res.boxes.xyxy.cpu().numpy()
                scores_d = det_res.boxes.conf.cpu().numpy()
                fdis_d = [_resolve_fdi(det_res.names, int(c), view) for c in det_res.boxes.cls.cpu().numpy().astype(int)]
                sel_i, sel_f = _apply_box_postproc_indices(fdis_d, scores_d, boxes_d, view, 0.15, 0.15)
                keep24 = [(i_b, f_b) for i_b, f_b in zip(sel_i, sel_f) if f_b is not None and int(f_b) in BITEMARK_FDI24_SET]
                sel_i24 = [p[0] for p in keep24]
                sel_f24 = [int(p[1]) for p in keep24]
                boxes_sam = boxes_d[sel_i24] if sel_i24 else np.zeros((0, 4), dtype=np.float32)
            else:
                sel_f24 = []
                boxes_sam = np.zeros((0, 4), dtype=np.float32)
            dino_masks: list[np.ndarray] = []
            dino_fdis: list[int | None] = []
            if len(boxes_sam) > 0:
                sam_res = sam(img_bgr, bboxes=boxes_sam, device=args.device, verbose=False)[0]
                if sam_res.masks is not None:
                    for raw_m, f_i in zip(sam_res.masks.data.cpu().numpy(), sel_f24):
                        mb = (raw_m > 0.5) if raw_m.dtype != bool else raw_m
                        if mb.shape != (h, w):
                            mb = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        mc = clean_single_mask(mb, pp_params)
                        if mc.sum() >= pp_params.min_label_pixels:
                            dino_masks.append(mc)
                            dino_fdis.append(f_i)
            dt_dino = time.perf_counter() - t0
            _, d_iou, d_dice = _compute_gt_candidate_stats_and_matrices(gt_masks, gt_stats, dino_masks)
            _record_fdi24_from_matrices(buckets["dinodental_yolo26m_sam2t_1024"], dino_fdis, gt_fdis, d_iou, d_dice, dt_dino)

            # 2. Bitemark YOLO11m-seg @ imgsz=768 (native raw output, single IoU/Dice pass shared for conf=0.15 & 0.20)
            t1 = time.perf_counter()
            bm768_res = bitemark_model.predict(
                img_bgr, imgsz=768, conf=0.15, iou=0.70, max_det=64, device=args.device, retina_masks=True, half=True, verbose=False
            )[0]
            sc768, fd768, mk768 = _extract_yoloseg_masks(bm768_res, h, w)
            dt_768 = time.perf_counter() - t1
            idx_768_015 = _dedup_native_fdi24(fd768, sc768, 0.15)
            pos_map = {orig_i: pos for pos, orig_i in enumerate(idx_768_015)}
            cand_m_015 = [mk768[i] for i in idx_768_015]
            cand_f_015 = [fd768[i] for i in idx_768_015]
            _, bm768_iou, bm768_dice = _compute_gt_candidate_stats_and_matrices(gt_masks, gt_stats, cand_m_015)
            _record_fdi24_from_matrices(buckets["bitemark_yolo11m_768_conf0.15"], cand_f_015, gt_fdis, bm768_iou, bm768_dice, dt_768)

            idx_768_020 = _dedup_native_fdi24(fd768, sc768, 0.20)
            sub_cols = [pos_map[i] for i in idx_768_020 if i in pos_map]
            cand_f_020 = [fd768[i] for i in idx_768_020 if i in pos_map]
            sub_iou = bm768_iou[:, sub_cols] if sub_cols else np.zeros((len(gt_fdis), 0), dtype=np.float32)
            sub_dice = bm768_dice[:, sub_cols] if sub_cols else np.zeros((len(gt_fdis), 0), dtype=np.float32)
            _record_fdi24_from_matrices(buckets["bitemark_yolo11m_768_conf0.20"], cand_f_020, gt_fdis, sub_iou, sub_dice, dt_768)

            # 3. Bitemark YOLO11m-seg @ imgsz=1024 (matched input resolution, native raw output)
            t2 = time.perf_counter()
            bm1024_res = bitemark_model.predict(
                img_bgr, imgsz=1024, conf=0.15, iou=0.70, max_det=64, device=args.device, retina_masks=True, half=True, verbose=False
            )[0]
            sc1024, fd1024, mk1024 = _extract_yoloseg_masks(bm1024_res, h, w)
            dt_1024 = time.perf_counter() - t2
            idx_1024 = _dedup_native_fdi24(fd1024, sc1024, 0.15)
            cand_f_1024 = [fd1024[i] for i in idx_1024]
            cand_m_1024 = [mk1024[i] for i in idx_1024]
            _, bm1024_iou, bm1024_dice = _compute_gt_candidate_stats_and_matrices(gt_masks, gt_stats, cand_m_1024)
            _record_fdi24_from_matrices(buckets["bitemark_yolo11m_1024_conf0.15"], cand_f_1024, gt_fdis, bm1024_iou, bm1024_dice, dt_1024)

            if (idx + 1) % 25 == 0 or (idx + 1) == len(img_paths):
                d_s = np.mean(buckets["dinodental_yolo26m_sam2t_1024"]["f24_dsc"])
                b_s = np.mean(buckets["bitemark_yolo11m_768_conf0.15"]["f24_dsc"])
                b_a = np.mean(buckets["bitemark_yolo11m_768_conf0.15"]["agnostic_dsc"])
                print(
                    f"  [{idx + 1}/{len(img_paths)}] FDI-24 Mean DSC -> DinoDental: {d_s:.4f} | Bitemark(768): {b_s:.4f} (Agnostic: {b_a:.4f})",
                    flush=True,
                )

        results[view] = {k: _summarize_bucket(buckets[k]) for k in model_keys}
        _print_view_summary(view, model_keys, results[view])
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[+] Updated JSON checkpoint: {args.out_json}", flush=True)

    print("\n" + "=" * 108, flush=True)
    print("  FINAL STRICT FDI-24 BENCHMARK COMPLETE (11..16, 21..26, 31..36, 41..46)", flush=True)
    print("=" * 108, flush=True)


if __name__ == "__main__":
    main()

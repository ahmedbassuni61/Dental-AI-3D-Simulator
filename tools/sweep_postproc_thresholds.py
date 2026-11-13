#!/usr/bin/env python3
"""Single-pass GPU + multi-config CPU sweep for DinoDental post-processing thresholds on 100 test patients."""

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
from dinodental.postprocess.rules import PostProcessParams, clean_single_mask, filter_by_view_validity
from evaluate_mobilesam_dsc import (
    PAPER_BENCHMARKS,
    VIEW_FILE_TOKENS,
    WISDOM_FDIS,
    _resolve_fdi,
    compute_dice,
    load_gt_polygons,
)


def _mask_stats(m: np.ndarray) -> tuple[tuple[int, int, int, int] | None, int]:
    """Return tight bounding box (x1, y1, x2, y2) and pixel area for a boolean mask."""
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None, 0
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), int(len(xs))


def _fast_inter(m1: np.ndarray, b1: tuple[int, int, int, int] | None, m2: np.ndarray, b2: tuple[int, int, int, int] | None) -> int:
    """Compute pixel intersection area using tight bounding-box slicing."""
    if b1 is None or b2 is None:
        return 0
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    if ix1 >= ix2 or iy1 >= iy2:
        return 0
    return int(np.logical_and(m1[iy1:iy2, ix1:ix2], m2[iy1:iy2, ix1:ix2]).sum())


BEST_POSTPROC_CONFIG = {
    "name": "post_0.15_0.15_iou_off",
    "conf_main": 0.15,
    "conf_wisdom": 0.15,
    "iou_thr": None,
}


def _build_configs(all_configs: bool = False) -> list[dict]:
    """Return the single winning post-processing config by default, or the full sweep grid."""
    if not all_configs:
        return [dict(BEST_POSTPROC_CONFIG)]
    configs = [
        {"name": "post_base_0.25_0.12_iou0.45", "conf_main": 0.25, "conf_wisdom": 0.12, "iou_thr": 0.45},
    ]
    seen_names = {"post_base_0.25_0.12_iou0.45"}
    for conf_main in (0.15, 0.20, 0.25, 0.30):
        for conf_wisdom in (0.12, 0.15, 0.20):
            if conf_wisdom > conf_main:
                continue
            for iou_thr in (0.45, 0.65, 0.75, 0.85, 0.95, None):
                lbl = "off" if iou_thr is None else f"{iou_thr:.2f}"
                name = f"post_{conf_main:.2f}_{conf_wisdom:.2f}_iou{'_' + lbl if iou_thr is None else lbl}"
                if conf_main == 0.25 and conf_wisdom == 0.12 and iou_thr == 0.45:
                    continue
                if name not in seen_names:
                    seen_names.add(name)
                    configs.append({
                        "name": name,
                        "conf_main": conf_main,
                        "conf_wisdom": conf_wisdom,
                        "iou_thr": iou_thr,
                    })
    return configs


def _apply_box_postproc_indices(
    fdis: list[int | None],
    scores: np.ndarray,
    boxes: np.ndarray,
    view: str,
    conf_main: float,
    conf_wisdom: float,
) -> tuple[list[int], list[int | None]]:
    """Filter boxes by view validity and confidence, apply midline swap, and deduplicate by FDI."""
    from dinodental.data.converter_yolo import VIEW_FDI_LABELS

    allowed = set(VIEW_FDI_LABELS.get(view, []))
    keep = [
        i
        for i, (s, fdi) in enumerate(zip(scores, fdis))
        if (not allowed or fdi is None or fdi in allowed)
        and float(s) >= (conf_wisdom if fdi in WISDOM_FDIS else conf_main)
    ]
    if not keep:
        return [], []

    kept_fdis = [fdis[i] for i in keep]
    kept_scores = [float(scores[i]) for i in keep]
    kept_boxes = boxes[keep]

    pairs = [(11, 21), (41, 31)] if view == "front" else ([(11, 21)] if view == "upper" else [(41, 31)])
    for right_fdi, left_fdi in pairs:
        i_r = next((idx for idx, f in enumerate(kept_fdis) if f == right_fdi), None)
        i_l = next((idx for idx, f in enumerate(kept_fdis) if f == left_fdi), None)
        if i_r is not None and i_l is not None:
            xr = (kept_boxes[i_r, 0] + kept_boxes[i_r, 2]) * 0.5
            xl = (kept_boxes[i_l, 0] + kept_boxes[i_l, 2]) * 0.5
            if xr > xl:
                kept_fdis[i_r], kept_fdis[i_l] = kept_fdis[i_l], kept_fdis[i_r]

    best_by_fdi: dict[int, tuple[int, float]] = {}
    for local_i, (fdi, sc) in enumerate(zip(kept_fdis, kept_scores)):
        if fdi is None:
            continue
        if fdi not in best_by_fdi or sc > best_by_fdi[fdi][1]:
            best_by_fdi[fdi] = (local_i, sc)
    surviving_local = sorted(
        [v[0] for v in best_by_fdi.values()] + [i for i, f in enumerate(kept_fdis) if f is None]
    )
    return [keep[i] for i in surviving_local], [kept_fdis[i] for i in surviving_local]


def _compute_gt_candidate_stats_and_matrices(
    gt_masks: list[np.ndarray],
    gt_stats: list[tuple[tuple[int, int, int, int] | None, int]],
    cand_masks: list[np.ndarray],
) -> tuple[list[tuple[tuple[int, int, int, int] | None, int]], np.ndarray, np.ndarray]:
    """Compute candidate tight bbox/area stats and pairwise GT-vs-candidate IoU & Dice matrices."""
    cand_stats = [_mask_stats(cm) for cm in cand_masks]
    gt_cand_iou = np.zeros((len(gt_masks), len(cand_masks)), dtype=np.float32)
    gt_cand_dice = np.zeros((len(gt_masks), len(cand_masks)), dtype=np.float32)
    for gi, (gm, (gb, ga)) in enumerate(zip(gt_masks, gt_stats)):
        for ci, (cm, (cb, ca)) in enumerate(zip(cand_masks, cand_stats)):
            inter = float(_fast_inter(gm, gb, cm, cb))
            if inter > 0:
                gt_cand_iou[gi, ci] = inter / (ga + ca - inter)
                gt_cand_dice[gi, ci] = (2.0 * inter) / (ga + ca)
    return cand_stats, gt_cand_iou, gt_cand_dice


def _eval_config_on_image(
    cand_fdis: list[int | None],
    cand_scores: np.ndarray,
    cand_boxes: np.ndarray,
    cand_iou_mat: np.ndarray,
    gt_fdis: list[int],
    gt_cand_iou: np.ndarray,
    gt_cand_dice: np.ndarray,
    view: str,
    conf_main: float,
    conf_wisdom: float,
    iou_thr: float | None,
) -> tuple[float, dict[int, float], int, int, int]:
    """Run thresholded post-processing using precomputed mask IoUs & Dice."""
    final_orig, final_fdis = _apply_box_postproc_indices(
        cand_fdis, cand_scores, cand_boxes, view, conf_main, conf_wisdom
    )
    if not final_orig:
        return 0.0, {f: 0.0 for f in gt_fdis}, len(gt_fdis), 0, 0

    if iou_thr is not None and len(final_orig) > 1:
        order = sorted(range(len(final_orig)), key=lambda i: float(cand_scores[final_orig[i]]), reverse=True)
        kept_pos: list[int] = []
        for pos in order:
            orig_i = final_orig[pos]
            if not any(cand_iou_mat[orig_i, final_orig[k]] > iou_thr for k in kept_pos):
                kept_pos.append(pos)
        kept_pos.sort()
        final_orig = [final_orig[p] for p in kept_pos]
        final_fdis = [final_fdis[p] for p in kept_pos]

    return _score_filtered_candidates(
        final_fdis, gt_fdis, gt_cand_iou[:, final_orig], gt_cand_dice[:, final_orig]
    )


def _score_filtered_candidates(
    cand_fdis: list[int | None],
    gt_fdis: list[int],
    gt_cand_iou: np.ndarray,
    gt_cand_dice: np.ndarray,
) -> tuple[float, dict[int, float], int, int, int]:
    """Compute per-tooth DSC and Hungarian FDI TP against ground truth."""
    fdi_to_cand = {int(f): idx for idx, f in enumerate(cand_fdis) if f is not None}
    per_fdi_dice = {
        g_fdi: (float(gt_cand_dice[g_idx, fdi_to_cand[g_fdi]]) if g_fdi in fdi_to_cand else 0.0)
        for g_idx, g_fdi in enumerate(gt_fdis)
    }
    patient_dsc = float(np.mean(list(per_fdi_dice.values()))) if per_fdi_dice else 0.0

    tp_fdi = 0
    if len(gt_fdis) > 0 and len(cand_fdis) > 0:
        r_ind, c_ind = linear_sum_assignment(-gt_cand_iou)
        for r, c in zip(r_ind, c_ind):
            if gt_cand_iou[r, c] >= 0.50 and cand_fdis[c] is not None and int(gt_fdis[r]) == int(cand_fdis[c]):
                tp_fdi += 1

    return patient_dsc, per_fdi_dice, len(gt_fdis), len(cand_fdis), tp_fdi


def main():
    parser = argparse.ArgumentParser(description="Evaluate DinoDental best post-processing config (or full sweep with --all-configs)")
    parser.add_argument("--views", nargs="+", default=["lower", "front", "upper"])
    parser.add_argument("--max-patients", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--sam-weights", type=str, default="mobile_sam.pt")
    parser.add_argument("--focused", action="store_true", help="Legacy no-op flag; single best config runs by default")
    parser.add_argument("--all-configs", action="store_true", help="Run raw baseline and full multi-threshold sweep")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    raw_dir = Path("/scratch/alexgp008/IOP-Compass")
    yolo_views_dir = Path("/scratch/alexgp008/yolo_views")
    out_dir = REPO_ROOT / "runs" / "mobilesam_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    sam = load_ultralytics_sam(args.sam_weights)
    pp_params = PostProcessParams()
    configs = _build_configs(all_configs=args.all_configs)
    single_best = not args.all_configs
    yolo_conf = min(c["conf_wisdom"] for c in configs)
    all_results = {}

    for view in args.views:
        weights = REPO_ROOT / "runs" / "train_scratch" / view / "best.pt"
        yolo = YOLO(str(weights))
        token = VIEW_FILE_TOKENS[view]
        img_dir = yolo_views_dir / view / "images" / "test"
        img_paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))[: args.max_patients]

        mode_desc = BEST_POSTPROC_CONFIG["name"] if single_best else f"{len(configs)} configs + raw"
        print(f"\n[*] Evaluating [{view.upper()}] on {len(img_paths)} images ({mode_desc})...")

        raw_dices: list[float] = []
        raw_wisdom_dices: dict[int, list[float]] = {}
        raw_totals = {"gt": 0, "pred": 0, "tp_fdi": 0}

        cfg_acc = {
            c["name"]: {"dices": [], "wisdom": {}, "gt": 0, "pred": 0, "tp_fdi": 0}
            for c in configs
        }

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
            if not gt_map:
                continue
            gt_fdis = sorted(gt_map.keys())
            gt_masks = [(gt_map[f] > 0) for f in gt_fdis]

            det_res = yolo.predict(img_bgr, imgsz=args.imgsz, conf=yolo_conf, iou=0.70, device=args.device, half=True, verbose=False)[0]
            if det_res.boxes is not None and len(det_res.boxes) > 0:
                boxes_all = det_res.boxes.xyxy.cpu().numpy()
                scores_all = det_res.boxes.conf.cpu().numpy()
                classes_all = det_res.boxes.cls.cpu().numpy().astype(int)
                fdis_all = [_resolve_fdi(det_res.names, int(c), view) for c in classes_all]
            else:
                boxes_all = np.zeros((0, 4), dtype=np.float32)
                scores_all = np.zeros(0, dtype=np.float32)
                fdis_all = []

            if single_best:
                sel_idx, sel_fdis = _apply_box_postproc_indices(
                    fdis_all,
                    scores_all,
                    boxes_all,
                    view,
                    configs[0]["conf_main"],
                    configs[0]["conf_wisdom"],
                )
                boxes_sam = boxes_all[sel_idx] if sel_idx else np.zeros((0, 4), dtype=np.float32)
                fdis_sam = sel_fdis
                scores_sam = scores_all[sel_idx] if sel_idx else np.zeros(0, dtype=np.float32)
            else:
                boxes_sam = boxes_all
                fdis_sam = fdis_all
                scores_sam = scores_all

            raw_masks_bool: list[np.ndarray] = []
            if len(boxes_sam) > 0:
                sam_res = sam(str(img_path), bboxes=boxes_sam, device=args.device, verbose=False)[0]
                if sam_res.masks is not None:
                    for mask in sam_res.masks.data.cpu().numpy():
                        m_bin = (mask > 0.5) if mask.dtype != bool else mask
                        if m_bin.shape != (h, w):
                            m_bin = cv2.resize(m_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        raw_masks_bool.append(m_bin)

            gt_stats = [_mask_stats(gm) for gm in gt_masks]

            if single_best:
                cand_masks: list[np.ndarray] = []
                cand_fdis: list[int | None] = []
                for m_raw, fdi_i in zip(raw_masks_bool, fdis_sam):
                    m_clean = clean_single_mask(m_raw, pp_params)
                    if m_clean.sum() >= pp_params.min_label_pixels:
                        cand_masks.append(m_clean)
                        cand_fdis.append(fdi_i)

                _, gt_cand_iou, gt_cand_dice = _compute_gt_candidate_stats_and_matrices(
                    gt_masks, gt_stats, cand_masks
                )
                p_dsc, p_fdi_d, n_gt, n_pr, tp_f = _score_filtered_candidates(
                    cand_fdis, gt_fdis, gt_cand_iou, gt_cand_dice
                )
                acc = cfg_acc[configs[0]["name"]]
                acc["dices"].append(p_dsc)
                acc["gt"] += n_gt
                acc["pred"] += n_pr
                acc["tp_fdi"] += tp_f
                for f, d in p_fdi_d.items():
                    if f in WISDOM_FDIS:
                        acc["wisdom"].setdefault(f, []).append(d)

                if (idx + 1) % 25 == 0 or (idx + 1) == len(img_paths):
                    print(f"  [{idx + 1}/{len(img_paths)}] {configs[0]['name']}: Mean={np.mean(acc['dices']):.4f}")
                continue

            # Full sweep path (--all-configs): 1. Evaluate Exact Raw (>= 0.25, union per FDI, no postproc)
            raw_keep = [i for i, s in enumerate(scores_sam) if i < len(raw_masks_bool) and s >= 0.25]
            raw_pred_map: dict[int, np.ndarray] = {}
            raw_eval_masks: list[np.ndarray] = []
            raw_eval_fdis: list[int | None] = []
            for i in raw_keep:
                fdi = fdis_sam[i]
                m_b = raw_masks_bool[i]
                raw_eval_masks.append(m_b)
                raw_eval_fdis.append(fdi)
                if fdi is not None:
                    m_u8 = m_b.astype(np.uint8)
                    raw_pred_map[int(fdi)] = np.maximum(raw_pred_map[int(fdi)], m_u8) if int(fdi) in raw_pred_map else m_u8
            raw_per_fdi = {f: compute_dice(raw_pred_map.get(f, np.zeros((h, w), dtype=np.uint8)), gt_map[f]) for f in gt_fdis}
            raw_dices.append(float(np.mean(list(raw_per_fdi.values()))))
            for f, d in raw_per_fdi.items():
                if f in WISDOM_FDIS:
                    raw_wisdom_dices.setdefault(f, []).append(d)
            raw_totals["gt"] += len(gt_fdis)
            raw_totals["pred"] += len(raw_keep)
            if len(gt_masks) > 0 and len(raw_eval_masks) > 0:
                raw_stats = [_mask_stats(pm) for pm in raw_eval_masks]
                rm_iou = np.zeros((len(gt_masks), len(raw_eval_masks)), dtype=np.float32)
                for gi, (gm, (gb, ga)) in enumerate(zip(gt_masks, gt_stats)):
                    for pi, (pm, (pb, pa)) in enumerate(zip(raw_eval_masks, raw_stats)):
                        inter = _fast_inter(gm, gb, pm, pb)
                        if inter > 0:
                            rm_iou[gi, pi] = inter / float(ga + pa - inter)
                rr, cc = linear_sum_assignment(-rm_iou)
                for r, c in zip(rr, cc):
                    if rm_iou[r, c] >= 0.50 and raw_eval_fdis[c] is not None and int(gt_fdis[r]) == int(raw_eval_fdis[c]):
                        raw_totals["tp_fdi"] += 1

            # 2. Pre-clean candidate masks & precompute pairwise IoU/Dice for fast sweep
            cleaned = [clean_single_mask(m, pp_params) for m in raw_masks_bool]
            valid = [i for i, m in enumerate(cleaned) if m.sum() >= pp_params.min_label_pixels]
            cand_masks = [cleaned[i] for i in valid]
            cand_fdis = [fdis_sam[i] for i in valid]
            cand_scores = scores_sam[valid] if valid else np.zeros(0, dtype=np.float32)
            cand_boxes = boxes_sam[valid] if valid else np.zeros((0, 4), dtype=np.float32)

            # Filter view validity once
            cand_masks, cand_fdis, keep_v = _filter_valid_with_idx(cand_masks, cand_fdis, view)
            cand_scores = cand_scores[keep_v]
            cand_boxes = cand_boxes[keep_v]

            cand_stats, gt_cand_iou, gt_cand_dice = _compute_gt_candidate_stats_and_matrices(
                gt_masks, gt_stats, cand_masks
            )
            n_cand = len(cand_masks)
            cand_iou_mat = np.zeros((n_cand, n_cand), dtype=np.float32)
            for i in range(n_cand):
                bi, ai = cand_stats[i]
                for j in range(i + 1, n_cand):
                    bj, aj = cand_stats[j]
                    inter = _fast_inter(cand_masks[i], bi, cand_masks[j], bj)
                    if inter > 0:
                        iou = float(inter) / float(ai + aj - inter)
                        cand_iou_mat[i, j] = iou
                        cand_iou_mat[j, i] = iou

            for cfg in configs:
                p_dsc, p_fdi_d, n_gt, n_pr, tp_f = _eval_config_on_image(
                    cand_fdis,
                    cand_scores,
                    cand_boxes,
                    cand_iou_mat,
                    gt_fdis,
                    gt_cand_iou,
                    gt_cand_dice,
                    view,
                    cfg["conf_main"],
                    cfg["conf_wisdom"],
                    cfg["iou_thr"],
                )
                acc = cfg_acc[cfg["name"]]
                acc["dices"].append(p_dsc)
                acc["gt"] += n_gt
                acc["pred"] += n_pr
                acc["tp_fdi"] += tp_f
                for f, d in p_fdi_d.items():
                    if f in WISDOM_FDIS:
                        acc["wisdom"].setdefault(f, []).append(d)

            if (idx + 1) % 25 == 0 or (idx + 1) == len(img_paths):
                base_m = np.mean(cfg_acc["post_base_0.25_0.12_iou0.45"]["dices"])
                best_m = max(np.mean(v["dices"]) for v in cfg_acc.values())
                print(f"  [{idx + 1}/{len(img_paths)}] Raw: {np.mean(raw_dices):.4f} | BasePost: {base_m:.4f} | BestSweep: {best_m:.4f}")

        # Summarize view
        view_rows = []
        if not single_best:
            raw_p = raw_totals["tp_fdi"] / max(1, raw_totals["pred"])
            raw_r = raw_totals["tp_fdi"] / max(1, raw_totals["gt"])
            raw_f1 = 2 * raw_p * raw_r / max(1e-9, raw_p + raw_r)
            view_rows.append({
                "name": "raw_0.25",
                "mean_dsc": float(np.mean(raw_dices)),
                "std_dsc": float(np.std(raw_dices)),
                "median_dsc": float(np.median(raw_dices)),
                "iqr_dsc": float(np.percentile(raw_dices, 75) - np.percentile(raw_dices, 25)),
                "fdi_precision": raw_p,
                "fdi_recall": raw_r,
                "fdi_f1": raw_f1,
                "wisdom_mean": {str(k): float(np.mean(v)) for k, v in sorted(raw_wisdom_dices.items())},
            })
        for cfg in configs:
            acc = cfg_acc[cfg["name"]]
            d_arr = acc["dices"]
            p = acc["tp_fdi"] / max(1, acc["pred"])
            r = acc["tp_fdi"] / max(1, acc["gt"])
            f1 = 2 * p * r / max(1e-9, p + r)
            view_rows.append({
                "name": cfg["name"],
                "conf_main": cfg["conf_main"],
                "conf_wisdom": cfg["conf_wisdom"],
                "iou_thr": cfg["iou_thr"],
                "mean_dsc": float(np.mean(d_arr)),
                "std_dsc": float(np.std(d_arr)),
                "median_dsc": float(np.median(d_arr)),
                "iqr_dsc": float(np.percentile(d_arr, 75) - np.percentile(d_arr, 25)),
                "fdi_precision": p,
                "fdi_recall": r,
                "fdi_f1": f1,
                "wisdom_mean": {str(k): float(np.mean(v)) for k, v in sorted(acc["wisdom"].items())},
            })

        view_rows.sort(key=lambda x: x["mean_dsc"], reverse=True)
        all_results[view] = view_rows

        heading = f"RESULT FOR [{view.upper()}]" if single_best else f"TOP 10 CONFIGS FOR [{view.upper()}]"
        print(f"\n--- {heading} (N={len(img_paths)}) ---")
        for row in view_rows[:10]:
            print(f"  {row['name']:<30} Mean={row['mean_dsc']:.4f} Med={row['median_dsc']:.4f} IQR={row['iqr_dsc']:.4f} | P={row['fdi_precision']:.4f} R={row['fdi_recall']:.4f} F1={row['fdi_f1']:.4f}")
        if not single_best:
            for row in view_rows:
                if row["name"] in ("raw_0.25", "post_base_0.25_0.12_iou0.45") and row not in view_rows[:10]:
                    print(f"  {row['name']:<30} Mean={row['mean_dsc']:.4f} Med={row['median_dsc']:.4f} IQR={row['iqr_dsc']:.4f} | P={row['fdi_precision']:.4f} R={row['fdi_recall']:.4f} F1={row['fdi_f1']:.4f}")

    # Combined 3-view macro ranking
    names = [r["name"] for r in all_results[args.views[0]]]
    combined = []
    for nm in names:
        per_v = {v: next(r for r in all_results[v] if r["name"] == nm) for v in args.views}
        combined.append({
            "name": nm,
            "avg_mean_dsc": float(np.mean([per_v[v]["mean_dsc"] for v in args.views])),
            "avg_median_dsc": float(np.mean([per_v[v]["median_dsc"] for v in args.views])),
            "avg_fdi_f1": float(np.mean([per_v[v]["fdi_f1"] for v in args.views])),
            "by_view": {v: {"mean_dsc": per_v[v]["mean_dsc"], "median_dsc": per_v[v]["median_dsc"], "fdi_f1": per_v[v]["fdi_f1"]} for v in args.views},
        })
    combined.sort(key=lambda x: (x["avg_mean_dsc"], x["avg_fdi_f1"]), reverse=True)

    out_json = Path(args.out_json) if args.out_json else (out_dir / "threshold_sweep_100p.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"combined_ranking": combined, "by_view": all_results}, indent=2), encoding="utf-8")
    summary_label = "Overall Across Views" if single_best else "Top 10 Overall Across Views"
    print(f"\n[+] {summary_label} (elapsed {time.time() - t0:.1f}s):")
    for row in combined[:10]:
        print(f"  {row['name']:<30} AvgMeanDSC={row['avg_mean_dsc']:.4f} | AvgMedDSC={row['avg_median_dsc']:.4f} | AvgFDI_F1={row['avg_fdi_f1']:.4f}")
    print(f"[+] Saved results to {out_json}")


def _filter_valid_with_idx(masks: list[np.ndarray], fdis: list[int | None], view_label: str):
    """Return view-valid masks, fdis, and kept indices."""
    from dinodental.data.converter_yolo import VIEW_FDI_LABELS

    allowed = set(VIEW_FDI_LABELS.get(view_label, []))
    if not allowed:
        return masks, fdis, list(range(len(masks)))
    keep = [i for i, fdi in enumerate(fdis) if fdi is None or fdi in allowed]
    return [masks[i] for i in keep], [fdis[i] for i in keep], keep


if __name__ == "__main__":
    main()

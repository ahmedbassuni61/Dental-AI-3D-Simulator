#!/usr/bin/env python3
"""Sweep frozen-weight inference & post-processing settings to maximize Bitemark YOLO11m-seg accuracy.

Evaluates:
  - Strict FDI-24 (11..16, 21..26, 31..36, 41..46) across front, upper, and lower (N=100 each)
  - Strict FDI-16 (11..14, 21..24, 31..34, 41..44) on front (head-to-head vs DinoDental on teeth
    Bitemark actually targets in frontal photographs)

Sweeps non-weight levers only:
  - Input resolution: imgsz in (768, 1024, 1280)
  - Confidence thresholds: conf in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
  - Post-processing: raw native FDI dedup vs DinoDental view-validity + midline-swap + mask cleanup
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
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from compare_bitemark_yoloseg import (
    BITEMARK_FDI24_SET,
    _dedup_native_fdi24,
    _new_bucket,
    _record_fdi24_from_matrices,
    _summarize_bucket,
)
from dinodental.models.sam_segmenter import load_ultralytics_sam
from dinodental.postprocess.rules import PostProcessParams, clean_single_mask
from evaluate_mobilesam_dsc import VIEW_FILE_TOKENS, _resolve_fdi, load_gt_polygons
from sweep_postproc_thresholds import (
    _apply_box_postproc_indices,
    _compute_gt_candidate_stats_and_matrices,
    _mask_stats,
)

FRONT_FDI16_SET = {11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34, 41, 42, 43, 44}
CONF_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def _extract_full(res, h: int, w: int) -> tuple[np.ndarray, np.ndarray, list[int | None], list[np.ndarray]]:
    if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            [],
            [],
        )
    boxes = res.boxes.xyxy.cpu().numpy()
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
    n = min(len(boxes), len(scores), len(masks))
    return boxes[:n], scores[:n], fdis[:n], masks[:n]


def _score_subset_from_matrices(
    bucket: dict,
    cand_fdis: list[int | None],
    keep_idx: list[int],
    cand_fdis_override: list[int | None] | None,
    gt_fdis: list[int],
    gt_iou: np.ndarray,
    gt_dice: np.ndarray,
    allowed_set: set[int],
    elapsed_s: float,
) -> None:
    gt_rows = [i for i, f in enumerate(gt_fdis) if f in allowed_set]
    if not gt_rows:
        return
    sub_gt_fdis = [gt_fdis[i] for i in gt_rows]
    sel_cols = []
    sel_fdis: list[int | None] = []
    for pos_in_list, ci in enumerate(keep_idx):
        f_val = cand_fdis_override[pos_in_list] if cand_fdis_override is not None else cand_fdis[ci]
        if f_val is not None and int(f_val) in allowed_set:
            sel_cols.append(ci)
            sel_fdis.append(int(f_val))
    if sel_cols:
        sub_iou = gt_iou[np.ix_(gt_rows, sel_cols)]
        sub_dice = gt_dice[np.ix_(gt_rows, sel_cols)]
    else:
        sub_iou = np.zeros((len(sub_gt_fdis), 0), dtype=np.float32)
        sub_dice = np.zeros((len(sub_gt_fdis), 0), dtype=np.float32)
    _record_fdi24_from_matrices(bucket, sel_fdis, sub_gt_fdis, sub_iou, sub_dice, elapsed_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize Bitemark YOLO11m-seg inference without changing weights")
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
        default=REPO_ROOT / "runs" / "bitemark_compare" / "optimized_fdi24.json",
    )
    args = parser.parse_args()

    raw_dir = Path("/scratch/alexgp008/IOP-Compass")
    yolo_views_dir = Path("/scratch/alexgp008/yolo_views")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    bitemark = YOLO(str(args.bitemark_weights))
    sam = load_ultralytics_sam(args.sam_weights)
    pp_params = PostProcessParams()

    infer_specs: list[tuple[str, int]] = [
        ("sz768", 768),
        ("sz1024", 1024),
        ("sz1280", 1280),
    ]

    prior_results_path = REPO_ROOT / "runs" / "bitemark_compare" / "results.json"
    prior_dino = {}
    if prior_results_path.exists():
        prior_dino = json.loads(prior_results_path.read_text(encoding="utf-8"))

    results: dict[str, dict] = {}
    for view in args.views:
        token = VIEW_FILE_TOKENS[view]
        img_dir = yolo_views_dir / view / "images" / "test"
        img_paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))[: args.max_patients]

        bm_buckets: dict[str, dict] = {}
        for spec_name, _ in infer_specs:
            for mode in ("raw", "view_pp"):
                for conf_thr in CONF_GRID:
                    bm_buckets[f"{spec_name}_{mode}_c{conf_thr:.2f}"] = _new_bucket()

        front16_buckets: dict[str, dict] = {}
        dino_yolo = None
        if view == "front":
            dino_yolo = YOLO(str(REPO_ROOT / "runs" / "train_scratch" / "front" / "best.pt"))
            front16_buckets["dinodental_fdi16"] = _new_bucket()
            for spec_name, _ in infer_specs:
                for mode in ("raw", "view_pp"):
                    for conf_thr in CONF_GRID:
                        front16_buckets[f"{spec_name}_{mode}_c{conf_thr:.2f}"] = _new_bucket()

        print(f"\n[*] Optimizing Bitemark inference on [{view.upper()}] ({len(img_paths)} images)...", flush=True)
        for idx, img_path in enumerate(img_paths):
            m = re.match(r"^Patient_(\d+)_", img_path.name)
            if not m:
                continue
            pid = m.group(1)
            pd = raw_dir / f"Patient_{pid}"
            jp = next((p for p in [pd / f"IOP_{token}_{pid}.json", pd / f"IOP_{token}_RawImage_{pid}.json"] if p.exists()), None)
            if not jp:
                continue
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            gt_map = load_gt_polygons(jp, h, w)
            gt_fdis = sorted(f for f in gt_map if f in BITEMARK_FDI24_SET)
            if not gt_fdis:
                continue
            gt_masks = [(gt_map[f] > 0) for f in gt_fdis]
            gt_stats = [_mask_stats(gm) for gm in gt_masks]

            # Evaluate DinoDental on FRONT_FDI16 once for direct front comparison
            if view == "front" and dino_yolo is not None:
                t_d0 = time.perf_counter()
                det_res = dino_yolo.predict(img_bgr, imgsz=1024, conf=0.15, iou=0.70, device=args.device, half=True, verbose=False)[0]
                if det_res.boxes is not None and len(det_res.boxes) > 0:
                    bx_d = det_res.boxes.xyxy.cpu().numpy()
                    sc_d = det_res.boxes.conf.cpu().numpy()
                    fd_d = [_resolve_fdi(det_res.names, int(c), view) for c in det_res.boxes.cls.cpu().numpy().astype(int)]
                    sel_i, sel_f = _apply_box_postproc_indices(fd_d, sc_d, bx_d, view, 0.15, 0.15)
                    k24 = [(i_b, int(f_b)) for i_b, f_b in zip(sel_i, sel_f) if f_b is not None and int(f_b) in BITEMARK_FDI24_SET]
                    boxes_sam = bx_d[[p[0] for p in k24]] if k24 else np.zeros((0, 4), dtype=np.float32)
                    f24_list = [p[1] for p in k24]
                    f24_scores = [float(sc_d[p[0]]) for p in k24]
                else:
                    boxes_sam = np.zeros((0, 4), dtype=np.float32)
                    f24_list = []
                    f24_scores = []
                d_masks, d_fdis, d_scs = [], [], []
                if len(boxes_sam) > 0:
                    sres = sam(img_bgr, bboxes=boxes_sam, device=args.device, verbose=False)[0]
                    if sres.masks is not None:
                        for rm, fi, sc_i in zip(sres.masks.data.cpu().numpy(), f24_list, f24_scores):
                            mb = (rm > 0.5) if rm.dtype != bool else rm
                            if mb.shape != (h, w):
                                mb = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                            mc = clean_single_mask(mb, pp_params)
                            if mc.sum() >= pp_params.min_label_pixels:
                                d_masks.append(mc)
                                d_fdis.append(fi)
                                d_scs.append(sc_i)
                dt_d = time.perf_counter() - t_d0
                _, d_iou, d_dice = _compute_gt_candidate_stats_and_matrices(gt_masks, gt_stats, d_masks)
                _score_subset_from_matrices(
                    front16_buckets["dinodental_fdi16"],
                    d_fdis,
                    list(range(len(d_fdis))),
                    None,
                    gt_fdis,
                    d_iou,
                    d_dice,
                    FRONT_FDI16_SET,
                    dt_d,
                )
                if args.max_patients == 1:
                    df2c = {int(f): ci for ci, f in enumerate(d_fdis) if f is not None}
                    d_parts = [
                        f"{gf}:{(float(d_dice[gi, df2c[gf]]) if gf in df2c else 0.0):.2f}({d_scs[df2c[gf]]:.2f})"
                        if gf in df2c
                        else f"{gf}:MISS"
                        for gi, gf in enumerate(gt_fdis)
                    ]
                    d_24_vals = [float(d_dice[gi, df2c[gf]]) if gf in df2c else 0.0 for gi, gf in enumerate(gt_fdis)]
                    print(f"  [1-IMG {img_path.name} | DinoDental FDI-24={np.mean(d_24_vals):.4f}] " + " ".join(d_parts), flush=True)

            # Sweep Bitemark configs
            for spec_name, sz in infer_specs:
                t0 = time.perf_counter()
                res = bitemark.predict(
                    img_bgr,
                    imgsz=sz,
                    conf=0.05,
                    iou=0.70,
                    max_det=64,
                    device=args.device,
                    retina_masks=True,
                    half=True,
                    verbose=False,
                )[0]
                bx, sc, fd, mk_raw = _extract_full(res, h, w)
                dt = time.perf_counter() - t0
                _, raw_iou, raw_dice = _compute_gt_candidate_stats_and_matrices(gt_masks, gt_stats, mk_raw)
                mk_clean = [clean_single_mask(m, pp_params) for m in mk_raw]
                _, cln_iou, cln_dice = _compute_gt_candidate_stats_and_matrices(gt_masks, gt_stats, mk_clean)

                if args.max_patients == 1:
                    best_idx = _dedup_native_fdi24(fd, sc, 0.15)
                    f2c = {int(fd[ci]): ci for ci in best_idx if fd[ci] is not None}
                    parts = [
                        f"{gf}:{(float(raw_dice[gi, f2c[gf]]) if gf in f2c else 0.0):.2f}({float(sc[f2c[gf]]):.2f})"
                        if gf in f2c
                        else f"{gf}:MISS"
                        for gi, gf in enumerate(gt_fdis)
                    ]
                    print(f"  [1-IMG {img_path.name} | {spec_name} conf>=0.15] " + " ".join(parts), flush=True)

                for conf_thr in CONF_GRID:
                    raw_idx = _dedup_native_fdi24(fd, sc, conf_thr)
                    _score_subset_from_matrices(
                        bm_buckets[f"{spec_name}_raw_c{conf_thr:.2f}"],
                        fd,
                        raw_idx,
                        None,
                        gt_fdis,
                        raw_iou,
                        raw_dice,
                        BITEMARK_FDI24_SET,
                        dt,
                    )
                    pp_idx, pp_fdis = _apply_box_postproc_indices(fd, sc, bx, view, conf_thr, conf_thr)
                    _score_subset_from_matrices(
                        bm_buckets[f"{spec_name}_view_pp_c{conf_thr:.2f}"],
                        fd,
                        pp_idx,
                        [int(f) if f is not None else None for f in pp_fdis],
                        gt_fdis,
                        cln_iou,
                        cln_dice,
                        BITEMARK_FDI24_SET,
                        dt,
                    )
                    if view == "front":
                        _score_subset_from_matrices(
                            front16_buckets[f"{spec_name}_raw_c{conf_thr:.2f}"],
                            fd,
                            raw_idx,
                            None,
                            gt_fdis,
                            raw_iou,
                            raw_dice,
                            FRONT_FDI16_SET,
                            dt,
                        )
                        _score_subset_from_matrices(
                            front16_buckets[f"{spec_name}_view_pp_c{conf_thr:.2f}"],
                            fd,
                            pp_idx,
                            [int(f) if f is not None else None for f in pp_fdis],
                            gt_fdis,
                            cln_iou,
                            cln_dice,
                            FRONT_FDI16_SET,
                            dt,
                        )

            if (idx + 1) % 25 == 0 or (idx + 1) == len(img_paths):
                best_k = max(bm_buckets, key=lambda k: np.mean(bm_buckets[k]["f24_dsc"]) if bm_buckets[k]["f24_dsc"] else 0.0)
                print(
                    f"  [{idx + 1}/{len(img_paths)}] Current best Bitemark ({best_k}): FDI-24 DSC={np.mean(bm_buckets[best_k]['f24_dsc']):.4f}",
                    flush=True,
                )

        summaries = {k: _summarize_bucket(b) for k, b in bm_buckets.items()}
        ranked = sorted(summaries.items(), key=lambda kv: kv[1]["fdi24"]["mean_dsc"], reverse=True)
        view_entry = {
            "best_bitemark_config": ranked[0][0],
            "best_bitemark": ranked[0][1],
            "top5_bitemark": [{k: v} for k, v in ranked[:5]],
            "all_bitemark": summaries,
            "dinodental_fdi24": prior_dino.get(view, {}).get("dinodental_yolo26m_sam2t_1024"),
        }
        if view == "front":
            f16_sum = {k: _summarize_bucket(b) for k, b in front16_buckets.items() if k != "dinodental_fdi16"}
            f16_ranked = sorted(f16_sum.items(), key=lambda kv: kv[1]["fdi24"]["mean_dsc"], reverse=True)
            view_entry["front_fdi16"] = {
                "dinodental": _summarize_bucket(front16_buckets["dinodental_fdi16"]),
                "best_bitemark_config": f16_ranked[0][0],
                "best_bitemark": f16_ranked[0][1],
                "top5_bitemark": [{k: v} for k, v in f16_ranked[:5]],
            }
        results[view] = view_entry
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

        best_name, best_val = ranked[0]
        print(f"\n--- VIEW: {view.upper()} BEST FROZEN BITEMARK (STRICT FDI-24) ---", flush=True)
        print(
            f"  Best Bitemark [{best_name}]: DSC={best_val['fdi24']['mean_dsc']:.4f} | Med={best_val['fdi24']['median_dsc']:.4f} | F1={best_val['fdi24']['fdi_f1']:.4f} | P={best_val['fdi24']['fdi_p']:.4f} R={best_val['fdi24']['fdi_r']:.4f} | Matched={best_val['matched_mean_dsc']:.4f}",
            flush=True,
        )
        if view_entry["dinodental_fdi24"]:
            dd = view_entry["dinodental_fdi24"]
            print(
                f"  DinoDental (unmodified):       DSC={dd['fdi24']['mean_dsc']:.4f} | Med={dd['fdi24']['median_dsc']:.4f} | F1={dd['fdi24']['fdi_f1']:.4f} | P={dd['fdi24']['fdi_p']:.4f} R={dd['fdi24']['fdi_r']:.4f} | Matched={dd['matched_mean_dsc']:.4f}",
                flush=True,
            )
        if view == "front":
            f16 = view_entry["front_fdi16"]
            print(
                f"  [FRONT FDI-16 (x1-x4)] Best Bitemark [{f16['best_bitemark_config']}]: DSC={f16['best_bitemark']['fdi24']['mean_dsc']:.4f} F1={f16['best_bitemark']['fdi24']['fdi_f1']:.4f} | DinoDental: DSC={f16['dinodental']['fdi24']['mean_dsc']:.4f} F1={f16['dinodental']['fdi24']['fdi_f1']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

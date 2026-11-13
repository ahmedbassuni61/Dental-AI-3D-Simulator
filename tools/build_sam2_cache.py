#!/usr/bin/env python3
"""Build leak-free top-left letterboxed (<=1024) image & polygon cache for SAM 2.1 on IOP-Compass.

Splits are extracted strictly from the existing YOLO views directory
(train / val / test) with explicit zero-overlap assertions so hold-out test
patients never enter caching calibration, training, or validation selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dinodental.data.adapter import parse_annotation

VIEW_TO_RAW_TOKEN: dict[str, str] = {
    "front": "Center",
    "upper": "Upper",
    "lower": "Down",
    "left": "Left",
    "right": "Right",
}

VALID_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def extract_patient_id_from_name(filename: str) -> str | None:
    """Extract canonical Patient_<digits> identifier from an image filename."""
    m = re.match(r"^(Patient_\d+)_", filename)
    return m.group(1) if m else None


def discover_yolo_splits(
    yolo_views_dir: Path,
    ref_views: tuple[str, ...] = ("lower", "front", "upper"),
) -> dict[str, list[str]]:
    """Collect canonical disjoint train/val/test Patient_* IDs from yolo_views."""
    split_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for split in ("train", "val", "test"):
        for view in ref_views:
            img_dir = yolo_views_dir / view / "images" / split
            if not img_dir.exists():
                continue
            for p in img_dir.iterdir():
                if p.suffix.lower() not in VALID_IMAGE_EXTS:
                    continue
                pid = extract_patient_id_from_name(p.name)
                if pid is not None:
                    split_sets[split].add(pid)

    overlap_tv = split_sets["train"] & split_sets["val"]
    overlap_tt = split_sets["train"] & split_sets["test"]
    overlap_vt = split_sets["val"] & split_sets["test"]
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "Patient leakage detected across yolo_views splits! "
            f"train&val={len(overlap_tv)}, train&test={len(overlap_tt)}, val&test={len(overlap_vt)}"
        )

    return {k: sorted(v, key=lambda s: int(s.split("_")[1])) for k, v in split_sets.items()}


def resolve_raw_view_files(raw_dir: Path, patient_id: str, view: str) -> tuple[Path | None, Path | None]:
    """Locate the raw image and JSON annotation files for (patient_id, view)."""
    if view not in VIEW_TO_RAW_TOKEN:
        raise ValueError(f"Unsupported view={view!r}; expected one of {sorted(VIEW_TO_RAW_TOKEN)}")
    token = VIEW_TO_RAW_TOKEN[view]
    num_id = patient_id.split("_", 1)[1] if "_" in patient_id else patient_id
    p_dir = raw_dir / patient_id
    if not p_dir.is_dir():
        return None, None

    json_candidates = [
        p_dir / f"IOP_{token}_{num_id}.json",
        p_dir / f"IOP_{token}_RawImage_{num_id}.json",
    ]
    json_path = next((p for p in json_candidates if p.exists()), None)
    if json_path is None:
        glob_jsons = sorted(p_dir.glob(f"IOP_{token}_*.json"))
        json_path = glob_jsons[0] if glob_jsons else None

    img_path: Path | None = None
    for ext in VALID_IMAGE_EXTS:
        for stem in (f"IOP_{token}_{num_id}", f"IOP_{token}_RawImage_{num_id}"):
            cand = p_dir / f"{stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is not None:
            break
    if img_path is None:
        for ext in VALID_IMAGE_EXTS:
            matches = sorted(p_dir.glob(f"IOP_{token}_*{ext}"))
            if matches:
                img_path = matches[0]
                break

    return img_path, json_path


def compute_top_left_letterbox_size(orig_w: int, orig_h: int, target_size: int = 1024) -> tuple[int, int]:
    """Compute Ultralytics LetterBox(auto=False, center=False) unpadded (nw, nh)."""
    ratio = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
    nw = max(1, int(round(orig_w * ratio)))
    nh = max(1, int(round(orig_h * ratio)))
    return min(nw, target_size), min(nh, target_size)


def scale_instances_to_resized(
    instances: list[Any],
    orig_w: int,
    orig_h: int,
    nw: int,
    nh: int,
) -> list[dict[str, Any]]:
    """Scale tooth contour polygons and recompute tight XYXY boxes in (nw, nh) coordinates."""
    sx = float(nw) / float(orig_w)
    sy = float(nh) / float(orig_h)
    scaled: list[dict[str, Any]] = []

    for inst in instances:
        raw_contours = getattr(inst, "contours", []) or []
        scaled_polys: list[list[list[float]]] = []
        xs_all: list[float] = []
        ys_all: list[float] = []

        for contour in raw_contours:
            if len(contour) < 3:
                continue
            poly: list[list[float]] = []
            for pt in contour:
                px = max(0.0, min(float(nw), float(pt[0]) * sx))
                py = max(0.0, min(float(nh), float(pt[1]) * sy))
                poly.append([round(px, 2), round(py, 2)])
                xs_all.append(px)
                ys_all.append(py)
            if len(poly) >= 3:
                scaled_polys.append(poly)

        if not scaled_polys or not xs_all or not ys_all:
            continue

        x1 = float(min(xs_all))
        y1 = float(min(ys_all))
        x2 = float(max(xs_all))
        y2 = float(max(ys_all))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            continue

        scaled.append(
            {
                "fdi": getattr(inst, "fdi", None),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "polygons": scaled_polys,
            }
        )
    return scaled


def _process_one_sample(
    patient_id: str,
    view: str,
    split: str,
    raw_dir: Path,
    out_dir: Path,
    target_size: int,
    jpeg_quality: int,
    overwrite: bool,
) -> tuple[dict[str, Any] | None, str]:
    sample_id = f"{patient_id}_{view}"
    img_out = out_dir / split / "images" / f"{sample_id}.jpg"
    lbl_out = out_dir / split / "labels" / f"{sample_id}.json"

    if not overwrite and img_out.exists() and lbl_out.exists():
        try:
            rec = json.loads(lbl_out.read_text(encoding="utf-8"))
            if rec.get("instances"):
                return {
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "view": view,
                    "image_rel": f"{split}/images/{sample_id}.jpg",
                    "label_rel": f"{split}/labels/{sample_id}.json",
                    "resized_w": rec["resized_w"],
                    "resized_h": rec["resized_h"],
                    "num_instances": len(rec["instances"]),
                }, "cached"
        except Exception:
            pass

    img_path, json_path = resolve_raw_view_files(raw_dir, patient_id, view)
    if img_path is None or json_path is None:
        return None, "missing_file"

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None, "unreadable_image"

    orig_h, orig_w = img_bgr.shape[:2]
    _, _, instances = parse_annotation(json_path)
    nw, nh = compute_top_left_letterbox_size(orig_w, orig_h, target_size=target_size)
    scaled_instances = scale_instances_to_resized(instances, orig_w, orig_h, nw, nh)
    if not scaled_instances:
        return None, "empty_annotations"

    interp = cv2.INTER_AREA if (nw < orig_w or nh < orig_h) else cv2.INTER_LINEAR
    resized_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=interp)

    img_out.parent.mkdir(parents=True, exist_ok=True)
    lbl_out.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(img_out), resized_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        return None, "write_error"

    payload = {
        "sample_id": sample_id,
        "patient_id": patient_id,
        "view": view,
        "orig_h": int(orig_h),
        "orig_w": int(orig_w),
        "resized_h": int(nh),
        "resized_w": int(nw),
        "target_size": int(target_size),
        "instances": scaled_instances,
    }
    lbl_out.write_text(json.dumps(payload), encoding="utf-8")

    return {
        "sample_id": sample_id,
        "patient_id": patient_id,
        "view": view,
        "image_rel": f"{split}/images/{sample_id}.jpg",
        "label_rel": f"{split}/labels/{sample_id}.json",
        "resized_w": int(nw),
        "resized_h": int(nh),
        "num_instances": len(scaled_instances),
    }, "built"


def _sha1_list(items: list[str]) -> str:
    return hashlib.sha1("\n".join(items).encode("utf-8")).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build <=1024 cached SAM2 dataset from IOP-Compass.")
    parser.add_argument("--raw-dir", type=Path, default=Path("/scratch/alexgp008/IOP-Compass"))
    parser.add_argument("--yolo-views-dir", type=Path, default=Path("/scratch/alexgp008/yolo_views"))
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/alexgp008/sam2_cache_1024"))
    parser.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    parser.add_argument(
        "--train-views",
        nargs="+",
        choices=list(VIEW_TO_RAW_TOKEN),
        default=["front", "upper", "lower", "left", "right"],
    )
    parser.add_argument(
        "--val-views",
        nargs="+",
        choices=list(VIEW_TO_RAW_TOKEN),
        default=["upper", "lower", "front"],
    )
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--jpeg-quality", type=int, default=98)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-patients", type=int, default=None, help="Cap patients per split for fast smoke tests.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    splits = discover_yolo_splits(args.yolo_views_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Secondary safety assertion before touching raw pixels
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    assert len(train_set & test_set) == 0, "Test patient leaked into train!"
    assert len(val_set & test_set) == 0, "Test patient leaked into val!"
    assert len(train_set & val_set) == 0, "Val patient leaked into train!"

    manifest = {
        "raw_dir": str(args.raw_dir),
        "yolo_views_dir": str(args.yolo_views_dir),
        "imgsz": args.imgsz,
        "counts": {k: len(v) for k, v in splits.items()},
        "sha1": {k: _sha1_list(v) for k, v in splits.items()},
        "splits": splits,
    }
    (args.out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[+] Disjoint splits verified: train={len(splits['train'])} "
        f"val={len(splits['val'])} holdout_test={len(splits['test'])}"
    )

    for split in args.splits:
        patients = splits[split]
        if args.max_patients is not None:
            patients = patients[: args.max_patients]
        views = args.train_views if split == "train" else args.val_views

        tasks = [(pid, v) for pid in patients for v in views]
        index_rows: list[dict[str, Any]] = []
        status_counts: dict[str, int] = {}

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [
                pool.submit(
                    _process_one_sample,
                    pid,
                    view,
                    split,
                    args.raw_dir,
                    args.out_dir,
                    args.imgsz,
                    args.jpeg_quality,
                    args.overwrite,
                )
                for pid, view in tasks
            ]
            for i, fut in enumerate(as_completed(futs), 1):
                row, status = fut.result()
                status_counts[status] = status_counts.get(status, 0) + 1
                if row is not None:
                    index_rows.append(row)
                if i % 500 == 0 or i == len(tasks):
                    print(f"    [{split}] {i}/{len(tasks)} done | statuses={status_counts}")

        index_rows.sort(key=lambda r: (int(r["patient_id"].split("_")[1]), r["view"]))
        # Assert no hold-out test patient appears in built index
        built_pids = {r["patient_id"] for r in index_rows}
        assert len(built_pids & test_set) == 0, f"CRITICAL: Test patient found in {split} index!"

        index_path = args.out_dir / f"{split}_index.json"
        index_path.write_text(json.dumps(index_rows, indent=2), encoding="utf-8")
        total_inst = sum(r["num_instances"] for r in index_rows)
        print(
            f"[+] Wrote {index_path}: {len(index_rows)} images, {total_inst} teeth "
            f"({time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()

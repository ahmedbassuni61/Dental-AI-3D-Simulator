#!/usr/bin/env python3
"""CLI utility to prepare IOP-Compass dataset into patient-disjoint YOLO format (unified or 4-view)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import yaml

# Ensure dinodental package can be imported regardless of execution cwd or PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tqdm import tqdm

from dinodental.data.adapter import load_dataset_config, discover_patient
from dinodental.data.converter_yolo import (
    ALL_FDI_LABELS,
    VIEW_FDI_LABELS,
    VIEW_FDI_TO_CLASS,
    export_image_to_yolo,
)
from dinodental.data.manifest import build_manifest
from dinodental.data.splits import create_patient_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Convert IOP-Compass dataset to YOLO format")
    parser.add_argument("--raw-dir", type=str, required=True, help="Directory containing Patient_* folders")
    parser.add_argument("--output-dir", type=str, default="data/yolo_unified", help="Output directory for YOLO dataset")
    parser.add_argument("--view-mode", choices=["unified", "views", "both"], default="unified",
                        help="unified (32 classes), views (4 separate 16-class sets: front, upper, lower, right), or both")
    parser.add_argument("--config", type=str, default="configs/dataset_iop_compass.yaml", help="Dataset config path")
    parser.add_argument("--task", choices=["detect", "segment"], default="detect", help="detect (bboxes) or segment (polygons)")
    parser.add_argument("--views", nargs="*", default=None, help="Optional subset of views to convert")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for patient splits")
    parser.add_argument("--n-train", type=int, default=800, help="Number of train patients (default: 800 for 80% split)")
    parser.add_argument("--n-val", type=int, default=100, help="Number of validation patients (default: 100 for 10% split)")
    parser.add_argument("--n-test", type=int, default=100, help="Number of test patients (default: 100 for 10% split)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads for image processing (default: 4)")
    parser.add_argument("--skip-lateral", action="store_true", help="Skip left and right lateral views for maximum speed (pure symlinks)")
    parser.add_argument("--max-patients", type=int, default=None, help="Optional maximum number of patients to convert (e.g. 10)")
    return parser.parse_args()


def export_view_yaml(out_view_dir: Path, view_key: str):
    """Write view-specific data.yaml with 16 classes."""
    fdis = VIEW_FDI_LABELS[view_key]
    yaml_data = {
        "path": str(out_view_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: str(fdi) for i, fdi in enumerate(fdis)},
    }
    with open(out_view_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_data, f, sort_keys=False)


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    cfg_path = Path(args.config).resolve()

    # Auto-resolve nested directories or Kaggle input if raw_dir doesn't contain Patient_*
    if not list(raw_dir.glob("Patient_*")):
        nested = sorted(list(raw_dir.rglob("Patient_*")))
        if nested:
            raw_dir = nested[0].parent
            print(f"[*] Auto-detected nested IOP-Compass folder at: {raw_dir}")
        elif Path("/kaggle/input").exists():
            kaggle_found = sorted(list(Path("/kaggle/input").rglob("Patient_*")))
            if kaggle_found:
                raw_dir = kaggle_found[0].parent
                print(f"[*] Auto-detected IOP-Compass dataset in Kaggle input: {raw_dir}")

    config = load_dataset_config(cfg_path) if cfg_path.exists() else None

    print(f"[*] Scanning IOP-Compass patients in: {raw_dir}")
    manifest = build_manifest(raw_dir, config=config)
    print(f"[+] Found {len(manifest.patients)} patients, {manifest.total_images} valid images, {manifest.total_teeth} teeth.")

    if not manifest.patients:
        print("[!] No patient directories found. Please verify the --raw-dir path.")
        sys.exit(1)

    patient_keys = manifest.patient_keys
    if args.max_patients and args.max_patients > 0:
        patient_keys = patient_keys[:args.max_patients]
        print(f"[*] Limiting conversion to first {len(patient_keys)} patients (--max-patients {args.max_patients}).")

    # Patient-disjoint splits (defaults to 800 Train / 100 Val / 100 Test)
    splits = create_patient_splits(
        patient_keys,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
    )
    print(f"[+] Splits: Train={len(splits.train_patients)}, Val={len(splits.val_patients)}, Test={len(splits.test_patients)}")

    is_seg = (args.task == "segment")
    run_unified = args.view_mode in ("unified", "both")
    run_views = args.view_mode in ("views", "both")

    def process_patient(pkey: str):
        prec = manifest.patients[pkey]
        split_name = splits.get_split_name(pkey)

        for view_label, im_rec in prec.images.items():
            if args.skip_lateral and view_label in ("left_buccal", "right_buccal", "Left", "Right", "left", "right"):
                continue
            if args.views and view_label not in args.views:
                continue
            if not im_rec.is_complete:
                continue

            # 1. Unified 32-class export
            if run_unified:
                img_dir = out_dir / "images" / split_name
                lbl_dir = out_dir / "labels" / split_name
                export_image_to_yolo(
                    rec=im_rec,
                    images_dir=img_dir,
                    labels_dir=lbl_dir,
                    is_segmentation=is_seg,
                )

            # 2. View-specific export (front, upper, lower, right + left-mirror)
            if run_views:
                views_base = out_dir if args.view_mode == "views" else (out_dir.parent / "yolo_views")

                # Map clinical view label to canonical 4-view key
                if view_label in ("frontal", "front", "Center"):
                    v_key = "front"
                    export_image_to_yolo(
                        rec=im_rec,
                        images_dir=views_base / v_key / "images" / split_name,
                        labels_dir=views_base / v_key / "labels" / split_name,
                        is_segmentation=is_seg,
                        fdi_map=VIEW_FDI_TO_CLASS["front"],
                    )
                elif view_label in ("upper_occlusal", "upper", "Upper"):
                    v_key = "upper"
                    export_image_to_yolo(
                        rec=im_rec,
                        images_dir=views_base / v_key / "images" / split_name,
                        labels_dir=views_base / v_key / "labels" / split_name,
                        is_segmentation=is_seg,
                        fdi_map=VIEW_FDI_TO_CLASS["upper"],
                    )
                elif view_label in ("lower_occlusal", "lower", "Down"):
                    v_key = "lower"
                    export_image_to_yolo(
                        rec=im_rec,
                        images_dir=views_base / v_key / "images" / split_name,
                        labels_dir=views_base / v_key / "labels" / split_name,
                        is_segmentation=is_seg,
                        fdi_map=VIEW_FDI_TO_CLASS["lower"],
                    )
                elif view_label in ("right_buccal", "right", "Right"):
                    v_key = "right"
                    export_image_to_yolo(
                        rec=im_rec,
                        images_dir=views_base / v_key / "images" / split_name,
                        labels_dir=views_base / v_key / "labels" / split_name,
                        is_segmentation=is_seg,
                        fdi_map=VIEW_FDI_TO_CLASS["right"],
                    )
                elif view_label in ("left_buccal", "left", "Left"):
                    # Left buccal view is horizontally mirrored and remapped to right buccal
                    v_key = "right"
                    export_image_to_yolo(
                        rec=im_rec,
                        images_dir=views_base / v_key / "images" / split_name,
                        labels_dir=views_base / v_key / "labels" / split_name,
                        is_segmentation=is_seg,
                        mirror_horizontal=True,
                        fdi_map=VIEW_FDI_TO_CLASS["right"],
                    )

    # Process all selected patients (multi-threaded across CPU cores)
    print(f"[*] Converting to YOLO format (mode: {args.view_mode}, task: {args.task}, workers: {args.workers})...")
    if args.workers and args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(tqdm(pool.map(process_patient, patient_keys), total=len(patient_keys), desc="Converting patients"))
    else:
        for pkey in tqdm(patient_keys, desc="Converting patients"):
            process_patient(pkey)

    # Write out YOLO dataset config data.yaml for unified
    if run_unified:
        dataset_yaml = out_dir / "data.yaml"
        yaml_data = {
            "path": str(out_dir),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {i: str(fdi) for i, fdi in enumerate(ALL_FDI_LABELS)},
        }
        with open(dataset_yaml, "w", encoding="utf-8") as f:
            yaml.safe_dump(yaml_data, f, sort_keys=False)
        print(f"[+] Unified YOLO data config written to: {dataset_yaml}")

    # Write out YOLO dataset config data.yaml for each view
    if run_views:
        views_base = out_dir if args.view_mode == "views" else (out_dir.parent / "yolo_views")
        views_to_export = ("front", "upper", "lower") if args.skip_lateral else ("front", "upper", "lower", "right")
        for v_key in views_to_export:
            v_dir = views_base / v_key
            v_dir.mkdir(parents=True, exist_ok=True)
            export_view_yaml(v_dir, v_key)
            print(f"[+] YOLO data config written for {v_key}: {v_dir / 'data.yaml'}")

    print(f"[+] Dataset preparation completed successfully.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CLI utility to prepare IOP-Compass dataset into patient-disjoint YOLO format."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure dinodental package can be imported regardless of execution cwd or PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tqdm import tqdm

from dinodental.data.adapter import load_dataset_config, discover_patient
from dinodental.data.converter_yolo import export_image_to_yolo
from dinodental.data.manifest import build_manifest
from dinodental.data.splits import create_patient_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Convert IOP-Compass dataset to YOLO format")
    parser.add_argument("--raw-dir", type=str, required=True, help="Directory containing Patient_* folders")
    parser.add_argument("--output-dir", type=str, default="data/yolo_unified", help="Output directory for YOLO dataset")
    parser.add_argument("--config", type=str, default="configs/dataset_iop_compass.yaml", help="Dataset config path")
    parser.add_argument("--task", choices=["detect", "segment"], default="detect", help="detect (bboxes) or segment (polygons)")
    parser.add_argument("--views", nargs="*", default=None, help="Optional subset of views to convert")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for patient splits")
    parser.add_argument("--n-train", type=int, default=700, help="Number of train patients")
    parser.add_argument("--n-val", type=int, default=200, help="Number of validation patients")
    parser.add_argument("--n-test", type=int, default=100, help="Number of test patients")
    parser.add_argument("--max-patients", type=int, default=None, help="Optional maximum number of patients to convert (e.g. 10)")
    return parser.parse_args()


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    cfg_path = Path(args.config).resolve()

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

    # Patient-disjoint splits
    splits = create_patient_splits(
        patient_keys,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
    )
    print(f"[+] Splits: Train={len(splits.train_patients)}, Val={len(splits.val_patients)}, Test={len(splits.test_patients)}")

    is_seg = (args.task == "segment")

    # Process all selected patients
    print(f"[*] Converting to YOLO format ({args.task})...")
    for pkey in tqdm(patient_keys, desc="Converting patients"):
        prec = manifest.patients[pkey]
        split_name = splits.get_split_name(pkey)
        img_dir = out_dir / "images" / split_name
        lbl_dir = out_dir / "labels" / split_name

        for view_label, im_rec in prec.images.items():
            if args.views and view_label not in args.views:
                continue
            if not im_rec.is_complete:
                continue

            export_image_to_yolo(
                rec=im_rec,
                images_dir=img_dir,
                labels_dir=lbl_dir,
                is_segmentation=is_seg,
            )

    # Write out YOLO dataset config data.yaml
    import yaml
    from dinodental.data.converter_yolo import ALL_FDI_LABELS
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

    print(f"[+] Dataset successfully created at: {out_dir}")
    print(f"[+] YOLO data config written to: {dataset_yaml}")


if __name__ == "__main__":
    main()

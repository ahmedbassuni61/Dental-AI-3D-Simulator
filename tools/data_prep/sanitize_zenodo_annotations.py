#!/usr/bin/env python3
"""
Sanitize Zenodo Caries COCO Annotations.
1. Merges 'd' (deciduous, id=1) and 'D' (permanent, id=2) into a single binary category 'caries' (id=1).
2. Fixes the '"ignore": "0"' bug where string '0' evaluates to True in Python,
   causing MMDetection to skip all annotations.
3. Saves sanitized JSONs to target output directory (default: /kaggle/working/caries_coco or ./data/caries_coco).
"""

import argparse
import json
import os
from pathlib import Path


def sanitize_annotations(input_dir=None, output_dir=None, merge_classes=True):
    possible_roots = [
        Path('/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'),
        Path('/kaggle/input/caries-dataset/Benchmarking Dataset'),
        Path('./data/caries/Benchmarking Dataset'),
        Path('./data/caries'),
        Path.home() / 'data' / 'caries',
        Path.home() / 'data' / 'caries' / 'Benchmarking Dataset',
    ]
    if input_dir:
        dataset_root = Path(input_dir).resolve()
    else:
        dataset_root = next((p.resolve() for p in possible_roots if p.exists()), possible_roots[0])

    if output_dir is None:
        output_dir = "/kaggle/working/caries_coco" if os.path.exists("/kaggle/working") else "./data/caries_coco"

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    splits = ["train", "valid", "test"]
    sanitized_files = {}

    for split in splits:
        # Flexible multi-candidate lookup (handles with/without 'Benchmarking Dataset' / 'coco')
        candidates = [
            dataset_root / split / "coco" / f"{split}.json",
            dataset_root / "Benchmarking Dataset" / split / "coco" / f"{split}.json",
            dataset_root / split / f"{split}.json",
            dataset_root / "Benchmarking Dataset" / split / f"{split}.json",
            dataset_root / f"{split}.json",
        ]
        found = [c for c in candidates if c.exists()]
        if not found:
            globbed = list(dataset_root.glob(f"**/{split}.json"))
            if globbed:
                found = [globbed[0]]

        if not found:
            print(f"[!] Notice: split file for '{split}' does not exist under {dataset_root}.")
            continue

        json_file = found[0]
        print(f"🔧 Sanitizing & consolidating {split} from {json_file}...")
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        fixed_count = 0
        merged_count = 0
        for ann in data.get("annotations", []):
            if "ignore" in ann:
                if isinstance(ann["ignore"], str) or ann["ignore"] == "0":
                    ann["ignore"] = int(ann["ignore"])
                    fixed_count += 1
            if "iscrowd" in ann and isinstance(ann["iscrowd"], str):
                ann["iscrowd"] = int(ann["iscrowd"])

            if merge_classes:
                # Merge 'd' (1) and 'D' (2) into single class 'caries' (1)
                if "category_id" in ann and ann["category_id"] in [1, 2]:
                    if ann["category_id"] == 2:
                        merged_count += 1
                    ann["category_id"] = 1

        if merge_classes:
            data["categories"] = [
                {"id": 1, "name": "caries", "supercategory": "caries"}
            ]

        dest_file = out_path / f"{split}.json"
        with open(dest_file, "w", encoding="utf-8") as f:
            json.dump(data, f)

        if split == "valid":
            with open(out_path / "val.json", "w", encoding="utf-8") as f:
                json.dump(data, f)
            with open(out_path / "val_clean.json", "w", encoding="utf-8") as f:
                json.dump(data, f)
        elif split == "train":
            with open(out_path / "train_clean.json", "w", encoding="utf-8") as f:
                json.dump(data, f)
        elif split == "test":
            with open(out_path / "test_clean.json", "w", encoding="utf-8") as f:
                json.dump(data, f)

        print(f"  ✅ Fixed {fixed_count} annotations, merged {merged_count} 'D' into 'caries' -> Saved to {dest_file}")
        sanitized_files[split] = dest_file.as_posix()

    print(f"\n🎉 Sanitization complete! Unified 1-class JSONs available in {out_path}")
    return sanitized_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sanitize Zenodo Caries Annotations to COCO format.")
    parser.add_argument("--input-dir", type=str, default=None, help="Root path of raw Zenodo caries dataset.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output path for sanitized COCO JSONs.")
    parser.add_argument("--no-merge", action="store_true", help="Do not merge 'd' and 'D' classes.")
    args = parser.parse_args()

    sanitize_annotations(input_dir=args.input_dir, output_dir=args.output_dir, merge_classes=not args.no_merge)

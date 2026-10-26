#!/usr/bin/env python3
"""
Sanitize Zenodo Caries COCO Annotations.
1. Merges 'd' (deciduous, id=1) and 'D' (permanent, id=2) into a single binary category 'caries' (id=1).
2. Fixes the '"ignore": "0"' bug where string '0' evaluates to True in Python,
   causing MMDetection to skip all annotations.
3. Saves sanitized JSONs to /kaggle/working/caries_coco/
"""

import json
import os
from pathlib import Path


def sanitize_annotations(input_dir=None, output_dir="/kaggle/working/caries_coco", merge_classes=True):
    possible_roots = [
        Path('/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'),
        Path('/kaggle/input/caries-dataset/Benchmarking Dataset'),
    ]
    if input_dir:
        dataset_root = Path(input_dir)
    else:
        dataset_root = next((p for p in possible_roots if p.exists()), possible_roots[0])

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    splits = ["train", "valid", "test"]
    sanitized_files = {}

    for split in splits:
        json_file = dataset_root / split / "coco" / f"{split}.json"
        if not json_file.exists():
            print(f"[!] Notice: {json_file} does not exist.")
            continue

        print(f"🔧 Sanitizing & consolidating {split}.json from {json_file}...")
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
    sanitize_annotations()

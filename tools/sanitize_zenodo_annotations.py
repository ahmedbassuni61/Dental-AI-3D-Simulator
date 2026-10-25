#!/usr/bin/env python3
"""
Sanitize Zenodo Caries COCO Annotations.
Fixes the notorious '"ignore": "0"' bug where string '0' evaluates to True in Python,
causing MMDetection to skip all annotations.
Saves sanitized JSONs to /kaggle/working/caries_coco/
"""

import json
import os
from pathlib import Path


def sanitize_annotations(input_dir=None, output_dir="/kaggle/working/caries_coco"):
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
            print(f"[!] Warning: {json_file} does not exist.")
            continue

        print(f"🔧 Sanitizing {split}.json from {json_file}...")
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        fixed_count = 0
        for ann in data.get("annotations", []):
            # Fix 'ignore': '0' -> 0
            if "ignore" in ann:
                if isinstance(ann["ignore"], str):
                    ann["ignore"] = int(ann["ignore"])
                    fixed_count += 1
                elif ann["ignore"] == "0":
                    ann["ignore"] = 0
                    fixed_count += 1

            # Ensure iscrowd is int
            if "iscrowd" in ann and isinstance(ann["iscrowd"], str):
                ann["iscrowd"] = int(ann["iscrowd"])

        dest_file = out_path / f"{split}.json"
        with open(dest_file, "w", encoding="utf-8") as f:
            json.dump(data, f)

        print(f"  ✅ Fixed {fixed_count} annotations in {split}.json -> Saved to {dest_file}")
        sanitized_files[split] = dest_file.as_posix()

    return sanitized_files


if __name__ == "__main__":
    sanitize_annotations()

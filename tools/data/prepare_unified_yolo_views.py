#!/usr/bin/env python3
"""Build unified 32-class multi-view dataset from front, upper, and lower views.

- Symlinks images from front, upper, and lower
- Copies front and upper labels directly (classes 0-15 match unified 32-class mapping)
- Remaps lower labels with exact formula: class_id = 31 - class_id (FDI 48..38 -> classes 31..16)
- Generates data.yaml with all 32 classes
"""

import os
from pathlib import Path
import shutil
import sys
import yaml

FDI_NAMES_32 = {
    0: '18', 1: '17', 2: '16', 3: '15', 4: '14', 5: '13', 6: '12', 7: '11',
    8: '21', 9: '22', 10: '23', 11: '24', 12: '25', 13: '26', 14: '27', 15: '28',
    16: '38', 17: '37', 18: '36', 19: '35', 20: '34', 21: '33', 22: '32', 23: '31',
    24: '41', 25: '42', 26: '43', 27: '44', 28: '45', 29: '46', 30: '47', 31: '48',
}


def build_unified_dataset(
    source_root: str = "/scratch/alexgp008/yolo_views",
    target_root: str = "/scratch/alexgp008/yolo_unified",
):
    source_root = Path(source_root)
    target_root = Path(target_root)

    print(f"[+] Creating unified 32-class dataset at: {target_root}")
    for split in ["train", "val"]:
        (target_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (target_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    views = ["front", "upper", "lower"]
    stats = {v: {"train": 0, "val": 0} for v in views}

    for view in views:
        view_dir = source_root / view
        if not view_dir.exists():
            print(f"[!] Warning: View dir not found: {view_dir}")
            continue

        for split in ["train", "val"]:
            img_dir = view_dir / "images" / split
            lbl_dir = view_dir / "labels" / split
            if not img_dir.exists():
                continue

            for img_path in img_dir.glob("*.*"):
                if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                    continue

                # Target image symlink
                dest_img = target_root / "images" / split / img_path.name
                if dest_img.exists() or dest_img.is_symlink():
                    dest_img.unlink()
                dest_img.symlink_to(img_path)

                # Target label
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                dest_lbl = target_root / "labels" / split / f"{img_path.stem}.txt"

                if not lbl_path.exists():
                    # Empty background label
                    dest_lbl.write_text("")
                else:
                    lines = lbl_path.read_text().strip().splitlines()
                    out_lines = []
                    for line in lines:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        cls_id = int(parts[0])
                        coords = parts[1:]

                        if view == "lower":
                            # Remap lower local class (0..15) -> unified (31..16)
                            # FDI 48 (idx 0) -> idx 31, FDI 38 (idx 15) -> idx 16
                            remapped_cls = 31 - cls_id
                        else:
                            # Front and Upper are already on classes 0..15 or 0..31
                            remapped_cls = cls_id

                        out_lines.append(f"{remapped_cls} " + " ".join(coords))

                    dest_lbl.write_text("\n".join(out_lines) + "\n")

                stats[view][split] += 1

    print("\n[+] Dataset compilation complete! Image counts:")
    total_train = 0
    total_val = 0
    for v in views:
        t, val = stats[v]["train"], stats[v]["val"]
        total_train += t
        total_val += val
        print(f"  - {v.upper():<7}: {t:>4} train, {val:>4} val")
    print(f"  ================================")
    print(f"  - TOTAL  : {total_train:>4} train, {total_val:>4} val\n")

    # Generate data.yaml
    data_yaml = {
        "path": str(target_root),
        "train": "images/train",
        "val": "images/val",
        "names": FDI_NAMES_32,
    }

    yaml_path = target_root / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    print(f"[+] Wrote dataset config to: {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "/scratch/alexgp008/yolo_views"
    dst = sys.argv[2] if len(sys.argv) > 2 else "/scratch/alexgp008/yolo_unified"
    build_unified_dataset(src, dst)

#!/usr/bin/env python3
"""High-speed multi-view dataset compiler for DinoDental YOLO."""

import os
from pathlib import Path
import shutil
import sys
import yaml


def process_split(split, src_root, dst_root):
    views = ["front", "upper", "lower"]
    dst_img_dir = dst_root / "images" / split
    dst_lbl_dir = dst_root / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for view in views:
        img_dir = src_root / view / "images" / split
        lbl_dir = src_root / view / "labels" / split
        if not img_dir.exists():
            continue

        entries = list(os.scandir(img_dir))
        for entry in entries:
            if not entry.name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            # Symlink image
            src_img_path = entry.path
            dst_img_path = dst_img_dir / entry.name
            if not dst_img_path.exists():
                try:
                    os.symlink(src_img_path, dst_img_path)
                except FileExistsError:
                    pass

            # Label processing
            stem = entry.name.rsplit(".", 1)[0]
            src_lbl_path = lbl_dir / f"{stem}.txt"
            dst_lbl_path = dst_lbl_dir / f"{stem}.txt"

            if dst_lbl_path.exists():
                count += 1
                continue

            if not src_lbl_path.exists():
                dst_lbl_path.touch()
            elif view == "lower":
                # Remap: class = 31 - class
                with open(src_lbl_path, "r", encoding="utf-8") as f_in, open(dst_lbl_path, "w", encoding="utf-8") as f_out:
                    for line in f_in:
                        parts = line.strip().split()
                        if parts:
                            cls_id = int(parts[0])
                            parts[0] = str(31 - cls_id)
                            f_out.write(" ".join(parts) + "\n")
            else:
                # Symlink label for front and upper (instantaneous!)
                try:
                    os.symlink(src_lbl_path, dst_lbl_path)
                except FileExistsError:
                    pass

            count += 1
    return count


def main():
    src_root = Path(sys.argv[1] if len(sys.argv) > 1 else "/scratch/alexgp008/yolo_views")
    dst_root = Path(sys.argv[2] if len(sys.argv) > 2 else "/scratch/alexgp008/yolo_unified")

    print(f"[+] Fast unifying {src_root} -> {dst_root}...")
    n_train = process_split("train", src_root, dst_root)
    n_val = process_split("val", src_root, dst_root)

    print(f"[+] Finished: {n_train} train images, {n_val} val images (Total: {n_train + n_val})")

    # Generate data.yaml
    names_32 = {
        0: '18', 1: '17', 2: '16', 3: '15', 4: '14', 5: '13', 6: '12', 7: '11',
        8: '21', 9: '22', 10: '23', 11: '24', 12: '25', 13: '26', 14: '27', 15: '28',
        16: '38', 17: '37', 18: '36', 19: '35', 20: '34', 21: '33', 22: '32', 23: '31',
        24: '41', 25: '42', 26: '43', 27: '44', 28: '45', 29: '46', 30: '47', 31: '48',
    }
    cfg = {
        "path": str(dst_root),
        "train": "images/train",
        "val": "images/val",
        "names": names_32,
    }
    with open(dst_root / "data.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"[+] Saved {dst_root / 'data.yaml'} ✅")


if __name__ == "__main__":
    main()

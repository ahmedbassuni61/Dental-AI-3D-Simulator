#!/usr/bin/env python3
"""
Convert AlphaDent dataset from 9-class YOLO-seg format to 4-class YOLO-seg format.

Consolidates:
- Class 0: Abrasion -> 0 (Abrasion)
- Class 1: Filling  -> 1 (Filling)
- Class 2: Crown    -> 2 (Crown)
- Classes 3..8: Caries 1..6 -> 3 (Caries)

Usage:
    python tools/convert_alphadent_yolo.py \
        --alphadent-dir /kaggle/input/competitions/alpha-dent/AlphaDent \
        --out-dir /kaggle/working/data/alphadent_yolo_4cls
"""

import argparse
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from tqdm import tqdm

MAP_9_TO_4 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3, 8: 3}
CLASS_NAMES_4 = ["Abrasion", "Filling", "Crown", "Caries"]


def resolve_split_dirs(base_dir: Path, split_name: str) -> tuple[Path | None, Path | None]:
    img_candidates = [
        base_dir / "images" / split_name,
        base_dir / "images" / ("valid" if split_name == "val" else split_name),
    ]
    lbl_candidates = [
        base_dir / "labels" / split_name,
        base_dir / "labels" / ("valid" if split_name == "val" else split_name),
    ]
    img_dir = next((p for p in img_candidates if p.exists()), None)
    lbl_dir = next((p for p in lbl_candidates if p.exists()), None)
    return img_dir, lbl_dir


def process_file_pair(img_file: Path, src_lbl_dir: Path, dst_img_dir: Path, dst_lbl_dir: Path):
    dst_img = dst_img_dir / img_file.name
    if not dst_img.exists():
        try:
            os.symlink(img_file.resolve(), dst_img)
        except OSError:
            shutil.copy2(img_file, dst_img)

    lbl_file = src_lbl_dir / f"{img_file.stem}.txt"
    dst_lbl = dst_lbl_dir / f"{img_file.stem}.txt"
    if lbl_file.exists():
        converted_lines = []
        with open(lbl_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 7:
                    try:
                        orig_cls = int(parts[0])
                        new_cls = MAP_9_TO_4.get(orig_cls, -1)
                        if new_cls >= 0:
                            converted_lines.append(f"{new_cls} " + " ".join(parts[1:]) + "\n")
                    except ValueError:
                        continue
        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.writelines(converted_lines)
    else:
        dst_lbl.touch(exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Convert AlphaDent to 4-class YOLO segmentation format")
    parser.add_argument("--alphadent-dir", type=str, required=True, help="Path to raw AlphaDent root")
    parser.add_argument("--out-dir", type=str, default="data/alphadent_yolo_4cls", help="Output directory")
    parser.add_argument("--workers", type=int, default=8, help="Worker threads")
    args = parser.parse_args()

    alpha_dir = Path(args.alphadent_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_img_dir, train_lbl_dir = resolve_split_dirs(alpha_dir, "train")
    val_img_dir, val_lbl_dir = resolve_split_dirs(alpha_dir, "val")

    if not train_img_dir or not val_img_dir:
        raise FileNotFoundError(f"Could not locate train/val splits inside {alpha_dir}")

    for split_name, src_imgs, src_lbls in [("train", train_img_dir, train_lbl_dir), ("val", val_img_dir, val_lbl_dir)]:
        dst_img_dir = out_dir / "images" / split_name
        dst_lbl_dir = out_dir / "labels" / split_name
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        img_files = []
        for ext in img_extensions:
            img_files.extend(list(src_imgs.glob(ext)))
        img_files = sorted(img_files)

        print(f"[*] Processing {len(img_files)} {split_name} files...")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(process_file_pair, f, src_lbls, dst_img_dir, dst_lbl_dir) for f in img_files]
            for _ in tqdm(futures, desc=f"Converting {split_name}"):
                _.result()

    data_yaml_path = out_dir / "data.yaml"
    data_yaml_content = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(CLASS_NAMES_4)},
        "nc": len(CLASS_NAMES_4),
    }

    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml_content, f, sort_keys=False)

    print(f"✅ Successfully converted AlphaDent to YOLO segmentation format at: {out_dir}")
    print(f"   data.yaml: {data_yaml_path}")


if __name__ == "__main__":
    main()

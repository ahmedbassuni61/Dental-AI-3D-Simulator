#!/usr/bin/env python3
"""High-Speed Multi-View Dataset Compiler & Label Verifier for DinoDental YOLO.

Compiles perspective-specific intraoral photographic datasets (front, upper, lower)
into a unified 32-class FDI permanent dentition dataset for single-model YOLO26/MoLoRA training.

Key features:
1. Fast image linking with automatic fallback (symlink -> hardlink -> copy) for Linux and Windows.
2. Canonical 32-class FDI taxonomy remapping:
   - Frontal view (32 classes): mapped 1-to-1 (classes 0..31).
   - Upper occlusal view (16 maxillary classes): mapped directly to classes 0..15 (FDI 18..28).
   - Lower occlusal view (16 mandibular classes): remapped via `class_id = 31 - class_id`,
     correctly placing FDI 48..41 at 31..24 and FDI 31..38 at 23..16.
3. Multi-view label integrity audit:
   - Validates class IDs within [0, 31].
   - Validates normalized bounding box coordinates within [0.0, 1.0].
   - Prints full clinical odontogram distribution across all 4 quadrants and third molars.
4. Generates standard Ultralytics `data.yaml` configuration.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Optional, Sequence, Tuple
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Canonical 32 FDI Tooth Names (0-indexed)
FDI_NAMES_32: Dict[int, str] = {
    0: "18", 1: "17", 2: "16", 3: "15", 4: "14", 5: "13", 6: "12", 7: "11",
    8: "21", 9: "22", 10: "23", 11: "24", 12: "25", 13: "26", 14: "27", 15: "28",
    16: "38", 17: "37", 18: "36", 19: "35", 20: "34", 21: "33", 22: "32", 23: "31",
    24: "41", 25: "42", 26: "43", 27: "44", 28: "45", 29: "46", 30: "47", 31: "48",
}

WISDOM_INDICES = [0, 15, 16, 31]  # FDI 18, 28, 38, 48
VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def link_or_copy_file(src: Path, dst: Path, mode: str = "auto") -> str:
    """Link or copy file based on mode, with robust cross-platform fallbacks."""
    if dst.exists():
        return "exists"

    dst.parent.mkdir(parents=True, exist_ok=True)

    if mode == "copy":
        shutil.copy2(src, dst)
        return "copied"

    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlinked"
        except OSError:
            shutil.copy2(src, dst)
            return "copied_fallback"

    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return "symlinked"
        except OSError:
            shutil.copy2(src, dst)
            return "copied_fallback"

    # 'auto' mode: try symlink first, then hardlink, then copy
    try:
        os.symlink(src, dst)
        return "symlinked"
    except OSError:
        try:
            os.link(src, dst)
            return "hardlinked"
        except OSError:
            shutil.copy2(src, dst)
            return "copied"


def verify_label_file(
    lbl_path: Path,
    class_counts: Dict[int, int],
    errors: List[str],
) -> int:
    """Audit single YOLO label file for coordinate and class integrity."""
    if not lbl_path.exists():
        return 0

    valid_instances = 0
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            parts = line.strip().split()
            if not parts:
                continue

            try:
                cls_id = int(parts[0])
            except ValueError:
                errors.append(f"{lbl_path.name}:{line_num}: invalid class '{parts[0]}'")
                continue

            if cls_id < 0 or cls_id > 31:
                errors.append(f"{lbl_path.name}:{line_num}: class {cls_id} out of bounds [0, 31]")
                continue

            if len(parts) >= 5:
                try:
                    coords = [float(x) for x in parts[1:5]]
                    xc, yc, w, h = coords
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                        errors.append(f"{lbl_path.name}:{line_num}: invalid bbox coordinates ({xc}, {yc}, {w}, {h})")
                except ValueError:
                    errors.append(f"{lbl_path.name}:{line_num}: malformed float coordinates")

            class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
            valid_instances += 1

    return valid_instances


def print_odontogram_audit(class_counts: Dict[int, int], split: str):
    """Print clinical odontogram representation of class distributions."""
    print(f"\n--- Clinical 32-Class FDI Distribution Audit: [{split.upper()}] ---")
    
    # Upper arch: 18..11 (Q1), 21..28 (Q2)
    upper_q1 = [f"{FDI_NAMES_32[i]}:{class_counts.get(i, 0)}" for i in range(8)]
    upper_q2 = [f"{FDI_NAMES_32[i]}:{class_counts.get(i, 0)}" for i in range(8, 16)]
    
    # Lower arch: 48..41 (Q4), 31..38 (Q3)
    lower_q4 = [f"{FDI_NAMES_32[i]}:{class_counts.get(i, 0)}" for i in range(31, 23, -1)]
    lower_q3 = [f"{FDI_NAMES_32[i]}:{class_counts.get(i, 0)}" for i in range(23, 15, -1)]

    print("Upper Arch (Q1 | Q2):")
    print("  " + "  ".join(upper_q1) + "  |  " + "  ".join(upper_q2))
    print("Lower Arch (Q4 | Q3):")
    print("  " + "  ".join(lower_q4) + "  |  " + "  ".join(lower_q3))

    wisdom_total = sum(class_counts.get(i, 0) for i in WISDOM_INDICES)
    total_teeth = sum(class_counts.values())
    pct = (wisdom_total / total_teeth * 100.0) if total_teeth > 0 else 0.0
    print(f"Total Teeth: {total_teeth:,} | Third Molars (18/28/38/48): {wisdom_total:,} ({pct:.2f}%)\n")


def process_split(
    split: str,
    src_root: Path,
    dst_root: Path,
    views: Sequence[str] = ("front", "upper", "lower"),
    link_mode: str = "auto",
    verify: bool = True,
) -> Tuple[int, int]:
    """Compile and verify images and labels for a single split."""
    dst_img_dir = dst_root / "images" / split
    dst_lbl_dir = dst_root / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    img_count = 0
    inst_count = 0
    class_counts: Dict[int, int] = {i: 0 for i in range(32)}
    errors: List[str] = []

    for view in views:
        img_dir = src_root / view / "images" / split
        lbl_dir = src_root / view / "labels" / split
        if not img_dir.exists():
            continue

        entries = sorted(os.scandir(img_dir), key=lambda e: e.name)
        for entry in entries:
            ext = os.path.splitext(entry.name)[1].lower()
            if ext not in VALID_IMG_EXTS:
                continue

            src_img_path = Path(entry.path)
            dst_img_path = dst_img_dir / entry.name

            link_or_copy_file(src_img_path, dst_img_path, mode=link_mode)
            img_count += 1

            stem = os.path.splitext(entry.name)[0]
            src_lbl_path = lbl_dir / f"{stem}.txt"
            dst_lbl_path = dst_lbl_dir / f"{stem}.txt"

            if not dst_lbl_path.exists():
                if not src_lbl_path.exists():
                    # Empty background annotation
                    dst_lbl_path.touch()
                elif view == "lower":
                    # Remap lower local class (0..15) -> unified 32-class (31..16)
                    # FDI 48 (idx 0) -> idx 31, FDI 38 (idx 15) -> idx 16
                    with open(src_lbl_path, "r", encoding="utf-8") as f_in, open(
                        dst_lbl_path, "w", encoding="utf-8"
                    ) as f_out:
                        for line in f_in:
                            parts = line.strip().split()
                            if parts:
                                try:
                                    cls_id = int(parts[0])
                                    parts[0] = str(31 - cls_id)
                                    f_out.write(" ".join(parts) + "\n")
                                except ValueError:
                                    continue
                else:
                    # Front (0..31) and Upper (0..15) map directly
                    link_or_copy_file(src_lbl_path, dst_lbl_path, mode=link_mode)

            if verify:
                n = verify_label_file(dst_lbl_path, class_counts, errors)
                inst_count += n

    if verify:
        print_odontogram_audit(class_counts, split)
        if errors:
            print(f"[!] Warning: Found {len(errors)} label integrity issues in split [{split}]:")
            for err in errors[:5]:
                print(f"    - {err}")
            if len(errors) > 5:
                print(f"    ... and {len(errors) - 5} more.")

    return img_count, inst_count


def compile_unified_dataset(
    src_root: Path,
    dst_root: Path,
    splits: Sequence[str] = ("train", "val", "test"),
    views: Sequence[str] = ("front", "upper", "lower"),
    link_mode: str = "auto",
    verify: bool = True,
) -> Path:
    """Orchestrate multi-view dataset unification and produce data.yaml."""
    src_root = Path(src_root).resolve()
    dst_root = Path(dst_root).resolve()

    print("=" * 75)
    print("      DinoDental Multi-View Dataset Compiler & FDI Verifier")
    print(f"      Source Views:  {src_root}")
    print(f"      Target Unified:{dst_root}")
    print(f"      Views:         {', '.join(views)}")
    print(f"      Splits:        {', '.join(splits)}")
    print(f"      Link Mode:     {link_mode}")
    print("=" * 75)

    dst_root.mkdir(parents=True, exist_ok=True)
    summary = {}

    for split in splits:
        # Check if source split exists in at least one view
        split_exists = any((src_root / v / "images" / split).exists() for v in views)
        if not split_exists:
            print(f"[*] Skipping non-existent split: [{split}]")
            continue

        n_img, n_inst = process_split(
            split=split,
            src_root=src_root,
            dst_root=dst_root,
            views=views,
            link_mode=link_mode,
            verify=verify,
        )
        summary[split] = (n_img, n_inst)
        print(f"[+] Split [{split}]: {n_img:,} images, {n_inst:,} tooth instances compiled.")

    # Write data.yaml configuration
    data_yaml_path = dst_root / "data.yaml"
    cfg = {
        "path": str(dst_root),
        "train": "images/train",
        "val": "images/val",
        "nc": 32,
        "names": FDI_NAMES_32,
    }
    if "test" in summary and summary["test"][0] > 0:
        cfg["test"] = "images/test"

    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"\n[+] Generated valid dataset configuration: {data_yaml_path} ✅")
    return data_yaml_path


def main():
    parser = argparse.ArgumentParser(description="High-Speed Multi-View Dataset Compiler for DinoDental YOLO")
    parser.add_argument(
        "--src-root",
        type=str,
        default=None,
        help="Source directory containing front/, upper/, lower/ view folders",
    )
    parser.add_argument(
        "--dst-root",
        type=str,
        default=None,
        help="Destination directory for unified 32-class dataset",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Dataset splits to process (default: train val test)",
    )
    parser.add_argument(
        "--link-mode",
        choices=["auto", "symlink", "hardlink", "copy"],
        default="auto",
        help="File linking strategy (default: auto)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable clinical label auditing",
    )
    args = parser.parse_args()

    # Search paths if not specified
    if args.src_root:
        src = Path(args.src_root)
    else:
        candidates = [
            Path("/scratch/alexgp008/yolo_views"),
            REPO_ROOT / "data" / "yolo_views",
            Path("data/yolo_views"),
        ]
        src = next((c for c in candidates if c.exists()), candidates[0])

    if args.dst_root:
        dst = Path(args.dst_root)
    else:
        candidates = [
            Path("/scratch/alexgp008/yolo_unified"),
            REPO_ROOT / "data" / "yolo_unified",
            Path("data/yolo_unified"),
        ]
        dst = candidates[0] if Path("/scratch/alexgp008").exists() else candidates[1]

    compile_unified_dataset(
        src_root=src,
        dst_root=dst,
        splits=args.splits,
        link_mode=args.link_mode,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()

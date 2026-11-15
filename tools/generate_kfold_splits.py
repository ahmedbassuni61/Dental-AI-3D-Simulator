#!/usr/bin/env python3
"""Generate patient-disjoint 5-Fold Cross-Validation splits for IOP-Compass YOLO views.

- 1,000 patients total across IOP-Compass.
- Exactly 100 patients strictly held out as a blind test cohort (from existing test split).
- Remaining 900 patients partitioned into 5 patient-disjoint folds (720 train / 180 val each).
- Pure text-file manifests with absolute image paths (ZERO image duplication / zero quota waste).
- Automatic generation of data_fold_<k>.yaml for each fold and view (upper, lower, front).
"""

import argparse
import json
import random
import re
from pathlib import Path

FDI_NAMES_BY_VIEW = {
    "upper": {
        0: "18", 1: "17", 2: "16", 3: "15", 4: "14", 5: "13", 6: "12", 7: "11",
        8: "21", 9: "22", 10: "23", 11: "24", 12: "25", 13: "26", 14: "27", 15: "28"
    },
    "lower": {
        0: "48", 1: "47", 2: "46", 3: "45", 4: "44", 5: "43", 6: "42", 7: "41",
        8: "31", 9: "32", 10: "33", 11: "34", 12: "35", 13: "36", 14: "37", 15: "38"
    },
    "front": {
        0: "18", 1: "17", 2: "16", 3: "15", 4: "14", 5: "13", 6: "12", 7: "11",
        8: "21", 9: "22", 10: "23", 11: "24", 12: "25", 13: "26", 14: "27", 15: "28",
        16: "38", 17: "37", 18: "36", 19: "35", 20: "34", 21: "33", 22: "32", 23: "31",
        24: "41", 25: "42", 26: "43", 27: "44", 28: "45", 29: "46", 30: "47", 31: "48"
    }
}


def build_kfold_splits(
    yolo_views_dir: Path = Path("/scratch/alexgp008/yolo_views"),
    out_dir: Path = Path("/scratch/alexgp008/yolo_views/kfold"),
    n_splits: int = 5,
    seed: int = 42,
):
    print("=" * 80)
    print("   Generating Patient-Disjoint 5-Fold Cross-Validation Splits")
    print(f"   Views Source: {yolo_views_dir}")
    print(f"   Splits Target: {out_dir}")
    print(f"   Folds: {n_splits} | Random Seed: {seed}")
    print("=" * 80)

    out_dir.mkdir(parents=True, exist_ok=True)
    views = ["upper", "lower", "front"]

    # 1. Map all patient image files per view
    # Structure: patient_images[view][patient_id] = Path
    patient_images = {v: {} for v in views}
    test_patients_set = set()

    for view in views:
        view_dir = yolo_views_dir / view / "images"
        for split in ["train", "val", "test"]:
            split_dir = view_dir / split
            if not split_dir.exists():
                continue
            for img_path in sorted(list(split_dir.glob("*.png")) + list(split_dir.glob("*.jpg"))):
                m = re.match(r"^Patient_(\d+)_", img_path.name)
                if not m:
                    continue
                pid = int(m.group(1))
                patient_images[view][pid] = img_path
                if split == "test":
                    test_patients_set.add(pid)

    all_pids = sorted(list(patient_images["upper"].keys()))
    print(f"[+] Total unique patients detected: {len(all_pids)}")
    print(f"[+] Established holdout test cohort: {len(test_patients_set)} patients")

    # Verify all views have images for these patients
    for view in views:
        missing = set(all_pids) - set(patient_images[view].keys())
        if missing:
            print(f"[!] Warning: View {view} is missing {len(missing)} patients!")

    # 2. Extract the 900 training/validation patients
    train_val_pids = sorted([p for p in all_pids if p not in test_patients_set])
    print(f"[+] Train/Val candidate cohort: {len(train_val_pids)} patients")

    # 3. Deterministic shuffle for k-fold partition
    rng = random.Random(seed)
    shuffled_pids = list(train_val_pids)
    rng.shuffle(shuffled_pids)

    # 4. Partition into n_splits folds
    fold_size = len(shuffled_pids) // n_splits
    remainder = len(shuffled_pids) % n_splits

    fold_val_pids = []
    start_idx = 0
    for k in range(n_splits):
        # distribute remainder across early folds if any
        current_fold_size = fold_size + (1 if k < remainder else 0)
        val_slice = shuffled_pids[start_idx : start_idx + current_fold_size]
        fold_val_pids.append(sorted(val_slice))
        start_idx += current_fold_size

    # Verify patient disjointness
    all_val_union = set()
    for k, val_p in enumerate(fold_val_pids):
        assert len(all_val_union.intersection(set(val_p))) == 0, f"Overlap detected in fold {k}!"
        all_val_union.update(val_p)
    assert all_val_union == set(train_val_pids), "Fold union does not match train_val pool!"
    print(f"[+] Verified: All {len(train_val_pids)} patients partitioned into {n_splits} disjoint folds.")

    manifest = {
        "n_splits": n_splits,
        "seed": seed,
        "total_patients": len(all_pids),
        "test_count": len(test_patients_set),
        "test_patients": sorted(list(test_patients_set)),
        "folds": {}
    }

    # 5. Write text manifests and YAML configurations per view and fold
    for view in views:
        view_out = out_dir / view
        view_out.mkdir(parents=True, exist_ok=True)

        # 5a. Write test.txt
        test_txt_path = view_out / "test.txt"
        test_img_lines = [str(patient_images[view][pid]) for pid in sorted(list(test_patients_set)) if pid in patient_images[view]]
        test_txt_path.write_text("\n".join(test_img_lines) + "\n", encoding="utf-8")
        print(f"[+] [{view.upper()}] Wrote test manifest: {test_txt_path} ({len(test_img_lines)} images)")

        # 5b. Write each fold's train.txt, val.txt, and data_fold_<k>.yaml
        for k in range(n_splits):
            val_pids = set(fold_val_pids[k])
            train_pids = [p for p in train_val_pids if p not in val_pids]

            val_img_lines = [str(patient_images[view][pid]) for pid in sorted(list(val_pids)) if pid in patient_images[view]]
            train_img_lines = [str(patient_images[view][pid]) for pid in sorted(train_pids) if pid in patient_images[view]]

            train_txt_path = view_out / f"fold_{k}_train.txt"
            val_txt_path = view_out / f"fold_{k}_val.txt"

            train_txt_path.write_text("\n".join(train_img_lines) + "\n", encoding="utf-8")
            val_txt_path.write_text("\n".join(val_img_lines) + "\n", encoding="utf-8")

            yaml_path = view_out / f"data_fold_{k}.yaml"
            yaml_content = [
                f"# DinoDental 5-Fold Cross-Validation Config: View [{view.upper()}] - Fold {k}",
                f"train: {train_txt_path.as_posix()}",
                f"val: {val_txt_path.as_posix()}",
                f"test: {test_txt_path.as_posix()}",
                f"names:",
            ]
            for cls_idx, fdi_str in sorted(FDI_NAMES_BY_VIEW[view].items()):
                yaml_content.append(f"  {cls_idx}: '{fdi_str}'")

            yaml_path.write_text("\n".join(yaml_content) + "\n", encoding="utf-8")

            if view == "upper":
                manifest["folds"][f"fold_{k}"] = {
                    "train_count": len(train_pids),
                    "val_count": len(val_pids),
                    "val_patients": sorted(list(val_pids)),
                }

    # 6. Save manifest JSON
    manifest_path = out_dir / "splits_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[+] Manifest saved: {manifest_path}")
    print("[+] All 5-Fold split manifests and YAML files generated successfully!\n")


def main():
    parser = argparse.ArgumentParser(description="Generate 5-Fold Cross-Validation splits for YOLO views")
    parser.add_argument("--yolo-dir", type=Path, default=Path("/scratch/alexgp008/yolo_views"), help="YOLO views root")
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/alexgp008/yolo_views/kfold"), help="Output splits root")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of folds")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed")
    args = parser.parse_args()

    build_kfold_splits(
        yolo_views_dir=args.yolo_dir,
        out_dir=args.out_dir,
        n_splits=args.n_splits,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Convert AlphaDent dataset from YOLO-seg format (.txt) to:
1. COCO Instance Segmentation format (.json) for MMDetection
2. Multi-Label Classification format (.json) for MMPreTrain

Supports directory layouts with train/valid or train/val.
"""

import argparse
import json
import os
import sys
from glob import glob
from pathlib import Path
from PIL import Image

ALPHADENT_CLASSES_9 = [
    'Abrasion',        # 0
    'Filling',         # 1
    'Crown',           # 2
    'Caries 1 class',  # 3
    'Caries 2 class',  # 4
    'Caries 3 class',  # 5
    'Caries 4 class',  # 6
    'Caries 5 class',  # 7
    'Caries 6 class',  # 8
]

ALPHADENT_CLASSES_4 = [
    'Abrasion',        # 0
    'Filling',         # 1
    'Crown',           # 2
    'Caries',          # 3 (Classes 3-8 consolidated)
]

MAP_9_TO_4 = {
    0: 0,  # Abrasion -> Abrasion
    1: 1,  # Filling -> Filling
    2: 2,  # Crown -> Crown
    3: 3,  # Caries 1 -> Caries
    4: 3,  # Caries 2 -> Caries
    5: 3,  # Caries 3 -> Caries
    6: 3,  # Caries 4 -> Caries
    7: 3,  # Caries 5 -> Caries
    8: 3,  # Caries 6 -> Caries
}

# Alias for backwards compatibility
ALPHADENT_CLASSES = ALPHADENT_CLASSES_9


def compute_polygon_area(xs, ys):
    """Compute polygon area using the Shoelace formula."""
    n = len(xs)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j]
        area -= xs[j] * ys[i]
    return abs(area) / 2.0


def parse_yolo_seg_line(line, width, height, num_classes=9):
    """
    Parse a single line from a YOLO segmentation file.
    Format: class_id x1 y1 x2 y2 x3 y3 ... (coordinates normalized to [0, 1])
    Returns: category_id, polygon [x1, y1, ...], bbox [x, y, w, h], area
    """
    tokens = line.strip().split()
    if len(tokens) < 7:  # At least class_id + 3 points (6 coordinates)
        return None

    try:
        class_id = int(tokens[0])
    except ValueError:
        return None

    if num_classes == 4:
        class_id = MAP_9_TO_4.get(class_id, -1)
        if class_id == -1:
            return None

    coords = [float(val) for val in tokens[1:]]
    if len(coords) % 2 != 0:
        return None

    xs = []
    ys = []
    polygon = []
    for i in range(0, len(coords), 2):
        x = max(0.0, min(float(width), coords[i] * width))
        y = max(0.0, min(float(height), coords[i + 1] * height))
        xs.append(x)
        ys.append(y)
        polygon.extend([round(x, 2), round(y, 2)])

    if len(xs) < 3:
        return None

    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)
    bbox_w = max(0.0, x_max - x_min)
    bbox_h = max(0.0, y_max - y_min)

    area = compute_polygon_area(xs, ys)
    if area <= 0:
        area = bbox_w * bbox_h

    bbox = [round(x_min, 2), round(y_min, 2), round(bbox_w, 2), round(bbox_h, 2)]
    return {
        'category_id': class_id,
        'segmentation': [polygon],
        'bbox': bbox,
        'area': round(area, 2)
    }


def convert_split(img_dir, lbl_dir, split_name, coco_img_prefix="", num_classes=9):
    """
    Convert a single split (train, valid, or test) to COCO & multi-label formats.
    """
    classes = ALPHADENT_CLASSES_4 if num_classes == 4 else ALPHADENT_CLASSES_9

    img_extensions = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
    img_files = []
    for ext in img_extensions:
        img_files.extend(glob(os.path.join(img_dir, ext)))
    img_files = sorted(img_files)

    coco_images = []
    coco_annotations = []
    multilabel_data = []

    ann_id_counter = 1

    for img_id, img_path in enumerate(img_files, start=1):
        file_name = os.path.basename(img_path)
        base_name = os.path.splitext(file_name)[0]

        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except Exception as e:
            print(f"[Warning] Failed to read {img_path}: {e}")
            continue

        coco_img_entry = {
            'id': img_id,
            'file_name': file_name if not coco_img_prefix else os.path.join(coco_img_prefix, file_name),
            'width': w,
            'height': h
        }
        coco_images.append(coco_img_entry)

        # Look for label file
        lbl_file = os.path.join(lbl_dir, f"{base_name}.txt") if lbl_dir else None
        classes_present = set()

        if lbl_file and os.path.exists(lbl_file):
            with open(lbl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parsed = parse_yolo_seg_line(line, w, h, num_classes=num_classes)
                    if parsed is None:
                        continue
                    cat_id = parsed['category_id']
                    if cat_id < 0 or cat_id >= len(classes):
                        continue

                    classes_present.add(cat_id)
                    coco_ann_entry = {
                        'id': ann_id_counter,
                        'image_id': img_id,
                        'category_id': cat_id,
                        'segmentation': parsed['segmentation'],
                        'bbox': parsed['bbox'],
                        'area': parsed['area'],
                        'iscrowd': 0
                    }
                    coco_annotations.append(coco_ann_entry)
                    ann_id_counter += 1

        multilabel_entry = {
            'img_path': file_name if not coco_img_prefix else os.path.join(coco_img_prefix, file_name),
            'gt_label': sorted(list(classes_present))
        }
        multilabel_data.append(multilabel_entry)

    categories = [
        {'id': i, 'name': name, 'supercategory': 'tooth_pathology'}
        for i, name in enumerate(classes)
    ]

    coco_dict = {
        'info': {
            'description': f'AlphaDent {split_name} ({num_classes}-Class) COCO Dataset',
            'version': '1.0',
            'year': 2026,
        },
        'licenses': [],
        'images': coco_images,
        'annotations': coco_annotations,
        'categories': categories
    }

    multilabel_dict = {
        'metainfo': {
            'classes': classes
        },
        'data_list': multilabel_data
    }

    return coco_dict, multilabel_dict


def main():
    parser = argparse.ArgumentParser(description="Convert AlphaDent YOLO format to COCO and Multi-label JSON")
    parser.add_argument('--alphadent-dir', type=str, required=True,
                        help="Root folder of AlphaDent containing images/ and labels/")
    parser.add_argument('--coco-out-dir', type=str, default="./data/alphadent_coco",
                        help="Output directory for COCO detection annotations")
    parser.add_argument('--cls-out-dir', type=str, default="./data/alphadent_cls",
                        help="Output directory for classification annotations")
    parser.add_argument('--num-classes', type=int, choices=[4, 9], default=9,
                        help="Number of classes: 9 (default) or 4 (consolidated caries)")
    parser.add_argument('--include-test', action='store_true',
                        help="Also generate metadata for the test split if present")
    args = parser.parse_args()

    root = Path(args.alphadent_dir)
    if not root.exists():
        print(f"Error: AlphaDent root directory {root} does not exist.")
        sys.exit(1)

    coco_out = Path(args.coco_out_dir)
    cls_out = Path(args.cls_out_dir)
    (coco_out / 'annotations').mkdir(parents=True, exist_ok=True)
    (cls_out / 'annotations').mkdir(parents=True, exist_ok=True)

    # Detect valid vs val folder
    valid_img_name = 'valid' if (root / 'images' / 'valid').exists() else 'val'
    valid_lbl_name = 'valid' if (root / 'labels' / 'valid').exists() else 'val'

    splits = [
        ('train', root / 'images' / 'train', root / 'labels' / 'train', 'train'),
        ('val', root / 'images' / valid_img_name, root / 'labels' / valid_lbl_name, valid_img_name),
    ]

    if args.include_test and (root / 'images' / 'test').exists():
        test_lbl = (root / 'labels' / 'test') if (root / 'labels' / 'test').exists() else None
        splits.append(('test', root / 'images' / 'test', test_lbl, 'test'))

    print(f"=== Converting AlphaDent Dataset ({args.num_classes} Classes) from: {root} ===")
    print(f"Target classes: {ALPHADENT_CLASSES_4 if args.num_classes == 4 else ALPHADENT_CLASSES_9}")
    print(f"Detected valid image directory: images/{valid_img_name}")
    print(f"Detected valid label directory: labels/{valid_lbl_name}")

    for split_tag, img_dir, lbl_dir, folder_name in splits:
        if not img_dir.exists():
            print(f"[Warning] Image directory {img_dir} does not exist. Skipping {split_tag}.")
            continue

        lbl_dir_str = str(lbl_dir) if lbl_dir and lbl_dir.exists() else None
        print(f"\nProcessing split: {split_tag} (images: {img_dir}, labels: {lbl_dir_str})...")

        coco_data, cls_data = convert_split(str(img_dir), lbl_dir_str, split_tag, num_classes=args.num_classes)

        # Write COCO JSON
        coco_json_path = coco_out / 'annotations' / f'instances_{split_tag}.json'
        with open(coco_json_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, ensure_ascii=False)
        print(f"  -> Wrote COCO JSON: {coco_json_path}")
        print(f"     Images: {len(coco_data['images'])}, Annotations: {len(coco_data['annotations'])}")

        # Write Classification JSON
        cls_json_path = cls_out / 'annotations' / f'{split_tag}.json'
        with open(cls_json_path, 'w', encoding='utf-8') as f:
            json.dump(cls_data, f, ensure_ascii=False)
        print(f"  -> Wrote Classification JSON: {cls_json_path}")
        print(f"     Samples: {len(cls_data['data_list'])}")

    print("\n[Success] Dataset conversion complete!")
    print(f"COCO annotations located at: {coco_out / 'annotations'}")
    print(f"Classification annotations located at: {cls_out / 'annotations'}")


if __name__ == '__main__':
    main()

"""Converter from IOP-Compass annotations to YOLO detection and segmentation format."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .adapter import ImageRecord, PatientRecord, ToothInstance

# 32 permanent FDI tooth codes in canonical ordering (0 to 31)
ALL_FDI_LABELS = [
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
    38, 37, 36, 35, 34, 33, 32, 31,
    41, 42, 43, 44, 45, 46, 47, 48,
]
FDI_TO_CLASS = {fdi: i for i, fdi in enumerate(ALL_FDI_LABELS)}
CLASS_TO_FDI = {i: fdi for i, fdi in enumerate(ALL_FDI_LABELS)}

# Canonical view-specific class subsets matching SegmentAnyTooth clinical anatomy:
# - Upper: 16 maxillary permanent teeth (Quadrants 1 & 2)
# - Lower: 16 mandibular permanent teeth (Quadrants 4 & 3)
# - Front: 16 anterior and premolar teeth visible from frontal smile view
# - Right/Lateral: 24 teeth (16 right quadrant teeth + 8 contralateral anterior/premolar teeth wrapping around arch)
VIEW_FDI_LABELS: dict[str, list[int]] = {
    "upper": [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28],
    "upper_occlusal": [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28],
    "lower": [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38],
    "lower_occlusal": [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38],
    "front": list(ALL_FDI_LABELS),
    "frontal": list(ALL_FDI_LABELS),
    "right": [
        18, 17, 16, 15, 14, 13, 12, 11,
        48, 47, 46, 45, 44, 43, 42, 41,
        21, 22, 23, 24,
        31, 32, 33, 34,
    ],
    "lateral": [
        18, 17, 16, 15, 14, 13, 12, 11,
        48, 47, 46, 45, 44, 43, 42, 41,
        21, 22, 23, 24,
        31, 32, 33, 34,
    ],
    "right_buccal": [
        18, 17, 16, 15, 14, 13, 12, 11,
        48, 47, 46, 45, 44, 43, 42, 41,
        21, 22, 23, 24,
        31, 32, 33, 34,
    ],
    "left": [
        28, 27, 26, 25, 24, 23, 22, 21,
        38, 37, 36, 35, 34, 33, 32, 31,
        11, 12, 13, 14,
        41, 42, 43, 44,
    ],
    "left_buccal": [
        28, 27, 26, 25, 24, 23, 22, 21,
        38, 37, 36, 35, 34, 33, 32, 31,
        11, 12, 13, 14,
        41, 42, 43, 44,
    ],
}

VIEW_FDI_TO_CLASS: dict[str, dict[int, int]] = {
    view: {fdi: idx for idx, fdi in enumerate(fdis)}
    for view, fdis in VIEW_FDI_LABELS.items()
}

VIEW_CLASS_TO_FDI: dict[str, dict[int, int]] = {
    view: {idx: fdi for idx, fdi in enumerate(fdis)}
    for view, fdis in VIEW_FDI_LABELS.items()
}

# FDI remapping under horizontal reflection (bilateral mirror symmetry)
# 1x <-> 2x, 3x <-> 4x
MIRROR_FDI = {
    11: 21, 12: 22, 13: 23, 14: 24, 15: 25, 16: 26, 17: 27, 18: 28,
    21: 11, 22: 12, 23: 13, 24: 14, 25: 15, 26: 16, 27: 17, 28: 18,
    31: 41, 32: 42, 33: 43, 34: 44, 35: 45, 36: 46, 37: 47, 38: 48,
    41: 31, 42: 32, 43: 33, 44: 34, 45: 35, 46: 36, 47: 37, 48: 38,
}



def tooth_to_yolo_bbox(
    inst: ToothInstance,
    img_w: int,
    img_h: int,
    fdi_map: dict[int, int] | None = None,
) -> tuple[int, float, float, float, float] | None:
    """Convert tooth instance to normalized YOLO bbox: (class_id, xc, yc, w, h)."""
    if inst.fdi is None:
        return None
    class_map = fdi_map or FDI_TO_CLASS
    if inst.fdi not in class_map:
        return None
    class_id = class_map[inst.fdi]

    x_min, y_min, x_max, y_max = inst.bbox
    # Clamp to image boundaries
    x_min = max(0, min(img_w, x_min))
    x_max = max(0, min(img_w, x_max))
    y_min = max(0, min(img_h, y_min))
    y_max = max(0, min(img_h, y_max))

    w = x_max - x_min
    h = y_max - y_min
    if w <= 0 or h <= 0:
        return None

    xc = (x_min + x_max) / (2.0 * img_w)
    yc = (y_min + y_max) / (2.0 * img_h)
    w_norm = w / float(img_w)
    h_norm = h / float(img_h)

    # Validate range
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w_norm <= 1.0 and 0.0 < h_norm <= 1.0):
        return None

    return class_id, xc, yc, w_norm, h_norm


def tooth_to_yolo_polygon(
    inst: ToothInstance,
    img_w: int,
    img_h: int,
    fdi_map: dict[int, int] | None = None,
    simplify_epsilon: float = 1.0,
) -> tuple[int, list[float]] | None:
    """Convert tooth instance to normalized YOLO polygon: (class_id, [x1, y1, x2, y2, ...])."""
    if inst.fdi is None or not inst.contours:
        return None
    class_map = fdi_map or FDI_TO_CLASS
    if inst.fdi not in class_map:
        return None
    class_id = class_map[inst.fdi]

    # Select the largest contour if multiple
    best_contour = max(inst.contours, key=len)
    if len(best_contour) < 3:
        return None

    pts = np.array(best_contour, dtype=np.int32).reshape(-1, 1, 2)
    if simplify_epsilon > 0:
        pts = cv2.approxPolyDP(pts, simplify_epsilon, closed=True)

    coords: list[float] = []
    for pt in pts.reshape(-1, 2):
        x = max(0.0, min(1.0, float(pt[0]) / float(img_w)))
        y = max(0.0, min(1.0, float(pt[1]) / float(img_h)))
        coords.extend([x, y])

    if len(coords) < 6:  # Need at least 3 points
        return None

    return class_id, coords


def export_image_to_yolo(
    rec: ImageRecord,
    images_dir: Path,
    labels_dir: Path,
    is_segmentation: bool = False,
    mirror_horizontal: bool = False,
    fdi_map: dict[int, int] | None = None,
) -> bool:
    """Export single image and its YOLO annotations to destination folders."""
    if not rec.is_complete or rec.image_path is None:
        return False

    instances = rec.instances
    stem = f"{rec.patient_key}_{rec.view_label}"

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if mirror_horizontal:
        stem += "_mirrored"
        ext = rec.image_path.suffix.lower() if rec.image_path.suffix else ".png"
        out_img_path = images_dir / f"{stem}{ext}"
        im = cv2.imread(str(rec.image_path))
        if im is None:
            return False
        h, w = im.shape[:2]
        im = cv2.flip(im, 1)

        mirrored_instances: list[ToothInstance] = []
        for inst in instances:
            fdi_mirrored = MIRROR_FDI.get(inst.fdi, inst.fdi)
            x_min, y_min, x_max, y_max = inst.bbox
            m_xmin = w - x_max
            m_xmax = w - x_min
            m_contours = []
            for c in inst.contours:
                m_c = [(w - x, y) for (x, y) in c]
                m_contours.append(m_c)
            mirrored_instances.append(
                ToothInstance(
                    appearance_idx=inst.appearance_idx,
                    fdi=fdi_mirrored,
                    pixel_area=inst.pixel_area,
                    bbox=(m_xmin, y_min, m_xmax, y_max),
                    centroid=(w - inst.centroid[0], inst.centroid[1]),
                    contours=m_contours,
                )
            )
        instances = mirrored_instances
        if ext in (".jpg", ".jpeg"):
            cv2.imwrite(str(out_img_path), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        elif ext == ".png":
            cv2.imwrite(str(out_img_path), im, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            cv2.imwrite(str(out_img_path), im)
    else:
        out_img_path = images_dir / f"{stem}{rec.image_path.suffix}"
        # Fast path: read dimensions from image header without pixel decoding
        from PIL import Image
        try:
            with Image.open(rec.image_path) as pimg:
                w, h = pimg.size
        except Exception:
            im = cv2.imread(str(rec.image_path))
            if im is None:
                return False
            h, w = im.shape[:2]

        # Use 0-byte symlinks on Linux/Kaggle to avoid filling up the 20GB disk quota
        if out_img_path.is_symlink() or out_img_path.exists():
            out_img_path.unlink()
        try:
            os.symlink(rec.image_path.resolve(), out_img_path)
        except (OSError, NotImplementedError):
            import shutil
            shutil.copy2(rec.image_path, out_img_path)

    out_label_path = labels_dir / f"{stem}.txt"

    lines: list[str] = []
    for inst in instances:
        if is_segmentation:
            poly = tooth_to_yolo_polygon(inst, w, h, fdi_map=fdi_map)
            if poly is not None:
                cls_id, coords = poly
                line = f"{cls_id} " + " ".join(f"{c:.6f}" for c in coords)
                lines.append(line)
        else:
            bbox = tooth_to_yolo_bbox(inst, w, h, fdi_map=fdi_map)
            if bbox is not None:
                cls_id, xc, yc, bw, bh = bbox
                line = f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                lines.append(line)

    with open(out_label_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    return True

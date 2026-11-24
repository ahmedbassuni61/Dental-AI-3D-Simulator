"""Deterministic label-wise post-processing cleanup rules for tooth segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass
class PostProcessParams:
    tooth_close_k: int = 3
    tooth_open_k: int = 0
    fill_holes: bool = True
    min_component_area: int = 10
    min_label_pixels: int = 6
    far_side_enabled: bool = True
    side_far_border_frac: float = 0.10
    side_far_max_width_frac: float = 0.07
    keep_only_best_component_per_label: bool = True
    overlap_iou_threshold: float | None = None
    arch_filter_enabled: bool = True
    arch_max_dist_ratio: float = 0.85


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill internal holes in a binary mask."""
    u8 = (mask.astype(np.uint8) * 255)
    h, w = u8.shape[:2]
    flood = u8.copy()
    fill_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, fill_mask, (0, 0), 255)
    inv_flood = cv2.bitwise_not(flood)
    out = cv2.bitwise_or(u8, inv_flood)
    return out > 0


def clean_single_mask(mask: np.ndarray, params: PostProcessParams) -> np.ndarray:
    """Apply morphological closing, hole filling, and speckle removal."""
    if not mask.any():
        return mask

    out = mask.copy()

    # Morphological closing
    if params.tooth_close_k > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (params.tooth_close_k, params.tooth_close_k)
        )
        out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

    # Fill holes
    if params.fill_holes:
        out = fill_mask_holes(out)

    # Component filtering: keep components >= min_component_area
    if params.min_component_area > 0 and out.any():
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            out.astype(np.uint8), connectivity=8
        )
        filtered = np.zeros_like(out, dtype=bool)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= params.min_component_area:
                filtered |= (labels == i)
        out = filtered

    # Keep only largest connected component if configured
    if params.keep_only_best_component_per_label and out.any():
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            out.astype(np.uint8), connectivity=8
        )
        if num_labels > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_idx = int(np.argmax(areas)) + 1
            out = (labels == best_idx)

    return out


def resolve_duplicate_fdis(
    masks: list[np.ndarray],
    fdis: list[int | None],
    scores: list[float],
) -> tuple[list[np.ndarray], list[int | None], list[float]]:
    """Deduplicate instances claiming the same FDI code by keeping the highest scoring one."""
    best_by_fdi: dict[int, tuple[int, float]] = {}

    for idx, (fdi, score) in enumerate(zip(fdis, scores)):
        if fdi is None:
            continue
        if fdi not in best_by_fdi or score > best_by_fdi[fdi][1]:
            best_by_fdi[fdi] = (idx, score)

    keep_indices = set(idx for idx, _ in best_by_fdi.values())
    # Also keep any unlabelled instances
    for idx, fdi in enumerate(fdis):
        if fdi is None:
            keep_indices.add(idx)

    clean_masks = [masks[i] for i in sorted(keep_indices)]
    clean_fdis = [fdis[i] for i in sorted(keep_indices)]
    clean_scores = [scores[i] for i in sorted(keep_indices)]

    return clean_masks, clean_fdis, clean_scores


def resolve_spatial_overlap(
    masks: list[np.ndarray],
    fdis: list[int | None],
    scores: list[float],
    iou_threshold: float = 0.45,
) -> tuple[list[np.ndarray], list[int | None], list[float]]:
    """Suppresses duplicate predictions competing for the same physical tooth region."""
    if not masks or len(masks) <= 1:
        return masks, fdis, scores

    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []

    for idx in order:
        m = masks[idx]
        m_area = int(m.sum())
        if m_area == 0:
            continue

        suppress = False
        for k in keep:
            inter = int((m & masks[k]).sum())
            union = int((m | masks[k]).sum())
            iou = inter / union if union > 0 else 0.0
            if iou > iou_threshold:
                suppress = True
                break

        if not suppress:
            keep.append(idx)

    keep.sort()
    return [masks[i] for i in keep], [fdis[i] for i in keep], [scores[i] for i in keep]


def filter_by_view_validity(
    masks: list[np.ndarray],
    fdis: list[int | None],
    scores: list[float],
    view_label: str = "frontal",
) -> tuple[list[np.ndarray], list[int | None], list[float]]:
    """Filters out any FDI tooth code that is anatomically impossible for the specified view."""
    from ..data.converter_yolo import VIEW_FDI_LABELS, MIRROR_FDI

    v_key = str(view_label).lower()
    if "upper" in v_key:
        allowed = VIEW_FDI_LABELS.get("upper", [])
    elif "lower" in v_key:
        allowed = VIEW_FDI_LABELS.get("lower", [])
    elif "front" in v_key:
        allowed = VIEW_FDI_LABELS.get("front", [])
    elif "right" in v_key:
        allowed = VIEW_FDI_LABELS.get("right", [])
    elif "left" in v_key:
        right_fdis = VIEW_FDI_LABELS.get("right", [])
        allowed = [MIRROR_FDI.get(f, f) for f in right_fdis]
    else:
        return masks, fdis, scores

    if not allowed:
        return masks, fdis, scores

    allowed_set = set(allowed)
    keep = [i for i, fdi in enumerate(fdis) if fdi is None or fdi in allowed_set]
    return [masks[i] for i in keep], [fdis[i] for i in keep], [scores[i] for i in keep]


def postprocess_instances(
    masks: list[np.ndarray],
    fdis: list[int | None],
    scores: list[float],
    params: PostProcessParams | None = None,
    view_label: str = "frontal",
) -> tuple[list[np.ndarray], list[int | None], list[float], np.ndarray]:
    """Run full label-wise post-processing on tooth instances."""
    p = params or PostProcessParams()

    if not masks:
        return [], [], [], np.zeros((1, 1), dtype=np.uint8)

    h, w = masks[0].shape[:2]

    # 1. Clean individual masks
    cleaned_masks = [clean_single_mask(m, p) for m in masks]

    # Filter out empty masks
    valid_idx = [i for i, m in enumerate(cleaned_masks) if m.sum() >= p.min_label_pixels]
    cleaned_masks = [cleaned_masks[i] for i in valid_idx]
    cleaned_fdis = [fdis[i] for i in valid_idx]
    cleaned_scores = [scores[i] for i in valid_idx]

    # 2. Restrict to anatomically valid FDI codes for this clinical view
    cleaned_masks, cleaned_fdis, cleaned_scores = filter_by_view_validity(
        cleaned_masks, cleaned_fdis, cleaned_scores, view_label=view_label
    )

    # 3. Resolve duplicate FDI labels (same tooth number predicted multiple times)
    clean_masks, clean_fdis, clean_scores = resolve_duplicate_fdis(
        cleaned_masks, cleaned_fdis, cleaned_scores
    )

    # 4. Filter by parabolic dental arch polynomial (for occlusal upper & lower views)
    if p.arch_filter_enabled and str(view_label).lower() in ('upper', 'lower', 'upper_occlusal', 'lower_occlusal'):
        clean_masks, clean_fdis, clean_scores = filter_by_arch_polynomial(
            clean_masks, clean_fdis, clean_scores, max_dist_ratio=p.arch_max_dist_ratio
        )

    # 5. Optionally resolve physical spatial overlaps (disabled by default to preserve valid multi-label teeth)
    if p.overlap_iou_threshold is not None:
        clean_masks, clean_fdis, clean_scores = resolve_spatial_overlap(
            clean_masks, clean_fdis, clean_scores, iou_threshold=p.overlap_iou_threshold
        )

    # 5. Build composite FDI raster
    raster = np.zeros((h, w), dtype=np.uint8)
    for m, fdi in zip(clean_masks, clean_fdis):
        if fdi is not None and m.any():
            raster[m] = int(fdi)

    return clean_masks, clean_fdis, clean_scores, raster




def filter_by_arch_polynomial(
    masks: list[np.ndarray],
    fdis: list[int | None],
    scores: list[float],
    max_dist_ratio: float = 0.85,
    min_instances_to_fit: int = 5,
) -> tuple[list[np.ndarray], list[int | None], list[float]]:
    """Prunes outlier teeth that deviate from the parabolic dental arch curve.

    Fits a 2nd-degree parabolic curve (y = ax^2 + bx + c) through tooth centroids
    with coarse outlier rejection, and drops predictions whose orthogonal distance
    to the dental arch curve exceeds `max_dist_ratio * median_tooth_diameter`.
    """
    if len(masks) < min_instances_to_fit:
        return masks, fdis, scores

    centers = []
    diagonals = []
    valid_indices = []

    for idx, m in enumerate(masks):
        ys, xs = np.where(m)
        if len(xs) > 0:
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            centers.append((cx, cy))
            diag = float(np.sqrt((np.max(xs) - np.min(xs))**2 + (np.max(ys) - np.min(ys))**2))
            diagonals.append(diag)
            valid_indices.append(idx)

    if len(centers) < min_instances_to_fit:
        return masks, fdis, scores

    centers_arr = np.array(centers, dtype=np.float32)
    median_diag = float(np.median(diagonals)) if diagonals else 50.0
    max_allowed_dist = max_dist_ratio * median_diag

    # Fit 2nd-degree parabola with coarse outlier rejection
    try:
        poly = np.polyfit(centers_arr[:, 0], centers_arr[:, 1], 2)
        p = np.poly1d(poly)
        coarse_res = np.abs(centers_arr[:, 1] - p(centers_arr[:, 0]))
        inlier_mask = coarse_res < 2.0 * median_diag
        if inlier_mask.sum() >= 4 and inlier_mask.sum() < len(centers_arr):
            poly = np.polyfit(centers_arr[inlier_mask, 0], centers_arr[inlier_mask, 1], 2)
            p = np.poly1d(poly)
    except Exception:
        return masks, fdis, scores

    min_x, max_x = float(np.min(centers_arr[:, 0])) - 60.0, float(np.max(centers_arr[:, 0])) + 60.0
    xs_curve = np.linspace(min_x, max_x, 1000)
    ys_curve = p(xs_curve)
    curve_pts = np.column_stack([xs_curve, ys_curve])

    keep_set = set()
    for orig_idx, c in zip(valid_indices, centers_arr):
        dist = float(np.min(np.linalg.norm(curve_pts - c, axis=1)))
        if dist <= max_allowed_dist:
            keep_set.add(orig_idx)

    # Preserve any empty instances if they existed
    for idx in range(len(masks)):
        if idx not in valid_indices:
            keep_set.add(idx)

    keep_sorted = sorted(keep_set)
    return [masks[i] for i in keep_sorted], [fdis[i] for i in keep_sorted], [scores[i] for i in keep_sorted]

"""Rasterization utilities for converting polygon contours to binary and multi-class masks."""

from __future__ import annotations

import cv2
import numpy as np


def rasterize_contours(
    contours: list[list[tuple[int, int]]],
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize a list of polygon contours into a single binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not contours:
        return mask
    cv_contours = [np.array(c, dtype=np.int32).reshape(-1, 1, 2) for c in contours if len(c) >= 3]
    if cv_contours:
        cv2.drawContours(mask, cv_contours, -1, color=1, thickness=cv2.FILLED)
    return mask.astype(bool)


def build_fdi_raster(
    instances: list[Any],
    height: int,
    width: int,
) -> np.ndarray:
    """Create a 2D integer raster where pixel values correspond to FDI numbers."""
    raster = np.zeros((height, width), dtype=np.uint8)
    for inst in instances:
        fdi = getattr(inst, "fdi", None)
        if fdi is None:
            continue
        contours = getattr(inst, "contours", [])
        if not contours:
            continue
        cv_contours = [np.array(c, dtype=np.int32).reshape(-1, 1, 2) for c in contours if len(c) >= 3]
        if cv_contours:
            cv2.drawContours(raster, cv_contours, -1, color=int(fdi), thickness=cv2.FILLED)
    return raster

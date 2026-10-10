"""Visualization utilities for rendering FDI tooth boxes and segmentation masks."""

from __future__ import annotations

import cv2
import numpy as np


def get_fdi_color(fdi: int | None) -> tuple[int, int, int]:
    """Generate a distinct pseudo-random color for each FDI number."""
    if fdi is None:
        return (200, 200, 200)
    # Hash FDI to HSV color space for vibrant distinct colors
    np.random.seed(int(fdi) * 42)
    hue = int(np.random.randint(0, 180))
    sat = int(np.random.randint(180, 255))
    val = int(np.random.randint(180, 255))
    hsv_pixel = np.uint8([[[hue, sat, val]]])
    bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr_pixel[0]), int(bgr_pixel[1]), int(bgr_pixel[2]))


def overlay_tooth_predictions(
    image_bgr: np.ndarray,
    instances: list[Any],
    alpha: float = 0.5,
    draw_boxes: bool = True,
    draw_labels: bool = True,
) -> np.ndarray:
    """Overlay tooth masks, boxes, and FDI labels onto image."""
    overlay = image_bgr.copy()
    canvas = image_bgr.copy()

    # Draw masks
    for inst in instances:
        mask = getattr(inst, "mask", None)
        fdi = getattr(inst, "fdi", None)
        if mask is None or not mask.any():
            continue
        color = get_fdi_color(fdi)
        overlay[mask] = color

    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)

    # Draw boxes & text labels
    for inst in instances:
        fdi = getattr(inst, "fdi", None)
        bbox = getattr(inst, "bbox", None)
        score = getattr(inst, "score", None)
        color = get_fdi_color(fdi)

        if bbox is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            if draw_boxes:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            if draw_labels and fdi is not None:
                label_txt = f"{fdi}"
                if score is not None:
                    label_txt += f" ({score:.2f})"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1
                (tw, th), baseline = cv2.getTextSize(label_txt, font, font_scale, thickness)
                # Background pill for readability
                cv2.rectangle(
                    canvas,
                    (x1, max(0, y1 - th - 4)),
                    (x1 + tw + 4, y1),
                    color,
                    -1,
                )
                cv2.putText(
                    canvas,
                    label_txt,
                    (x1 + 2, max(th, y1 - 2)),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                    cv2.LINE_AA,
                )

    return canvas

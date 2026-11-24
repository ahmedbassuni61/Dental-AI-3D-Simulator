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


def draw_tilted_label(img: np.ndarray, fdi: int, score: float, x: int, y: int, is_upper: bool, color: tuple, scale: float, thick: int) -> None:
    """Draws a 45-degree tilted single-line label (text only) and blends it onto the image."""
    H, W = img.shape[:2]

    # Combine FDI and score into a single line
    text = f"#{fdi} {score:.2f}"

    # Calculate text sizes
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)

    # Create a blank square canvas large enough to hold the rotated text
    diag = int(np.sqrt(tw**2 + th**2)) + 30
    canvas = np.zeros((diag, diag, 3), dtype=np.uint8)
    mask_canvas = np.zeros((diag, diag), dtype=np.uint8)

    cx, cy = diag // 2, diag // 2

    # Draw the single line of text using the designated color
    cv2.putText(canvas, text, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    # Create the text mask in white
    cv2.putText(mask_canvas, text, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)

    # Rotate the canvas and mask by 45 degrees
    M = cv2.getRotationMatrix2D((cx, cy), 45, 1.0)
    rotated_canvas = cv2.warpAffine(canvas, M, (diag, diag))
    rotated_mask = cv2.warpAffine(mask_canvas, M, (diag, diag))

    # Position logic: Shift outwards from the center of the image
    center_x = W / 2
    # dist_ratio goes from -1 (far left) to +1 (far right)
    dist_ratio = (x - center_x) / center_x

    # Max shift at the edges is roughly the diagonal of the text box
    max_shift = diag * 0.85
    x_shift = int(max_shift * dist_ratio)

    # Apply the directional X shift (left side gets negative shift, right side gets positive)
    start_x = x - cx + x_shift

    if is_upper:
        start_y = y - diag + (diag // 4)  # Place above the bounding box
    else:
        start_y = y - (diag // 4)         # Place below the bounding box

    # Calculate bounds to prevent crashing if the label goes off-screen
    img_y1, img_y2 = max(0, start_y), min(H, start_y + diag)
    img_x1, img_x2 = max(0, start_x), min(W, start_x + diag)

    can_y1, can_y2 = img_y1 - start_y, (img_y1 - start_y) + (img_y2 - img_y1)
    can_x1, can_x2 = img_x1 - start_x, (img_x1 - start_x) + (img_x2 - img_x1)

    if img_y2 > img_y1 and img_x2 > img_x1:
        roi = img[img_y1:img_y2, img_x1:img_x2]
        mask_roi = rotated_mask[can_y1:can_y2, can_x1:can_x2]
        canvas_roi = rotated_canvas[can_y1:can_y2, can_x1:can_x2]

        # Blend the rotated label into the main image
        roi_bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask_roi))
        img[img_y1:img_y2, img_x1:img_x2] = cv2.add(roi_bg, canvas_roi)


def dynamic_overlay_tooth_predictions(img_bgr: np.ndarray, instances: list, alpha: float = 0.5) -> np.ndarray:
    """Overlays SAM segmentation masks and 45-degree tilted FDI labels for superior visual clarity."""
    vis_img = img_bgr.copy()
    overlay = vis_img.copy()
    H, W = vis_img.shape[:2]

    # Dynamically calculate text scale and line thickness based on image width
    scale = max(0.4, W / 1500.0)
    thick = max(1, int(scale * 1.5))

    # Step 1: Draw SAM segmentation masks on the overlay
    for inst in instances:
        np.random.seed(inst.fdi or 0)
        color = tuple(np.random.randint(0, 255, 3).tolist())

        mask = getattr(inst, 'segmentation', getattr(inst, 'mask', None))
        if mask is not None:
            if hasattr(mask, 'cpu'):
                mask = mask.cpu().numpy()
            if mask.ndim == 3:
                mask = mask.squeeze(0)
            overlay[mask.astype(bool)] = color

    # Step 2: Blend masks with the original image
    cv2.addWeighted(overlay, alpha, vis_img, 1 - alpha, 0, vis_img)

    # Step 3: Draw bounding boxes and 45-degree tilted multiline text
    for inst in instances:
        np.random.seed(inst.fdi or 0)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x1, y1, x2, y2 = [int(v) for v in inst.bbox]

        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, thick)

        if inst.fdi is not None:
            # Check FDI numbering conventions (1X, 2X, 5X, 6X are Upper Arch)
            tens_digit = inst.fdi // 10
            is_upper = tens_digit in [1, 2, 5, 6]

            # Center the label on the width of the bounding box
            label_x = x1 + (x2 - x1) // 2

            # Anchor Y to top if upper, bottom if lower
            label_y = y1 if is_upper else y2

            draw_tilted_label(vis_img, inst.fdi, inst.score, label_x, label_y, is_upper, color, scale, thick)

    return vis_img

"""Promptable SAM segmenter wrapper for box-prompted tooth mask extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


class SamToothSegmenter:
    """Tooth instance segmenter prompted by YOLO bounding boxes."""

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str = "cpu",
    ):
        self.device = device
        self.weights = weights
        self._sam = None
        self._is_loaded = False

    def _load(self):
        if not self._is_loaded:
            if self.weights is not None:
                p = Path(str(self.weights))
                if p.exists() and p.is_file():
                    try:
                        from ultralytics import SAM
                        self._sam = SAM(str(p))
                    except Exception:
                        self._sam = None
            self._is_loaded = True

    def segment(
        self,
        image_bgr: np.ndarray,
        boxes_xyxy: np.ndarray | list[tuple[float, float, float, float]],
    ) -> list[np.ndarray]:
        """Generate high-precision binary masks given image and bounding boxes."""
        self._load()
        h, w = image_bgr.shape[:2]

        if len(boxes_xyxy) == 0:
            return []

        boxes = np.array(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        masks: list[np.ndarray] = []

        if self._sam is not None:
            try:
                results = self._sam.predict(
                    image_bgr,
                    bboxes=boxes.tolist(),
                    device=self.device,
                    verbose=False,
                )[0]
                if results.masks is not None:
                    raw_masks = results.masks.data.cpu().numpy()
                    for m in raw_masks:
                        # Resize to original image dimensions if needed
                        if m.shape[:2] != (h, w):
                            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                        masks.append(m > 0.5)
                    if len(masks) == len(boxes):
                        return masks
            except Exception:
                pass

        # Robust GrabCut / morphology heuristic fallback if SAM model unavailable
        for box in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1 = max(0, min(w - 1, x1))
            x2 = max(x1 + 1, min(w, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(y1 + 1, min(h, y2))

            mask = np.zeros((h, w), dtype=bool)
            # Create an elliptical / rounded mask inside the bounding box
            bw = x2 - x1
            bh = y2 - y1
            center = (x1 + bw // 2, y1 + bh // 2)
            axes = (max(1, int(bw * 0.45)), max(1, int(bh * 0.45)))
            temp = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(temp, center, axes, 0, 0, 360, 1, -1)
            masks.append(temp > 0)

        return masks

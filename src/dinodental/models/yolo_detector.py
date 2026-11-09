"""YOLO26 Tooth Detector wrapper supporting unified and view-specific FDI inference.

YOLO26 features:
- Native end-to-end NMS-free one-to-one detection head
- Lighter detection head without DFL
- Small-Target-Aware Label Assignment (STAL) optimized for dental landmarks
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from ..data.converter_yolo import ALL_FDI_LABELS, CLASS_TO_FDI, MIRROR_FDI, VIEW_CLASS_TO_FDI



@dataclass
class ToothDetection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    fdi: int | None
    score: float
    class_id: int


@dataclass
class ToothDetectionResult:
    detections: list[ToothDetection]
    image_shape: tuple[int, int]  # height, width

    @property
    def boxes_xyxy(self) -> np.ndarray:
        if not self.detections:
            return np.zeros((0, 4), dtype=np.float32)
        return np.array([d.bbox for d in self.detections], dtype=np.float32)

    @property
    def fdis(self) -> list[int | None]:
        return [d.fdi for d in self.detections]

    @property
    def scores(self) -> list[float]:
        return [d.score for d in self.detections]


class YoloToothDetector:
    """YOLO26 FDI Tooth Detector."""

    def __init__(
        self,
        weights: str | Path | dict[str, str | Path],
        device: str = "cpu",
        conf: float = 0.25,
        iou: float = 0.7,
    ):
        self.device = device
        self.conf = conf
        self.iou = iou
        self._models: dict[str, YOLO] = {}

        if isinstance(weights, (str, Path)):
            # Single unified model
            self._models["unified"] = YOLO(str(weights))
        elif isinstance(weights, dict):
            for k, w in weights.items():
                self._models[k] = YOLO(str(w))

    @classmethod
    def from_hf_views(
        cls,
        repo_id: str = "ahmedbassuni61/DinoDental",
        subfolder: str = "yolo26n_views",
        device: str | int = "cpu",
        conf: float = 0.25,
        iou: float = 0.7,
        revision: str = "main",
    ) -> YoloToothDetector:
        """Convenience loader for the 4 view-specific YOLO26n models from Hugging Face."""
        from ..utils.hf_hub import download_view_weights
        weights = download_view_weights(repo_id=repo_id, subfolder=subfolder, revision=revision)
        return cls(weights=weights, device=str(device), conf=conf, iou=iou)

    def _get_model(self, view_label: str) -> tuple[YOLO, bool]:
        """Returns the appropriate YOLO model and whether to mirror horizontally."""
        if "unified" in self._models:
            return self._models["unified"], False

        if view_label in ("frontal", "front", "Center"):
            return self._models.get("front", self._models.get("frontal")), False
        elif view_label in ("upper_occlusal", "upper", "Upper"):
            return self._models.get("upper"), False
        elif view_label in ("lower_occlusal", "lower", "Down"):
            return self._models.get("lower"), False
        elif view_label in ("right_buccal", "right", "Right"):
            return self._models.get("lateral", self._models.get("right")), False
        elif view_label in ("left_buccal", "left", "Left"):
            # Left buccal uses the lateral / right model with horizontal mirror reflection
            model = self._models.get("lateral", self._models.get("right"))
            return model, True

        # Fallback to first available model
        return next(iter(self._models.values())), False

    def predict(self, image_bgr: np.ndarray, view_label: str = "frontal") -> ToothDetectionResult:
        """Run tooth detection and return FDI predictions."""
        h, w = image_bgr.shape[:2]
        model, should_mirror = self._get_model(view_label)

        img = image_bgr
        if should_mirror:
            img = cv2.flip(img, 1)

        results = model.predict(
            img,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )[0]

        detections: list[ToothDetection] = []
        if results.boxes is None or len(results.boxes) == 0:
            return ToothDetectionResult(detections=[], image_shape=(h, w))

        boxes = results.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        scores = results.boxes.conf.cpu().numpy().reshape(-1)
        classes = results.boxes.cls.cpu().numpy().astype(int).reshape(-1)

        # Standardize view key for class lookup
        v_key = "front"
        if view_label in ("upper_occlusal", "upper", "Upper"):
            v_key = "upper"
        elif view_label in ("lower_occlusal", "lower", "Down"):
            v_key = "lower"
        elif view_label in ("right_buccal", "right", "Right", "left_buccal", "left", "Left", "lateral"):
            v_key = "right"

        names = results.names or VIEW_CLASS_TO_FDI.get(v_key, CLASS_TO_FDI)

        for box, score, cls_id in zip(boxes, scores, classes):
            # Parse FDI from class name or class ID
            cls_name = names.get(cls_id, str(cls_id))
            fdi = None
            try:
                # Class name could be '17' or 'tooth_17'
                fdi = int(str(cls_name)[-2:])
            except (ValueError, TypeError):
                pass

            if fdi is None or fdi < 11 or fdi > 48:
                v_map = VIEW_CLASS_TO_FDI.get(v_key, CLASS_TO_FDI)
                fdi = v_map.get(cls_id, None)

            # Mirror coordinates and remap FDI if mirrored
            if should_mirror:
                x1, y1, x2, y2 = box
                box = (w - x2, y1, w - x1, y2)
                if fdi is not None:
                    fdi = MIRROR_FDI.get(fdi, fdi)

            detections.append(
                ToothDetection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    fdi=fdi,
                    score=float(score),
                    class_id=int(cls_id),
                )
            )

        return ToothDetectionResult(detections=detections, image_shape=(h, w))


"""RF-DETR Tooth Detector wrapper supporting unified and view-specific FDI inference.

RF-DETR (Roboflow Detection Transformer):
- Built on Meta's DINOv2 self-supervised foundation vision transformer backbone
- Lightweight Deformable Attention Decoder
- End-to-end NMS-free transformer predictions
- Native support for view-specific and unified dental FDI classes
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np

from ..data.converter_yolo import ALL_FDI_LABELS, CLASS_TO_FDI, MIRROR_FDI, VIEW_CLASS_TO_FDI
from .yolo_detector import ToothDetection, ToothDetectionResult


def _instantiate_rfdetr(model_size: str = "medium", pretrain_weights: Optional[str] = None, num_classes: Optional[int] = None):
    """Dynamically loads and instantiates the requested RF-DETR model variant."""
    try:
        import rfdetr
    except ImportError as e:
        raise ImportError(
            "The 'rfdetr' package is required to use RfDetrToothDetector. "
            "Install it via: pip install 'rfdetr[train,loggers]'"
        ) from e

    size_map = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "large": "RFDETRLarge",
    }
    cls_name = size_map.get(model_size.lower(), "RFDETRMedium")
    model_cls = getattr(rfdetr, cls_name, getattr(rfdetr, "RFDETRMedium"))

    kwargs: Dict[str, Any] = {}
    if pretrain_weights is not None:
        kwargs["pretrain_weights"] = str(pretrain_weights)
    if num_classes is not None:
        kwargs["num_classes"] = num_classes

    return model_cls(**kwargs)


class RfDetrToothDetector:
    """RF-DETR (Roboflow Detection Transformer) FDI Tooth Detector."""

    def __init__(
        self,
        weights: str | Path | dict[str, str | Path],
        model_size: str = "medium",
        device: str = "cuda",
        conf: float = 0.25,
    ):
        self.model_size = model_size
        self.device = device
        self.conf = conf
        self._models: dict[str, Any] = {}

        if isinstance(weights, (str, Path)):
            self._models["unified"] = _instantiate_rfdetr(
                model_size=self.model_size,
                pretrain_weights=str(weights),
            )
        elif isinstance(weights, dict):
            for k, w in weights.items():
                if w is not None:
                    self._models[k] = _instantiate_rfdetr(
                        model_size=self.model_size,
                        pretrain_weights=str(w),
                    )

    @classmethod
    def from_hf_views(
        cls,
        repo_id: str = "ahmedbassuni61/DinoDental",
        subfolder: str = "rfdetr_views",
        model_size: str = "medium",
        device: str | int = "cuda",
        conf: float = 0.25,
        views: tuple[str, ...] = ("front", "upper", "lower", "right"),
        revision: str = "main",
    ) -> RfDetrToothDetector:
        """Convenience loader for the view-specific RF-DETR models from Hugging Face."""
        from huggingface_hub import hf_hub_download

        view_weights: dict[str, str | Path] = {}
        for v in views:
            candidates = [
                f"{subfolder}/{v}/checkpoint_best_total.pth",
                f"{subfolder}/{v}/checkpoint_best_ema.pth",
                f"{subfolder}/{v}/best.pth",
                f"{subfolder}/{v}/best.pt",
                f"{subfolder}/best_{v}.pth",
                f"{subfolder}/best_{v}.pt",
            ]
            found = None
            for fname in candidates:
                try:
                    found = hf_hub_download(repo_id=repo_id, filename=fname, revision=revision)
                    break
                except Exception:
                    continue

            if found is not None:
                view_weights[v] = found
            else:
                print(f"[!] Notice: RF-DETR view weights for '{v}' not yet in '{repo_id}/{subfolder}'.")

        return cls(weights=view_weights, model_size=model_size, device=str(device), conf=conf)

    def _get_model(self, view_label: str) -> tuple[Any, bool]:
        """Returns the appropriate RF-DETR model and whether to mirror horizontally."""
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
            # Left buccal uses lateral/right detector with horizontal mirror
            model = self._models.get("lateral", self._models.get("right"))
            return model, True

        # Fallback to first available loaded view
        if self._models:
            return next(iter(self._models.values())), False

        return None, False

    def predict(self, image_bgr: np.ndarray, view_label: str = "frontal") -> ToothDetectionResult:
        """Run RF-DETR tooth detection and return FDI predictions.
        
        Args:
            image_bgr: OpenCV BGR image array (H, W, 3).
            view_label: Dental arch view identifier.
            
        Returns:
            ToothDetectionResult containing individual ToothDetection instances.
        """
        h, w = image_bgr.shape[:2]
        model, should_mirror = self._get_model(view_label)

        if model is None:
            return ToothDetectionResult(detections=[], image_shape=(h, w))

        img = image_bgr
        if should_mirror:
            img = cv2.flip(img, 1)

        # RF-DETR expects RGB image channels
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Run RF-DETR inference (returns supervision.Detections)
        detections_sv = model.predict(img_rgb, threshold=self.conf)

        if detections_sv is None or len(detections_sv) == 0:
            return ToothDetectionResult(detections=[], image_shape=(h, w))

        # Standardize view key for FDI mapping
        v_key = "front"
        if view_label in ("upper_occlusal", "upper", "Upper"):
            v_key = "upper"
        elif view_label in ("lower_occlusal", "lower", "Down"):
            v_key = "lower"
        elif view_label in ("right_buccal", "right", "Right", "left_buccal", "left", "Left", "lateral"):
            v_key = "right"

        boxes = detections_sv.xyxy
        scores = detections_sv.confidence if detections_sv.confidence is not None else np.ones(len(boxes), dtype=np.float32)
        classes = detections_sv.class_id if detections_sv.class_id is not None else np.zeros(len(boxes), dtype=int)

        v_map = VIEW_CLASS_TO_FDI.get(v_key, CLASS_TO_FDI)

        parsed_detections: list[ToothDetection] = []
        for box, score, cls_id in zip(boxes, scores, classes):
            fdi = v_map.get(int(cls_id), None)

            # Mirror coordinates and remap FDI if mirrored
            if should_mirror:
                x1, y1, x2, y2 = box
                box = (w - x2, y1, w - x1, y2)
                if fdi is not None:
                    fdi = MIRROR_FDI.get(fdi, fdi)

            parsed_detections.append(
                ToothDetection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    fdi=fdi,
                    score=float(score),
                    class_id=int(cls_id),
                )
            )

        return ToothDetectionResult(detections=parsed_detections, image_shape=(h, w))

"""YOLO26 Tooth Detector wrapper supporting unified and view-specific FDI inference.

YOLO26 features:
- Native end-to-end NMS-free one-to-one detection head
- Lighter detection head without DFL
- Small-Target-Aware Label Assignment (STAL) optimized for dental landmarks
- Anatomical FDI sequence and deduplication post-processing
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from dinodental.data.converter_yolo import ALL_FDI_LABELS, CLASS_TO_FDI, MIRROR_FDI, VIEW_CLASS_TO_FDI


def get_repo_root() -> Path:
    """Find repository root by walking upward until pyproject.toml or .git is encountered."""
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return p.parents[4]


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
    """YOLO26 FDI Tooth Detector with clinical sequence constraints."""

    def __init__(
        self,
        weights: str | Path | dict[str, str | Path],
        device: str = "cpu",
        conf: float = 0.20,
        iou: float = 0.7,
        imgsz: int = 1024,
        apply_fdi_postprocessing: bool = True,
    ):
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = int(imgsz)
        self.apply_fdi_postprocessing = apply_fdi_postprocessing
        self._models: dict[str, YOLO] = {}

        def _load_yolo(w_path: str | Path) -> YOLO:
            try:
                return YOLO(str(w_path))
            except Exception as exc:
                from dinodental.utils.hf_hub import download_checkpoint

                print(f"[YoloToothDetector] Local load failed ({exc}); downloading molora/best.pt from Hugging Face Hub...")
                hf_path = download_checkpoint("molora/best.pt", force_download=False)
                return YOLO(str(hf_path))

        if isinstance(weights, (str, Path)):
            # Single unified model
            self._models["unified"] = _load_yolo(weights)
        elif isinstance(weights, dict):
            for k, w in weights.items():
                self._models[k] = _load_yolo(w)

    @classmethod
    def from_hf_views(
        cls,
        repo_id: str = "ahmedbassuni61/Dental-AI-3D-Simulator",
        subfolder: str = "yolo26n_views",
        device: str | int = "cpu",
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 1024,
        apply_fdi_postprocessing: bool = True,
        revision: str = "main",
    ) -> YoloToothDetector:
        """Convenience loader for the view-specific YOLO models from Hugging Face."""
        from dinodental.utils.hf_hub import download_view_weights

        weights = download_view_weights(repo_id=repo_id, subfolder=subfolder, revision=revision)
        return cls(
            weights=weights,
            device=str(device),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            apply_fdi_postprocessing=apply_fdi_postprocessing,
        )

    @classmethod
    def from_molora_unified(
        cls,
        weights: str | Path | None = None,
        device: str | int = "cpu",
        conf: float = 0.15,
        iou: float = 0.7,
        imgsz: int = 1024,
        apply_fdi_postprocessing: bool = True,
        search_roots: Sequence[str | Path] | None = None,
        repo_id: str = "ahmedbassuni61/Dental-AI-3D-Simulator",
        revision: str = "main",
    ) -> YoloToothDetector:
        """Load unified 32-class MoLoRA FDI detector (Stage 2 champion checkpoint first).

        Resolves across standard local candidates:
        1. Explicit `weights` argument if provided
        2. `runs/train_molora/stage2_unfrozen/weights/best.pt` (Stage 2 champion, 94.62% DSC)
        3. `runs/train_molora/unified_3expert/weights/best.pt` (Stage 1 frozen backbone)
        4. `weights/molora/best.pt`
        5. `weights/yolo/best.pt`
        6. `weights/yolo_unified/best.pt`
        7. `weights/yolo_views/front/best.pt` (32-class permanent tooth baseline)
        8. Hugging Face Hub download fallback
        """
        repo_root = get_repo_root()

        resolved_path: str | None = None
        if weights is not None:
            w_path = Path(weights)
            if w_path.exists() and w_path.is_file():
                resolved_path = str(w_path)

        if resolved_path is None:
            roots = [Path(r) for r in search_roots] if search_roots else [
                repo_root / "weights" / "molora" / "best.pt",
                repo_root / "weights" / "yolo" / "best.pt",
                repo_root / "weights" / "yolo_molora_32class" / "best.pt",
                repo_root / "runs" / "train_molora" / "stage2_unfrozen" / "weights" / "best.pt",
                repo_root / "runs" / "train_molora" / "unified_3expert" / "weights" / "best.pt",
                repo_root / "weights" / "yolo_unified" / "best.pt",
                repo_root / "weights" / "yolo_views" / "front" / "best.pt",
            ]
            for cand in roots:
                if cand.exists() and cand.is_file():
                    resolved_path = str(cand)
                    break

        if resolved_path is None:
            try:
                from dinodental.utils.hf_hub import download_checkpoint

                resolved_path = str(download_checkpoint(
                    filename="molora/best.pt",
                    repo_id=repo_id,
                    revision=revision,
                ))
            except Exception:
                front_cand = repo_root / "weights" / "yolo_views" / "front" / "best.pt"
                resolved_path = str(front_cand) if front_cand.exists() else "yolo11n.pt"

        return cls(
            weights={"unified": resolved_path},
            device=str(device),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            apply_fdi_postprocessing=apply_fdi_postprocessing,
        )

    @classmethod
    def from_yolo26m_views(
        cls,
        views: tuple[str, ...] = ("front", "upper", "lower"),
        repo_id: str = "ahmedbassuni61/Dental-AI-3D-Simulator",
        subfolder: str = "yolo26m_views",
        device: str | int = "cpu",
        conf: float = 0.15,
        iou: float = 0.7,
        imgsz: int = 1024,
        apply_fdi_postprocessing: bool = True,
        search_roots: Sequence[str | Path] | None = None,
        revision: str = "main",
    ) -> YoloToothDetector:
        """Load view-specific YOLO26m checkpoints (local HPC/repo first, HF fallback).

        Uses `conf=0.15` to match the validated `post_0.15_0.15_iou_off` configuration.
        """
        from dinodental.utils.hf_hub import download_view_weights

        repo_root = get_repo_root()
        roots = [Path(r) for r in search_roots] if search_roots else [
            repo_root / "weights" / "yolo_views",
            repo_root / "ckpts" / "yolo26m_views",
            repo_root / "runs" / "train_scratch",
        ]

        weights: dict[str, str] = {}
        missing: list[str] = []
        for view in views:
            found = None
            for root in roots:
                for cand in (root / view / "best.pt", root / view / "weights" / "best.pt"):
                    if cand.exists() and cand.is_file():
                        found = str(cand)
                        break
                if found:
                    break
            if found:
                weights[view] = found
            else:
                missing.append(view)

        if missing:
            downloaded = download_view_weights(
                repo_id=repo_id,
                subfolder=subfolder,
                views=tuple(missing),
                revision=revision,
            )
            weights.update(downloaded)

        return cls(
            weights=weights,
            device=str(device),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            apply_fdi_postprocessing=apply_fdi_postprocessing,
        )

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

    def _apply_fdi_postprocessing(
        self, detections: list[ToothDetection], view_label: str
    ) -> list[ToothDetection]:
        """Apply clinical FDI deduplication and anatomical midline alignment."""
        if len(detections) <= 1:
            return detections

        # 1. Deduplication per FDI class: keep highest confidence detection
        seen: dict[int, ToothDetection] = {}
        no_fdi: list[ToothDetection] = []
        for det in sorted(detections, key=lambda d: d.score, reverse=True):
            if det.fdi is None:
                no_fdi.append(det)
            elif det.fdi not in seen:
                seen[det.fdi] = det

        filtered = list(seen.values()) + no_fdi
        if len(filtered) < 2:
            return filtered

        # 2. Midline mirror swap correction across front, upper, and lower views
        view_key = (view_label or "").lower()
        if "upper" in view_key:
            midline_pairs = [(11, 21)]
        elif "lower" in view_key or "down" in view_key:
            midline_pairs = [(41, 31)]
        elif view_key in ("frontal", "front", "center", "unified", "all", ""):
            midline_pairs = [(11, 21), (41, 31)]
        else:
            midline_pairs = [(11, 21), (41, 31)]

        for right_fdi, left_fdi in midline_pairs:
            det_right = next((d for d in filtered if d.fdi == right_fdi), None)
            det_left = next((d for d in filtered if d.fdi == left_fdi), None)
            if det_right and det_left:
                x_right = (det_right.bbox[0] + det_right.bbox[2]) / 2.0
                x_left = (det_left.bbox[0] + det_left.bbox[2]) / 2.0
                if x_right > x_left:
                    det_right.fdi, det_left.fdi = det_left.fdi, det_right.fdi
                    det_right.class_id, det_left.class_id = det_left.class_id, det_right.class_id

        # Sort detections horizontally (image left to right) for clean clinical presentation
        filtered.sort(key=lambda d: (d.bbox[0] + d.bbox[2]) / 2.0)
        return filtered

    def predict(self, image_bgr: np.ndarray, view_label: str = "frontal") -> ToothDetectionResult:
        """Run tooth detection and return FDI predictions."""
        h, w = image_bgr.shape[:2]
        model, should_mirror = self._get_model(view_label)

        img = image_bgr
        if should_mirror:
            img = cv2.flip(img, 1)

        results = model.predict(
            img,
            imgsz=self.imgsz,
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
        elif view_label in ("unified", "all", "32class", ""):
            v_key = "front"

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

        if self.apply_fdi_postprocessing:
            detections = self._apply_fdi_postprocessing(detections, view_label)

        return ToothDetectionResult(detections=detections, image_shape=(h, w))

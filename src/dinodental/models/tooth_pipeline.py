"""End-to-end SegmentAnyTooth-style pipeline orchestrating YOLO26 detection and SAM segmentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .sam_segmenter import SamToothSegmenter
from .yolo_detector import ToothDetectionResult, YoloToothDetector
from ..postprocess.rules import PostProcessParams, postprocess_instances


@dataclass
class ToothInstancePrediction:
    mask: np.ndarray  # bool (H, W)
    fdi: int | None
    score: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class ToothPipelinePrediction:
    instances: list[ToothInstancePrediction] = field(default_factory=list)
    fdi_raster: np.ndarray | None = None
    image_shape: tuple[int, int] = (0, 0)

    @property
    def masks(self) -> list[np.ndarray]:
        return [i.mask for i in self.instances]

    @property
    def fdis(self) -> list[int | None]:
        return [i.fdi for i in self.instances]

    @property
    def scores(self) -> list[float]:
        return [i.score for i in self.instances]

    @property
    def boxes(self) -> list[tuple[float, float, float, float]]:
        return [i.bbox for i in self.instances]


class ToothFdiPipeline:
    """End-to-end dental FDI detection and instance segmentation pipeline."""

    def __init__(
        self,
        detector: YoloToothDetector,
        segmenter: SamToothSegmenter | None = None,
        postprocess_params: PostProcessParams | None = None,
    ):
        self.detector = detector
        self.segmenter = segmenter or SamToothSegmenter()
        self.postprocess_params = postprocess_params or PostProcessParams()

    def predict(
        self,
        image_bgr: np.ndarray,
        view_label: str = "frontal",
        apply_postprocessing: bool = True,
    ) -> ToothPipelinePrediction:
        """Run full pipeline: detect boxes -> segment masks -> postprocess."""
        h, w = image_bgr.shape[:2]

        # Step 1: Detect teeth with YOLO11
        det_result = self.detector.predict(image_bgr, view_label=view_label)
        if not det_result.detections:
            return ToothPipelinePrediction(
                instances=[],
                fdi_raster=np.zeros((h, w), dtype=np.uint8),
                image_shape=(h, w),
            )

        boxes = det_result.boxes_xyxy
        fdis = det_result.fdis
        scores = det_result.scores

        # Step 2: Segment masks with SAM
        raw_masks = self.segmenter.segment(image_bgr, boxes)

        # Step 3: Post-processing
        if apply_postprocessing and raw_masks:
            clean_masks, clean_fdis, clean_scores, raster = postprocess_instances(
                masks=raw_masks,
                fdis=fdis,
                scores=scores,
                params=self.postprocess_params,
                view_label=view_label,
            )
        else:
            clean_masks = raw_masks
            clean_fdis = fdis
            clean_scores = scores
            raster = np.zeros((h, w), dtype=np.uint8)
            for m, fdi in zip(clean_masks, clean_fdis):
                if fdi is not None and m.any():
                    raster[m] = int(fdi)

        # Re-derive bounding boxes from clean masks
        instances: list[ToothInstancePrediction] = []
        for m, fdi, sc in zip(clean_masks, clean_fdis, clean_scores):
            if not m.any():
                continue
            ys, xs = np.where(m)
            box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
            instances.append(
                ToothInstancePrediction(
                    mask=m,
                    fdi=fdi,
                    score=sc,
                    bbox=box,
                )
            )

        return ToothPipelinePrediction(
            instances=instances,
            fdi_raster=raster,
            image_shape=(h, w),
        )

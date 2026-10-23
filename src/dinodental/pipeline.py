"""Top-level modular orchestration for dental AI diagnosis.

Coordinates:
1. View identification: front (32 FDI classes), upper (16 FDI classes), and lower (16 FDI classes)
2. Tooth detection with view-specific trained YOLO models & SAM segmentation
3. Odontogram permanent dentition & missing teeth analysis
4. DINOv2 per-tooth multi-label fault classification
5. Dental arch alignment and crowding analysis
6. Comprehensive clinical diagnostic report generation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .models.fault_encoder import (
    DinoV2FaultClassifier,
    attach_faults_to_instances,
)
from .models.sam_segmenter import SamToothSegmenter
from .models.tooth_pipeline import ToothFdiPipeline, ToothPipelinePrediction
from .models.view_classifier import CANONICAL_VIEWS, DentalViewClassifier
from .models.yolo_detector import YoloToothDetector
from .odontogram.arch import ArchAlignmentResult, estimate_arch_crowding_from_boxes
from .odontogram.fdi import OdontogramStatus, analyze_odontogram
from .report.generator import generate_dental_report
from .report.schema import DentalReport, ToothWithFaults


@dataclass
class DentalCaseInput:
    """Clinical case input comprising one or more intraoral photographic views."""

    case_id: str
    images: dict[str, np.ndarray | str | Path]  # mapping view_label (front, upper, lower, etc.) -> image
    patient_id: str | None = None
    expected_permanent_teeth: int = 32


@dataclass
class DentalCaseOutput:
    """Complete diagnostic case result with odontogram, tooth pathologies, and clinical report."""

    case_id: str
    report: DentalReport
    odontogram: OdontogramStatus
    teeth: list[ToothWithFaults]
    view_predictions: dict[str, ToothPipelinePrediction] = field(default_factory=dict)
    arch_alignment: ArchAlignmentResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "report": self.report.to_dict(),
            "odontogram": self.odontogram.to_dict(),
            "teeth": [t.to_dict() for t in self.teeth],
            "arch_alignment": self.arch_alignment.to_dict() if self.arch_alignment else None,
        }


class DinoDentalPipeline:
    """Modular End-to-End Dental AI Diagnostic Pipeline.

    Strictly preserves clinical FDI tooth numbering:
    - Frontal view: 32 FDI classes (full dentition)
    - Upper occlusal view: 16 maxillary FDI classes (18..11, 21..28)
    - Lower occlusal view: 16 mandibular FDI classes (48..41, 31..38)
    """

    def __init__(
        self,
        tooth_pipeline: ToothFdiPipeline,
        fault_classifier: DinoV2FaultClassifier | None = None,
        view_classifier: DentalViewClassifier | None = None,
        fault_threshold: float = 0.5,
    ):
        self.tooth_pipeline = tooth_pipeline
        self.fault_classifier = fault_classifier or DinoV2FaultClassifier()
        self.view_classifier = view_classifier or DentalViewClassifier()
        self.fault_threshold = fault_threshold

    @classmethod
    def build_with_view_weights(
        cls,
        view_weights: dict[str, str | Path] | str | Path | None = None,
        sam_weights: str | Path | None = None,
        dinov2_backbone: str = "dinov2_vits14",
        dinov2_weights: str | Path | None = None,
        fault_threshold: float = 0.5,
        device: str = "cpu",
    ) -> DinoDentalPipeline:
        """Construct standard pipeline with trained YOLO weights (front, upper, lower) and SAM."""
        if view_weights is None:
            try:
                detector = YoloToothDetector.from_hf_views(
                    views=("front", "upper", "lower"),
                    device=device,
                )
            except Exception:
                detector = YoloToothDetector(weights="yolo11n.pt", device=device)
        elif isinstance(view_weights, (str, Path)):
            detector = YoloToothDetector(weights=view_weights, device=device)
        elif isinstance(view_weights, dict):
            detector = YoloToothDetector(weights=view_weights, device=device)
        else:
            raise TypeError(f"Invalid view_weights type: {type(view_weights)}")

        segmenter = SamToothSegmenter(weights=sam_weights, device=device)
        tooth_pipe = ToothFdiPipeline(detector=detector, segmenter=segmenter)
        fault_cls = DinoV2FaultClassifier(
            backbone_type=dinov2_backbone,
            checkpoint_path=dinov2_weights,
        )
        view_cls = DentalViewClassifier()

        return cls(
            tooth_pipeline=tooth_pipe,
            fault_classifier=fault_cls,
            view_classifier=view_cls,
            fault_threshold=fault_threshold,
        )

    # Convenience alias
    build_default = build_with_view_weights

    def _ensure_bgr_image(self, img_input: np.ndarray | str | Path) -> np.ndarray:
        """Safely load or validate BGR numpy array."""
        if isinstance(img_input, (str, Path)):
            path = Path(img_input)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f"Failed to read image with OpenCV: {path}")
            return img
        if isinstance(img_input, np.ndarray):
            return img_input
        raise TypeError(f"Unsupported image input type: {type(img_input)}")

    def run_image(
        self,
        image: np.ndarray | str | Path,
        view_label: str | None = None,
        case_id: str = "SINGLE_VIEW",
        fault_detections: Sequence[dict[str, Any]] | None = None,
    ) -> DentalCaseOutput:
        """Run complete detection, fault classification, and reporting on a single image."""
        img_bgr = self._ensure_bgr_image(image)

        # 1. Determine view if not provided
        if view_label is None or view_label not in CANONICAL_VIEWS:
            view_label, _ = self.view_classifier.predict_image(img_bgr)

        # Normalize view label to front (32), upper (16), lower (16)
        if "upper" in view_label.lower():
            v_key = "upper"
        elif "lower" in view_label.lower():
            v_key = "lower"
        else:
            v_key = "front"

        # 2. Detect teeth & segment masks with view model
        pred = self.tooth_pipeline.predict(img_bgr, view_label=v_key)

        # 3. Analyze odontogram from detected teeth
        detected_fdis = [i.fdi for i in pred.instances if i.fdi is not None]
        odontogram = analyze_odontogram(detected_fdis)

        # 4. Attach detected or classified faults onto each tooth instance (spatial mapping)
        teeth_with_faults = attach_faults_to_instances(
            instances=pred.instances,
            image_bgr=img_bgr,
            fault_classifier=self.fault_classifier,
            detected_faults=fault_detections,
            threshold=self.fault_threshold,
            view_label=v_key,
        )

        # 5. Arch crowding
        boxes = [i.bbox for i in pred.instances]
        crowding = estimate_arch_crowding_from_boxes(boxes)
        arch = ArchAlignmentResult(
            upper_crowding=crowding if v_key == "upper" else "none",
            lower_crowding=crowding if v_key == "lower" else "none",
            midline_displacement_mm=0.0,
            midline_status="Centered",
        )

        # 6. Generate clinical report
        report = generate_dental_report(
            case_id=case_id,
            odontogram=odontogram,
            teeth_with_faults=teeth_with_faults,
            arch_alignment=arch,
            views_examined=[v_key],
        )

        return DentalCaseOutput(
            case_id=case_id,
            report=report,
            odontogram=odontogram,
            teeth=teeth_with_faults,
            view_predictions={v_key: pred},
            arch_alignment=arch,
        )

    def run_case(
        self,
        case: DentalCaseInput,
        fault_detections_by_view: Mapping[str, Sequence[dict[str, Any]]] | None = None,
    ) -> DentalCaseOutput:
        """Run multi-model diagnosis on a multi-view case (front 32, upper 16, lower 16)."""
        case_images: dict[str, np.ndarray] = {
            v: self._ensure_bgr_image(img) for v, img in case.images.items()
        }

        view_preds: dict[str, ToothPipelinePrediction] = {}
        all_detected_fdis: set[int] = set()
        all_teeth_with_faults: list[ToothWithFaults] = []
        upper_boxes: list[tuple[float, float, float, float]] = []
        lower_boxes: list[tuple[float, float, float, float]] = []

        # Process each view with its respective 32/16/16 model
        for view, img_bgr in case_images.items():
            norm_view = view.lower()
            if "upper" in norm_view:
                v_label = "upper"  # 16 maxillary classes
            elif "lower" in norm_view:
                v_label = "lower"  # 16 mandibular classes
            elif "right" in norm_view:
                v_label = "right"
            elif "left" in norm_view:
                v_label = "left"
            else:
                v_label = "front"  # 32 full dentition classes

            pred = self.tooth_pipeline.predict(img_bgr, view_label=v_label)
            view_preds[v_label] = pred

            for inst in pred.instances:
                if inst.fdi is not None:
                    all_detected_fdis.add(inst.fdi)

            if v_label == "upper":
                upper_boxes.extend(pred.boxes)
            elif v_label == "lower":
                lower_boxes.extend(pred.boxes)

            # Attach detected faults or classify per detected tooth
            view_faults = fault_detections_by_view.get(v_label) if fault_detections_by_view else None
            view_teeth = attach_faults_to_instances(
                instances=pred.instances,
                image_bgr=img_bgr,
                fault_classifier=self.fault_classifier,
                detected_faults=view_faults,
                threshold=self.fault_threshold,
                view_label=v_label,
            )
            all_teeth_with_faults.extend(view_teeth)

        # De-duplicate teeth across views by highest confidence for each FDI
        best_tooth_by_fdi: dict[int, ToothWithFaults] = {}
        for t in all_teeth_with_faults:
            if t.fdi not in best_tooth_by_fdi or t.score > best_tooth_by_fdi[t.fdi].score:
                best_tooth_by_fdi[t.fdi] = t

        unified_teeth = sorted(best_tooth_by_fdi.values(), key=lambda x: x.fdi)

        # Comprehensive Odontogram
        odontogram = analyze_odontogram(all_detected_fdis)

        # Arch alignment
        arch = ArchAlignmentResult(
            upper_crowding=estimate_arch_crowding_from_boxes(upper_boxes, arch_type="upper"),
            lower_crowding=estimate_arch_crowding_from_boxes(lower_boxes, arch_type="lower"),
            midline_displacement_mm=0.0,
            midline_status="Centered",
        )

        # Generate diagnostic imaging report
        report = generate_dental_report(
            case_id=case.case_id,
            odontogram=odontogram,
            teeth_with_faults=unified_teeth,
            arch_alignment=arch,
            views_examined=list(case_images.keys()),
        )

        return DentalCaseOutput(
            case_id=case.case_id,
            report=report,
            odontogram=odontogram,
            teeth=unified_teeth,
            view_predictions=view_preds,
            arch_alignment=arch,
        )

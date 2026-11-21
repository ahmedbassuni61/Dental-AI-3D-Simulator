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

from .data.converter_yolo import VIEW_FDI_LABELS
from .models.caries_detector import CariesDinoV3Detector
from .models.fault_encoder import attach_faults_to_instances
from .models.sam_segmenter import SamToothSegmenter
from .models.tooth_pipeline import ToothFdiPipeline, ToothPipelinePrediction
from .models.view_classifier import CANONICAL_VIEWS, DentalViewClassifier
from .models.yolo_detector import YoloToothDetector
from .odontogram.arch import ArchAlignmentResult, estimate_arch_crowding_from_boxes
from .odontogram.fdi import PERMANENT_TEETH_32, OdontogramStatus, analyze_odontogram
from .postprocess.rules import PostProcessParams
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
    fault_detections_by_view: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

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
        view_classifier: DentalViewClassifier | None = None,
        fault_threshold: float = 0.5,
        caries_detector: CariesDinoV3Detector | None = None,
        fault_classifier: Any = None,
    ):
        self.tooth_pipeline = tooth_pipeline
        self.view_classifier = view_classifier
        self.fault_threshold = fault_threshold
        self.caries_detector = caries_detector
        self.fault_classifier = fault_classifier

    @classmethod
    def build_unified_molora(
        cls,
        molora_weights: str | Path | None = None,
        sam_weights: str | Path | None = "mobile_sam.pt",
        fault_threshold: float = 0.5,
        device: str = "cpu",
        yolo_conf: float = 0.15,
        yolo_imgsz: int = 1024,
        use_dinov3_caries: bool = True,
        caries_checkpoint: str | Path | None = "dinov3b_caries/best.pt",
        caries_config: str | Path | None = None,
        caries_score_thr: float = 0.25,
        view_classifier: DentalViewClassifier | None = None,
        **kwargs: Any,
    ) -> DinoDentalPipeline:
        """Construct official champion clinical pipeline with unified 32-class MoLoRA, MobileSAM, and DINOv3 Caries.

        Eliminates the DentalViewClassifier requirement (view.pt) by processing all intraoral
        perspectives (front, upper, lower, lateral) with the unified 32-class detector.
        """
        detector = YoloToothDetector.from_molora_unified(
            weights=molora_weights,
            device=device,
            conf=yolo_conf,
            imgsz=yolo_imgsz,
        )
        segmenter = SamToothSegmenter(weights=sam_weights, device=device)
        postproc_params = PostProcessParams(overlap_iou_threshold=None)
        tooth_pipe = ToothFdiPipeline(
            detector=detector,
            segmenter=segmenter,
            postprocess_params=postproc_params,
        )
        caries_det = (
            CariesDinoV3Detector(
                config_path=caries_config,
                checkpoint_path=caries_checkpoint,
                device=device,
                score_thr=caries_score_thr,
            )
            if use_dinov3_caries
            else None
        )

        return cls(
            tooth_pipeline=tooth_pipe,
            view_classifier=view_classifier,
            fault_threshold=fault_threshold,
            caries_detector=caries_det,
        )

    @classmethod
    def build_with_view_weights(
        cls,
        view_weights: dict[str, str | Path] | str | Path | None = None,
        sam_weights: str | Path | None = "mobile_sam.pt",
        fault_threshold: float = 0.5,
        device: str = "cpu",
        yolo_conf: float = 0.15,
        yolo_imgsz: int = 1024,
        use_dinov3_caries: bool = True,
        caries_checkpoint: str | Path | None = "dinov3b_caries/best.pt",
        caries_config: str | Path | None = None,
        caries_score_thr: float = 0.25,
        view_classifier_weights: str | Path | None = None,
        **kwargs: Any,
    ) -> DinoDentalPipeline:
        """Construct integrated clinical pipeline with view-specific or unified YOLO, SAM, and DINOv3 Caries."""
        if view_weights is None:
            try:
                detector = YoloToothDetector.from_molora_unified(
                    device=device,
                    conf=yolo_conf,
                    imgsz=yolo_imgsz,
                )
            except Exception:
                try:
                    detector = YoloToothDetector.from_yolo26m_views(
                        views=("front", "upper", "lower"),
                        conf=yolo_conf,
                        imgsz=yolo_imgsz,
                        device=device,
                    )
                except Exception:
                    detector = YoloToothDetector(weights="yolo11n.pt", conf=yolo_conf, imgsz=yolo_imgsz, device=device)
        elif isinstance(view_weights, (str, Path)):
            detector = YoloToothDetector(weights=view_weights, conf=yolo_conf, imgsz=yolo_imgsz, device=device)
        elif isinstance(view_weights, dict):
            detector = YoloToothDetector(weights=view_weights, conf=yolo_conf, imgsz=yolo_imgsz, device=device)
        else:
            raise TypeError(f"Invalid view_weights type: {type(view_weights)}")

        segmenter = SamToothSegmenter(weights=sam_weights, device=device)
        postproc_params = PostProcessParams(overlap_iou_threshold=None)
        tooth_pipe = ToothFdiPipeline(
            detector=detector,
            segmenter=segmenter,
            postprocess_params=postproc_params,
        )
        caries_det = (
            CariesDinoV3Detector(
                config_path=caries_config,
                checkpoint_path=caries_checkpoint,
                device=device,
                score_thr=caries_score_thr,
            )
            if use_dinov3_caries
            else None
        )
        view_cls = (
            DentalViewClassifier(
                weights_path=view_classifier_weights,
                device=device,
                pretrained=False,
            )
            if view_classifier_weights is not None
            else None
        )

        return cls(
            tooth_pipeline=tooth_pipe,
            view_classifier=view_cls,
            fault_threshold=fault_threshold,
            caries_detector=caries_det,
        )

    # Convenience alias: official champion pipeline
    build_default = build_unified_molora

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
        caries_score_thr: float | None = None,
    ) -> DentalCaseOutput:
        """Run complete detection, fault classification, and reporting on a single image."""
        img_bgr = self._ensure_bgr_image(image)

        # 1. Determine view if not provided (normalize 'front' / 'auto' / 'unified')
        raw_view = (view_label or "").strip().lower()
        if not raw_view or raw_view in ("auto", "unified"):
            if self.view_classifier is not None and raw_view == "auto":
                raw_view, _ = self.view_classifier.predict_image(img_bgr)
            else:
                raw_view = "unified"
        elif raw_view not in CANONICAL_VIEWS and raw_view not in ("front", "unified"):
            if not any(k in raw_view for k in ("upper", "lower", "front", "right", "left", "unified")):
                if self.view_classifier is not None:
                    raw_view, _ = self.view_classifier.predict_image(img_bgr)
                else:
                    raw_view = "unified"

        # Normalize view label to front (32), upper (16), lower (16), right (24), left (24), or unified (32)
        if "upper" in raw_view:
            v_key = "upper"
        elif "lower" in raw_view:
            v_key = "lower"
        elif any(k in raw_view for k in ("right", "lateral")):
            v_key = "right"
        elif "left" in raw_view:
            v_key = "left"
        elif raw_view in ("front", "frontal", "center"):
            v_key = "front"
        else:
            v_key = "unified"

        # 2. Detect teeth & segment masks with view or unified model
        pred = self.tooth_pipeline.predict(img_bgr, view_label=v_key)

        # 3. Perspective-aware odontogram analysis
        detected_fdis = [i.fdi for i in pred.instances if i.fdi is not None]
        expected_fdis = VIEW_FDI_LABELS.get(v_key, PERMANENT_TEETH_32)
        odontogram = analyze_odontogram(detected_fdis, expected=expected_fdis)

        # 4. Run DINOv3 caries detector if enabled and explicit detections were not passed
        resolved_faults = (
            list(fault_detections)
            if fault_detections is not None
            else (
                self.caries_detector.predict(img_bgr, score_thr=caries_score_thr)
                if self.caries_detector is not None
                else None
            )
        )

        # 5. Attach detected or classified faults onto each tooth instance (spatial mapping)
        teeth_with_faults = attach_faults_to_instances(
            instances=pred.instances,
            image_bgr=img_bgr,
            fault_classifier=self.fault_classifier,
            detected_faults=resolved_faults,
            threshold=self.fault_threshold,
            view_label=v_key,
        )

        # 6. Arch crowding
        boxes = [i.bbox for i in pred.instances]
        crowding = estimate_arch_crowding_from_boxes(boxes)
        arch = ArchAlignmentResult(
            upper_crowding=crowding if v_key in ("upper", "unified") else "none",
            lower_crowding=crowding if v_key in ("lower", "unified") else "none",
            midline_displacement_mm=0.0,
            midline_status="Centered",
        )

        # 7. Generate clinical report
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
            fault_detections_by_view={v_key: list(resolved_faults or [])},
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
        collected_faults_by_view: dict[str, list[dict[str, Any]]] = {}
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
            if fault_detections_by_view is not None:
                view_faults = fault_detections_by_view.get(v_label)
            elif self.caries_detector is not None:
                view_faults = self.caries_detector.predict(img_bgr)
            else:
                view_faults = None
            collected_faults_by_view[v_label] = list(view_faults or [])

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
            fault_detections_by_view=collected_faults_by_view,
        )

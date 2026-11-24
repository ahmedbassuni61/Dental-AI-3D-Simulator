"""Modular neural networks and pipelines for tooth detection, segmentation, and caries diagnosis."""

from __future__ import annotations

# YOLO Detection
try:
    from .yolo.detector import ToothDetection, ToothDetectionResult, YoloToothDetector
except ImportError:
    from .yolo_detector import ToothDetection, ToothDetectionResult, YoloToothDetector

# SAM Segmentation
try:
    from .sam.segmenter import SamToothSegmenter, load_ultralytics_sam
except ImportError:
    from .sam_segmenter import SamToothSegmenter, load_ultralytics_sam

# Caries Detection & Pathology Attachment
try:
    from .caries.detector import CariesDinoV3Detector
except ImportError:
    from .caries_detector import CariesDinoV3Detector

try:
    from .caries.fault_encoder import (
        assign_detected_faults_to_teeth,
        attach_faults_to_instances,
    )
except ImportError:
    from .fault_encoder import (
        assign_detected_faults_to_teeth,
        attach_faults_to_instances,
    )

# 3D TeethSAM Surface Segmentation
try:
    from .teethsam_3d import (
        DentalGraphCutSmoother,
        FaultLifter,
        MeshSegmenter3D,
        TeethSAMInferenceEngine,
        ToothProjector,
        export_unity_grouped_obj,
    )
except ImportError:
    pass

# View Classifier (Legacy)
try:
    from .view_classifier.classifier import DentalViewClassifier
except ImportError:
    try:
        from tools.benchmarks.legacy_view_classifier import DentalViewClassifier
    except ImportError:
        DentalViewClassifier = None  # type: ignore

# End-to-End Pipeline
from .tooth_pipeline import (
    ToothFdiPipeline,
    ToothInstancePrediction,
    ToothPipelinePrediction,
)

__all__ = [
    "CariesDinoV3Detector",
    "assign_detected_faults_to_teeth",
    "attach_faults_to_instances",
    "SamToothSegmenter",
    "load_ultralytics_sam",
    "ToothFdiPipeline",
    "ToothInstancePrediction",
    "ToothPipelinePrediction",
    "ToothDetection",
    "ToothDetectionResult",
    "YoloToothDetector",
    "MeshSegmenter3D",
    "TeethSAMInferenceEngine",
    "ToothProjector",
    "FaultLifter",
    "DentalGraphCutSmoother",
    "export_unity_grouped_obj",
]
if DentalViewClassifier is not None:
    __all__.append("DentalViewClassifier")

"""Modular neural networks and pipelines for tooth detection, segmentation, and caries diagnosis."""

from __future__ import annotations

import sys

# Top-level model subsystems
from yolo.detector import ToothDetection, ToothDetectionResult, YoloToothDetector
import yolo.moe as yolo_moe

# Safe unpickling alias for any old checkpoints serialized with dinodental.models.moe
sys.modules["dinodental.models.moe"] = yolo_moe
sys.modules["dinodental.models.moe.modules"] = sys.modules.get("yolo.moe.modules", yolo_moe.modules)

from sam.segmenter import SamToothSegmenter, load_ultralytics_sam
from caries.detector import CariesDinoV3Detector
from caries.fault_encoder import (
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)

try:
    from teethsam_3d import (
        DentalGraphCutSmoother,
        FaultLifter,
        MeshSegmenter3D,
        TeethSAMInferenceEngine,
        ToothProjector,
        export_unity_grouped_obj,
    )
except ImportError:
    pass

try:
    from view_classifier.classifier import DentalViewClassifier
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

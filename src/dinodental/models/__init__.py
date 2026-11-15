"""Modular neural networks and pipelines for tooth detection, segmentation, and fault classification."""

from .fault_encoder import (
    DinoV2Backbone,
    DinoV2FaultClassifier,
    ToothFaultClassifier,
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)
from .caries_detector import CariesDinoV3Detector
from .sam_segmenter import (
    SamToothSegmenter,
    load_ultralytics_sam,
)
from .tooth_pipeline import (
    ToothFdiPipeline,
    ToothInstancePrediction,
    ToothPipelinePrediction,
)
from .view_classifier import (
    CANONICAL_VIEWS,
    DentalViewClassifier,
)
from .yolo_detector import (
    ToothDetection,
    ToothDetectionResult,
    YoloToothDetector,
)

__all__ = [
    "CariesDinoV3Detector",
    "DinoV2Backbone",
    "DinoV2FaultClassifier",
    "ToothFaultClassifier",
    "assign_detected_faults_to_teeth",
    "attach_faults_to_instances",
    "SamToothSegmenter",
    "load_ultralytics_sam",
    "ToothFdiPipeline",
    "ToothInstancePrediction",
    "ToothPipelinePrediction",
    "CANONICAL_VIEWS",
    "DentalViewClassifier",
    "ToothDetection",
    "ToothDetectionResult",
    "YoloToothDetector",
]

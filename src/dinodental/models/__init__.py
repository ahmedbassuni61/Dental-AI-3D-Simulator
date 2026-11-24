"""Modular neural networks and pipelines for tooth detection, segmentation, and caries diagnosis."""

from .caries_detector import CariesDinoV3Detector
from .fault_encoder import (
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)
from .sam_segmenter import (
    SamToothSegmenter,
    load_ultralytics_sam,
)
from .tooth_pipeline import (
    ToothFdiPipeline,
    ToothInstancePrediction,
    ToothPipelinePrediction,
)
from .yolo_detector import (
    ToothDetection,
    ToothDetectionResult,
    YoloToothDetector,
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
]

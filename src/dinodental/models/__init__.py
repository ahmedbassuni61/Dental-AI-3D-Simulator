"""Modular neural networks and pipelines for tooth detection, segmentation, and fault classification."""

from .fault_encoder import (
    DinoV2Backbone,
    DinoV2FaultClassifier,
    ToothFaultClassifier,
    ToothPatch,
    ToothRoiExtractor,
    attach_faults_to_instances,
)
from .sam_segmenter import SamToothSegmenter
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
    "DinoV2Backbone",
    "DinoV2FaultClassifier",
    "ToothFaultClassifier",
    "ToothPatch",
    "ToothRoiExtractor",
    "attach_faults_to_instances",
    "SamToothSegmenter",
    "ToothFdiPipeline",
    "ToothInstancePrediction",
    "ToothPipelinePrediction",
    "CANONICAL_VIEWS",
    "DentalViewClassifier",
    "ToothDetection",
    "ToothDetectionResult",
    "YoloToothDetector",
]

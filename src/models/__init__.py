"""Modular neural networks and pipelines for tooth detection, segmentation, and caries diagnosis."""

from __future__ import annotations

import sys
from pathlib import Path

# Subsystem package imports
from . import yolo as _yolo
from . import sam as _sam
from . import caries as _caries

from .yolo.detector import ToothDetection, ToothDetectionResult, YoloToothDetector
from .yolo import moe as yolo_moe

# Safe unpickling aliases for checkpoints serialized with dinodental.models.moe
sys.modules["dinodental.models.moe"] = yolo_moe
sys.modules["dinodental.models.moe.modules"] = sys.modules.get("src.models.yolo.moe.modules", yolo_moe.modules)

from .sam.segmenter import SamToothSegmenter, load_ultralytics_sam
from .caries.detector import CariesDinoV3Detector
from .caries.fault_encoder import (
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)

try:
    from . import teethsam_3d as _teethsam_3d
    from .teethsam_3d import (
        DentalGraphCutSmoother,
        FaultLifter,
        MeshSegmenter3D,
        TeethSAMInferenceEngine,
        ToothProjector,
        export_unity_grouped_obj,
    )
except ImportError:
    _teethsam_3d = None

try:
    from . import view_classifier as _view_classifier
    from .view_classifier.classifier import DentalViewClassifier
except ImportError:
    _view_classifier = None
    DentalViewClassifier = None  # type: ignore

# Register cross-namespace aliases for direct, model-centric, and legacy access
_subpackages = {
    "yolo": _yolo,
    "sam": _sam,
    "caries": _caries,
    "teethsam_3d": _teethsam_3d,
    "view_classifier": _view_classifier,
}
for name, mod in _subpackages.items():
    if mod is not None:
        sys.modules.setdefault(name, mod)
        sys.modules.setdefault(f"models.{name}", mod)
        sys.modules.setdefault(f"dinodental.models.{name}", mod)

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

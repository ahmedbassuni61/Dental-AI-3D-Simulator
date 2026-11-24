"""Backward-compatibility shim for YOLO26 Tooth Detector.

Re-exports from `dinodental.models.yolo.detector` to ensure 100% backward
compatibility with existing tests and scripts.
"""

from .yolo.detector import ToothDetection, ToothDetectionResult, YoloToothDetector

__all__ = [
    "ToothDetection",
    "ToothDetectionResult",
    "YoloToothDetector",
]

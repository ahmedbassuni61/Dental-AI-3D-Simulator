"""Self-contained Caries Detection & Pathology Subsystem."""

from .detector import CariesDinoV3Detector
from .fault_encoder import (
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)

__all__ = [
    "CariesDinoV3Detector",
    "assign_detected_faults_to_teeth",
    "attach_faults_to_instances",
]

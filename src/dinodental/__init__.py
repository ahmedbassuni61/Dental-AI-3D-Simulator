"""DinoDental: Modular Multi-Model Dental AI Pipeline.

Workflow:
1. Multi-view tooth FDI detection (Front: 32, Upper: 16, Lower: 16) with YOLO & SAM
2. Odontogram permanent dentition analysis & missing teeth detection
3. Pathology & fault detection with AlphaDent 4-class (YOLO26m), Zenodo Caries (DINOv3-Base), or DINOv2
4. Diagnostic imaging and clinical report generation
"""

from .odontogram import (
    PERMANENT_TEETH_32,
    PERMANENT_TEETH_28,
    OdontogramStatus,
    analyze_odontogram,
    get_tooth_name,
    missing_teeth,
)
from .report import (
    DentalReport,
    Finding,
    ToothFaultAnnotation,
    ToothWithFaults,
    generate_dental_report,
)
from .pipeline import (
    DentalCaseInput,
    DentalCaseOutput,
    DinoDentalPipeline,
)
from .models.fault_encoder import (
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)
from .models.caries_detector import CariesDinoV3Detector

__version__ = "0.4.0"

__all__ = [
    "DinoDentalPipeline",
    "CariesDinoV3Detector",
    "assign_detected_faults_to_teeth",
    "attach_faults_to_instances",
    "DentalCaseInput",
    "DentalCaseOutput",
    "DentalReport",
    "Finding",
    "ToothFaultAnnotation",
    "ToothWithFaults",
    "generate_dental_report",
    "OdontogramStatus",
    "analyze_odontogram",
    "get_tooth_name",
    "missing_teeth",
    "PERMANENT_TEETH_32",
    "PERMANENT_TEETH_28",
]

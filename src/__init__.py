"""DinoDental: Modular Multi-Model Dental AI Pipeline.

Workflow:
1. Multi-view tooth FDI detection (Front: 32, Upper: 16, Lower: 16) with YOLO & SAM
2. Odontogram permanent dentition analysis & missing teeth detection
3. Caries & pathology detection with Zenodo Caries (DINOv3-Base) and AlphaDent 4-class (YOLO26m)
4. Diagnostic imaging and clinical report generation
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src, detection, and repo root are in sys.path
_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SRC_DIR.parent

for _p in [str(_SRC_DIR), str(_SRC_DIR / "detection"), str(_REPO_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Alias sys.modules['dinodental'] to this module
_self = sys.modules[__name__]
sys.modules["dinodental"] = _self
if not hasattr(_self, "__path__"):
    _self.__path__ = [str(_SRC_DIR)]

# Submodule aliasing helper
class _DinoDentalAliasFinder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname.startswith("dinodental."):
            sub = fullname[len("dinodental."):]
            src_name = f"{__name__}.{sub}" if __name__ != "dinodental" else sub
            if src_name in sys.modules:
                mod = sys.modules[src_name]
                sys.modules[fullname] = mod
                return getattr(mod, "__spec__", None)
            if sub in sys.modules:
                mod = sys.modules[sub]
                sys.modules[fullname] = mod
                return getattr(mod, "__spec__", None)
        return None

if not any(getattr(f, "__name__", None) == "_DinoDentalAliasFinder" for f in sys.meta_path):
    sys.meta_path.insert(0, _DinoDentalAliasFinder)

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
from .models.caries import (
    CariesDinoV3Detector,
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)
from . import models

# Synchronize submodule aliases
for _sub in [
    "data", "evaluation", "models", "odontogram", "postprocess",
    "report", "surface3d", "utils", "pipeline", "detection",
]:
    _src_sub = f"{__name__}.{_sub}" if __name__ != "dinodental" else None
    if _src_sub and _src_sub in sys.modules and f"dinodental.{_sub}" not in sys.modules:
        sys.modules[f"dinodental.{_sub}"] = sys.modules[_src_sub]
    elif _sub in sys.modules and f"dinodental.{_sub}" not in sys.modules:
        sys.modules[f"dinodental.{_sub}"] = sys.modules[_sub]

for _sub in ["yolo", "sam", "caries", "teethsam_3d", "view_classifier"]:
    _m = getattr(models, f"_{_sub}", None) or getattr(models, _sub, None)
    if _m is not None:
        sys.modules.setdefault(_sub, _m)
        sys.modules.setdefault(f"models.{_sub}", _m)
        sys.modules.setdefault(f"dinodental.models.{_sub}", _m)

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

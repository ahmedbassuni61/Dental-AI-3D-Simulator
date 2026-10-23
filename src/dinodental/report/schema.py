"""Schema definitions for dental findings, tooth-fault annotations, and clinical reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import numpy as np

from ..odontogram.fdi import OdontogramStatus, get_tooth_name
from ..odontogram.arch import ArchAlignmentResult


@dataclass
class ToothFaultAnnotation:
    """Pathology or condition detected on a specific tooth."""

    fault_name: str  # e.g. "caries", "restoration", "crown", "abrasion", "calculus", "fracture"
    probability: float
    severity: str = "detected"  # "mild", "moderate", "severe", "detected"
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_name": self.fault_name,
            "probability": round(float(self.probability), 4),
            "severity": self.severity,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass
class ToothWithFaults:
    """Individual tooth instance with identity, geometry, and detected faults."""

    fdi: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    score: float  # tooth detection confidence
    faults: list[ToothFaultAnnotation] = field(default_factory=list)
    mask: np.ndarray | None = None  # (H, W) bool mask
    view_label: str = "frontal"
    tooth_name: str = ""

    def __post_init__(self) -> None:
        if not self.tooth_name and 11 <= self.fdi <= 48:
            self.tooth_name = get_tooth_name(self.fdi)

    @property
    def has_faults(self) -> bool:
        return len(self.faults) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fdi": self.fdi,
            "tooth_name": self.tooth_name,
            "bbox": [round(float(c), 1) for c in self.bbox],
            "score": round(float(self.score), 4),
            "view_label": self.view_label,
            "faults": [f.to_dict() for f in self.faults],
            "has_mask": self.mask is not None and self.mask.any(),
        }


@dataclass(frozen=True)
class Finding:
    """Structured atomic dental observation (compatible with Grand Challenge/Bitemark schema)."""

    item: str
    value: str
    source: str
    tooth_fdi: int | None = None
    side: str | None = None
    arch: str | None = None
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "value": self.value,
            "source": self.source,
            "tooth_fdi": self.tooth_fdi,
            "side": self.side,
            "arch": self.arch,
            "confidence": round(float(self.confidence), 4),
            "metadata": dict(self.metadata),
        }


@dataclass
class DentalReport:
    """Comprehensive diagnostic imaging and dental pathology report."""

    case_id: str
    summary: str
    full_text: str
    odontogram: OdontogramStatus
    findings: list[Finding] = field(default_factory=list)
    teeth: list[ToothWithFaults] = field(default_factory=list)
    arch_alignment: ArchAlignmentResult | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "summary": self.summary,
            "full_text": self.full_text,
            "odontogram": self.odontogram.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
            "teeth": [t.to_dict() for t in self.teeth],
            "arch_alignment": self.arch_alignment.to_dict() if self.arch_alignment else None,
            "warnings": list(self.warnings),
        }

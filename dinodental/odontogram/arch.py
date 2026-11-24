"""Dental arch alignment, crowding assessment, and midline analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass
class ArchAlignmentResult:
    """Clinical assessment of dental arch alignment and midline."""

    upper_crowding: str  # "none", "mild", "moderate", "severe"
    lower_crowding: str
    midline_displacement_mm: float
    midline_status: str  # "Centered", "Slightly deviated", "Deviated"

    def to_dict(self) -> dict[str, object]:
        return {
            "upper_crowding": self.upper_crowding,
            "lower_crowding": self.lower_crowding,
            "midline_displacement_mm": round(self.midline_displacement_mm, 2),
            "midline_status": self.midline_status,
        }


def interpret_midline_displacement(displacement_mm: float) -> str:
    """Interpret dental midline displacement relative to facial midline in mm."""
    abs_d = abs(float(displacement_mm))
    if abs_d <= 0.5:
        return "Centered"
    if abs_d <= 2.0:
        return "Slightly deviated"
    return "Deviated"


def estimate_arch_crowding_from_boxes(
    tooth_boxes: Sequence[tuple[float, float, float, float]],
    arch_type: str = "upper",
) -> str:
    """Heuristic / rule-based arch crowding estimation from tooth box spacing and overlaps."""
    if len(tooth_boxes) < 4:
        return "mild"

    # Sort boxes horizontally
    sorted_boxes = sorted(tooth_boxes, key=lambda b: (b[0] + b[2]) / 2.0)
    overlaps: list[float] = []
    for i in range(len(sorted_boxes) - 1):
        b1 = sorted_boxes[i]
        b2 = sorted_boxes[i + 1]
        overlap_x = max(0.0, b1[2] - b2[0])
        w1 = max(1.0, b1[2] - b1[0])
        overlaps.append(overlap_x / w1)

    mean_overlap = float(np.mean(overlaps)) if overlaps else 0.0
    if mean_overlap > 0.25:
        return "severe"
    if mean_overlap > 0.12:
        return "moderate"
    if mean_overlap > 0.03:
        return "mild"
    return "none"

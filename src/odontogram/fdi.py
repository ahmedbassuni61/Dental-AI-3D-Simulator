"""FDI World Dental Federation tooth notation, odontogram analysis, and missing teeth detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


# Quadrants:
# Q1: Upper Right (Maxillary Right) -> 18 to 11
# Q2: Upper Left (Maxillary Left)   -> 21 to 28
# Q3: Lower Left (Mandibular Left)   -> 31 to 38
# Q4: Lower Right (Mandibular Right) -> 41 to 48

PERMANENT_TEETH_32: tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
    38, 37, 36, 35, 34, 33, 32, 31,
    41, 42, 43, 44, 45, 46, 47, 48,
)

PERMANENT_TEETH_28: tuple[int, ...] = (
    17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27,
    37, 36, 35, 34, 33, 32, 31,
    41, 42, 43, 44, 45, 46, 47,
)

THIRD_MOLARS: tuple[int, ...] = (18, 28, 38, 48)

TOOTH_POSITION_NAMES: dict[int, str] = {
    1: "Central Incisor",
    2: "Lateral Incisor",
    3: "Canine",
    4: "First Premolar",
    5: "Second Premolar",
    6: "First Molar",
    7: "Second Molar",
    8: "Third Molar (Wisdom Tooth)",
}

QUADRANT_NAMES: dict[int, str] = {
    1: "Maxillary Right (Q1)",
    2: "Maxillary Left (Q2)",
    3: "Mandibular Left (Q3)",
    4: "Mandibular Right (Q4)",
}


def get_quadrant(fdi: int) -> int:
    """Return quadrant number (1 to 4) for a given FDI tooth number."""
    q = fdi // 10
    if q not in (1, 2, 3, 4):
        raise ValueError(f"Invalid permanent FDI tooth number: {fdi}")
    return q


def get_arch(fdi: int) -> str:
    """Return arch ('maxilla' or 'mandible')."""
    return "maxilla" if get_quadrant(fdi) in (1, 2) else "mandible"


def get_side(fdi: int) -> str:
    """Return side ('right' or 'left')."""
    return "right" if get_quadrant(fdi) in (1, 4) else "left"


def get_tooth_position(fdi: int) -> int:
    """Return position from midline (1: central incisor to 8: third molar)."""
    pos = fdi % 10
    if not 1 <= pos <= 8:
        raise ValueError(f"Invalid tooth position in FDI number: {fdi}")
    return pos


def get_tooth_type(fdi: int) -> str:
    """Return descriptive tooth type name."""
    pos = get_tooth_position(fdi)
    return TOOTH_POSITION_NAMES[pos]


def get_tooth_name(fdi: int) -> str:
    """Return complete anatomical name for the FDI tooth."""
    q = get_quadrant(fdi)
    q_name = QUADRANT_NAMES[q].split(" (")[0]
    t_name = get_tooth_type(fdi)
    return f"{q_name} {t_name} (FDI #{fdi})"


def missing_teeth(
    present: Sequence[int],
    expected: Sequence[int] | None = None,
) -> list[int]:
    """Identify missing teeth by subtracting present FDI set from expected set."""
    if expected is None:
        expected = PERMANENT_TEETH_32
    present_set = {int(v) for v in present}
    return [int(v) for v in expected if int(v) not in present_set]


@dataclass
class OdontogramStatus:
    """Comprehensive odontogram status of patient's permanent dentition."""

    present_fdis: list[int] = field(default_factory=list)
    missing_fdis: list[int] = field(default_factory=list)
    missing_excluding_third_molars: list[int] = field(default_factory=list)
    third_molars_present: dict[int, bool] = field(default_factory=dict)
    quadrant_summary: dict[int, dict[str, list[int]]] = field(default_factory=dict)
    completeness_pct: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "present_fdis": self.present_fdis,
            "missing_fdis": self.missing_fdis,
            "missing_excluding_third_molars": self.missing_excluding_third_molars,
            "third_molars_present": self.third_molars_present,
            "quadrant_summary": self.quadrant_summary,
            "completeness_pct": round(self.completeness_pct, 1),
        }


def analyze_odontogram(
    detected_fdis: Iterable[int],
    expected: Sequence[int] | None = None,
) -> OdontogramStatus:
    """Analyze detected tooth FDI set and generate an OdontogramStatus."""
    present_sorted = sorted({int(x) for x in detected_fdis if 11 <= int(x) <= 48})
    present_set = set(present_sorted)

    if expected is None:
        expected = PERMANENT_TEETH_32

    absent = [t for t in expected if t not in present_set]
    absent_no_3rd = [t for t in PERMANENT_TEETH_28 if t not in present_set]

    # Third molars breakdown
    third_molars = {tm: (tm in present_set) for tm in THIRD_MOLARS}

    # Quadrant breakdown
    quad_summary: dict[int, dict[str, list[int]]] = {}
    for q in (1, 2, 3, 4):
        q_expected = [t for t in expected if get_quadrant(t) == q]
        q_present = [t for t in present_sorted if get_quadrant(t) == q]
        q_missing = [t for t in q_expected if t not in present_set]
        quad_summary[q] = {
            "present": q_present,
            "missing": q_missing,
        }

    total_expected = len(expected)
    completeness = (len(present_sorted) / total_expected * 100.0) if total_expected else 0.0

    return OdontogramStatus(
        present_fdis=present_sorted,
        missing_fdis=absent,
        missing_excluding_third_molars=absent_no_3rd,
        third_molars_present=third_molars,
        quadrant_summary=quad_summary,
        completeness_pct=completeness,
    )

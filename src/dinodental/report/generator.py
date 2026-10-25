"""Clinical report assembly engine generating structured diagnostic reports."""

from __future__ import annotations

from typing import Iterable, Sequence

from ..odontogram.fdi import (
    QUADRANT_NAMES,
    OdontogramStatus,
    get_quadrant,
    get_tooth_name,
)
from ..odontogram.arch import ArchAlignmentResult
from .schema import DentalReport, Finding, ToothWithFaults

FAULT_DISPLAY_NAMES = {
    "caries": "Dental Caries",
    "d": "Deciduous Caries (d)",
    "d_perm": "Permanent Caries (D)",
    "deciduous_caries": "Deciduous Caries (d)",
    "permanent_caries": "Permanent Caries (D)",
    "deep_caries": "Deep Caries",
    "periapical_lesion": "Periapical Lesion",
    "retained_root": "Retained Root",
    "impacted": "Impacted Tooth",
    "restoration": "Restoration (Filling)",
    "filling": "Restoration (Filling)",
    "crown": "Prosthetic Crown",
    "abrasion": "Enamel Abrasion / Attrition",
    "calculus": "Dental Calculus (Tartar)",
    "fracture": "Tooth Fracture",
}


def format_fault_label(name: str) -> str:
    """Format pathology name with clinical naming and distinction."""
    n = str(name).strip()
    if n in ("D", "permanent_caries"):
        return "Permanent Caries (D)"
    if n in ("d", "deciduous_caries"):
        return "Deciduous Caries (d)"
    return FAULT_DISPLAY_NAMES.get(n.lower(), n.replace("_", " ").title())


def is_caries_fault(name: str) -> bool:
    """Check if fault name represents active dental decay."""
    n = str(name).strip().lower()
    return "caries" in n or n in ("d", "decay", "cavity")


def generate_dental_report(
    case_id: str,
    odontogram: OdontogramStatus,
    teeth_with_faults: Sequence[ToothWithFaults],
    arch_alignment: ArchAlignmentResult | None = None,
    views_examined: Sequence[str] = ("frontal",),
    warnings: Sequence[str] = (),
) -> DentalReport:
    """Assemble a complete clinical diagnostic dental imaging report."""
    findings: list[Finding] = []

    # 1. Odontogram findings
    missing_str = ", ".join(f"#{f}" for f in odontogram.missing_fdis) if odontogram.missing_fdis else "None"
    findings.append(
        Finding(
            item="missing_teeth",
            value=missing_str,
            source="Odontogram-FDI-Inventory",
            confidence=1.0,
            metadata={"missing_fdis": odontogram.missing_fdis},
        )
    )

    # 2. Tooth fault findings
    teeth_by_fdi: dict[int, ToothWithFaults] = {t.fdi: t for t in teeth_with_faults}
    for t in teeth_with_faults:
        for fault in t.faults:
            findings.append(
                Finding(
                    item=f"tooth_fault_{fault.fault_name}",
                    value=f"Detected ({fault.probability:.1%})",
                    source="DinoDental-Detector",
                    tooth_fdi=t.fdi,
                    confidence=fault.probability,
                    metadata={"fault": fault.fault_name},
                )
            )

    # 3. Arch findings
    if arch_alignment is not None:
        findings.append(
            Finding(
                item="upper_crowding",
                value=arch_alignment.upper_crowding,
                source="Arch-Alignment-Analyzer",
                arch="maxilla",
            )
        )
        findings.append(
            Finding(
                item="lower_crowding",
                value=arch_alignment.lower_crowding,
                source="Arch-Alignment-Analyzer",
                arch="mandible",
            )
        )
        findings.append(
            Finding(
                item="midline_status",
                value=arch_alignment.midline_status,
                source="Arch-Alignment-Analyzer",
                metadata={"displacement_mm": arch_alignment.midline_displacement_mm},
            )
        )

    # 4. Generate Narrative Summary
    total_present = len(odontogram.present_fdis)
    teeth_with_pathology = [t for t in teeth_with_faults if t.has_faults]

    summary_parts = [
        f"Case {case_id}: Analyzed {len(views_examined)} photographic view(s) ({', '.join(views_examined)}).",
        f"Identified {total_present}/32 permanent teeth ({odontogram.completeness_pct:.0f}% dentition completeness).",
    ]
    if odontogram.missing_fdis:
        summary_parts.append(f"Missing teeth noted at positions: {missing_str}.")
    else:
        summary_parts.append("Full permanent dentition present without missing teeth.")

    if teeth_with_pathology:
        fault_summary = []
        for t in teeth_with_pathology:
            fault_labels = ", ".join(f"{format_fault_label(f.fault_name)} ({f.probability:.0%})" for f in t.faults)
            fault_summary.append(f"#{t.fdi}: {fault_labels}")
        summary_parts.append(f"Detected pathological findings on {len(teeth_with_pathology)} tooth/teeth: {'; '.join(fault_summary)}.")
    else:
        summary_parts.append("No active dental caries, restorations, or pathological defects detected on assessed teeth.")

    if arch_alignment:
        summary_parts.append(
            f"Arch crowding is {arch_alignment.upper_crowding} (upper) and {arch_alignment.lower_crowding} (lower); "
            f"dental midline is {arch_alignment.midline_status.lower()}."
        )

    narrative_summary = " ".join(summary_parts)

    # 5. Full Markdown Document Assembly
    lines: list[str] = [
        f"# Dental Diagnostic Imaging & Odontogram Report",
        f"",
        f"**Case / Patient ID:** `{case_id}`  ",
        f"**Views Evaluated:** {', '.join(f'`{v}`' for v in views_examined)}  ",
        f"**Completeness:** {total_present}/32 Permanent Teeth ({odontogram.completeness_pct:.1f}%)  ",
        f"",
        f"---",
        f"",
        f"## 1. Dentition Status & Odontogram",
        f"",
        f"- **Present Permanent Teeth ({total_present}):** "
        + (", ".join(f"#{f}" for f in odontogram.present_fdis) if odontogram.present_fdis else "None"),
        f"- **Missing Teeth ({len(odontogram.missing_fdis)}):** {missing_str}",
    ]

    # Third molars note
    tm_status = [f"#{tm}: {'Present' if pr else 'Absent'}" for tm, pr in odontogram.third_molars_present.items()]
    lines.append(f"- **Third Molars (Wisdom Teeth):** {', '.join(tm_status)}")
    lines.append("")

    # Quadrant breakdown
    lines.append("### Quadrant Breakdown")
    for q in (1, 2, 3, 4):
        q_info = odontogram.quadrant_summary.get(q, {})
        pres = q_info.get("present", [])
        miss = q_info.get("missing", [])
        q_name = QUADRANT_NAMES[q]
        p_str = ", ".join(f"#{t}" for t in pres) if pres else "None"
        m_str = ", ".join(f"#{t}" for t in miss) if miss else "None"
        lines.append(f"- **{q_name}:** Present: [{p_str}] | Missing: [{m_str}]")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Tooth-by-Tooth Pathology Findings (DINOv2 + Multi-Model)",
        "",
    ])

    if teeth_with_pathology:
        lines.append("| FDI | Anatomical Name | Detected Pathology / Finding | Confidence |")
        lines.append("|:---:|:---|:---|:---:|")
        for t in teeth_with_pathology:
            fault_desc = "<br>".join(f"• **{format_fault_label(f.fault_name)}**" for f in t.faults)
            conf_desc = "<br>".join(f"{f.probability:.1%}" for f in t.faults)
            lines.append(f"| **#{t.fdi}** | {t.tooth_name} | {fault_desc} | {conf_desc} |")
    else:
        lines.append("> [!NOTE]")
        lines.append("> All detected teeth appear sound without visible caries, restorations, or structural defects.")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Arch Alignment & Occlusion",
        "",
    ])
    if arch_alignment:
        lines.extend([
            f"- **Maxillary Arch Crowding:** `{arch_alignment.upper_crowding.title()}`",
            f"- **Mandibular Arch Crowding:** `{arch_alignment.lower_crowding.title()}`",
            f"- **Dental Midline Status:** `{arch_alignment.midline_status}` (displacement: `{arch_alignment.midline_displacement_mm:.1f} mm`)",
        ])
    else:
        lines.append("*Arch alignment assessment not computed (requires occlusal/frontal views).*")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Clinical Impressions & Recommendations",
        "",
    ])

    recommendations: list[str] = []
    has_caries = any(any(is_caries_fault(f.fault_name) for f in t.faults) for t in teeth_with_pathology)
    has_restoration = any(any(f.fault_name.lower() in ("restoration", "filling") for f in t.faults) for t in teeth_with_pathology)
    has_calculus = any(any(f.fault_name.lower() == "calculus" for f in t.faults) for t in teeth_with_pathology)
    has_abrasion = any(any(f.fault_name.lower() == "abrasion" for f in t.faults) for t in teeth_with_pathology)
    has_periapical = any(any("periapical" in f.fault_name.lower() for f in t.faults) for t in teeth_with_pathology)

    rec_idx = 1
    if has_caries:
        caries_teeth = [f"#{t.fdi}" for t in teeth_with_pathology if any(is_caries_fault(f.fault_name) for f in t.faults)]
        recommendations.append(f"{rec_idx}. **Restorative Intervention:** Dental caries identified on {', '.join(caries_teeth)}. Recommend clinical radiographic bitewing confirmation and appropriate restorative treatment.")
        rec_idx += 1
    if has_periapical:
        pa_teeth = [f"#{t.fdi}" for t in teeth_with_pathology if any("periapical" in f.fault_name.lower() for f in t.faults)]
        recommendations.append(f"{rec_idx}. **Endodontic Evaluation:** Suspected periapical lesion adjacent to {', '.join(pa_teeth)}. Recommend periapical radiograph and pulp vitality testing.")
        rec_idx += 1
    if has_calculus:
        calc_teeth = [f"#{t.fdi}" for t in teeth_with_pathology if any(f.fault_name == "calculus" for f in t.faults)]
        recommendations.append(f"2. **Periodontal Maintenance:** Supragingival/subgingival calculus observed on {', '.join(calc_teeth)}. Recommend scaling and prophylaxis.")
    if has_abrasion:
        recommendations.append(f"3. **Occlusal Assessment:** Incisal/cervical abrasion detected. Evaluate for bruxism, clenching, or acidic dietary erosion; consider protective occlusal splint.")
    if arch_alignment and (arch_alignment.upper_crowding in ("moderate", "severe") or arch_alignment.lower_crowding in ("moderate", "severe")):
        recommendations.append(f"4. **Orthodontic Consultation:** Significant arch crowding observed. Consider orthodontic alignment appraisal.")
    if not recommendations:
        recommendations.append("1. Routine preventative maintenance and 6-month dental checkup.")

    lines.extend(recommendations)

    if warnings:
        lines.extend([
            "",
            "> [!WARNING]",
            "> " + " ".join(warnings),
        ])

    full_report_text = "\n".join(lines)

    return DentalReport(
        case_id=case_id,
        summary=narrative_summary,
        full_text=full_report_text,
        odontogram=odontogram,
        findings=findings,
        teeth=list(teeth_with_faults),
        arch_alignment=arch_alignment,
        warnings=list(warnings),
    )

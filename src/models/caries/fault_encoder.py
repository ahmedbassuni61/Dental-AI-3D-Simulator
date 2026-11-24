"""Spatial Fault-to-Tooth Binding and Pathology Mapping.

Maps detected dental faults (Caries, Deciduous Caries, Permanent Caries,
Abrasion, Filling, Crown, Calculus) onto segmented tooth instances using
spatial intersection, containment priors, and segmentation mask overlap.
"""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from dinodental.report.schema import ToothFaultAnnotation, ToothWithFaults


def assign_detected_faults_to_teeth(
    instances: Sequence[Any],
    detected_faults: Sequence[dict[str, Any]],
    image_shape: tuple[int, int] | None = None,
    containment_threshold: float = 0.15,
    view_label: str = "frontal",
) -> list[ToothWithFaults]:
    """Map detected dental faults (Caries, Abrasion, Filling, etc.) to tooth instances.

    Uses spatial overlap (containment, intersection-over-fault, and center containment)
    to determine which FDI tooth each detected fault belongs to, rather than random assignment.
    """
    teeth: list[ToothWithFaults] = []
    for inst in instances:
        fdi = getattr(inst, "fdi", None)
        if fdi is None or int(fdi) <= 0:
            continue
        bbox = tuple(float(c) for c in getattr(inst, "bbox", (0.0, 0.0, 0.0, 0.0)))
        score = float(getattr(inst, "score", 1.0))
        mask = getattr(inst, "mask", None)
        teeth.append(
            ToothWithFaults(
                fdi=int(fdi),
                bbox=bbox,
                score=score,
                faults=[],
                mask=mask,
                view_label=view_label,
            )
        )

    if not teeth or not detected_faults:
        return teeth

    for fault in detected_faults:
        cname = fault.get("class_name") or fault.get("fault_name") or "fault"
        f_score = float(fault.get("score") or fault.get("confidence") or fault.get("probability", 1.0))
        fb = fault.get("bbox") or fault.get("box") or [0, 0, 0, 0]
        fx1, fy1, fx2, fy2 = [float(x) for x in fb]
        fault_area = max(1.0, (fx2 - fx1) * (fy2 - fy1))
        fcx = (fx1 + fx2) / 2.0
        fcy = (fy1 + fy2) / 2.0

        best_tooth = None
        best_score = -1.0

        for tooth in teeth:
            tx1, ty1, tx2, ty2 = tooth.bbox
            ix1 = max(fx1, tx1)
            iy1 = max(fy1, ty1)
            ix2 = min(fx2, tx2)
            iy2 = min(fy2, ty2)

            inter_w = max(0.0, ix2 - ix1)
            inter_h = max(0.0, iy2 - iy1)
            inter_area = inter_w * inter_h

            containment = inter_area / fault_area
            center_inside = (tx1 <= fcx <= tx2) and (ty1 <= fcy <= ty2)

            mask_bonus = 0.0
            if tooth.mask is not None and isinstance(tooth.mask, np.ndarray) and tooth.mask.ndim == 2 and tooth.mask.any():
                mh, mw = tooth.mask.shape[:2]
                mx1 = max(0, min(mw, int(round(fx1))))
                my1 = max(0, min(mh, int(round(fy1))))
                mx2 = max(mx1, min(mw, int(round(fx2))))
                my2 = max(my1, min(mh, int(round(fy2))))
                if mx2 > mx1 and my2 > my1:
                    m_pixels = float(np.sum(tooth.mask[my1:my2, mx1:mx2]))
                    mask_bonus = min(0.35, m_pixels / fault_area)

            overlap_score = containment + (0.5 if center_inside else 0.0) + mask_bonus

            if overlap_score > best_score:
                best_score = overlap_score
                best_tooth = tooth

        if best_tooth is not None and best_score >= containment_threshold:
            # Preserve clinical distinction between deciduous ('d') and permanent ('D') caries
            c_str = str(cname)
            if c_str == "d":
                normalized_name = "deciduous_caries"
            elif c_str == "D":
                normalized_name = "permanent_caries"
            else:
                normalized_name = c_str.lower()

            best_tooth.faults.append(
                ToothFaultAnnotation(
                    fault_name=normalized_name,
                    probability=f_score,
                    severity="detected",
                    confidence=f_score,
                )
            )

    return teeth


def attach_faults_to_instances(
    instances: Sequence[Any],
    image_bgr: np.ndarray,
    fault_classifier: Any = None,
    detected_faults: Sequence[dict[str, Any]] | None = None,
    threshold: float = 0.5,
    view_label: str = "frontal",
) -> list[ToothWithFaults]:
    """Attach detected faults or bounding box annotations onto tooth instances."""
    return assign_detected_faults_to_teeth(
        instances=instances,
        detected_faults=detected_faults or [],
        image_shape=image_bgr.shape[:2],
        containment_threshold=0.15,
        view_label=view_label,
    )

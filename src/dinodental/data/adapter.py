"""Dataset discovery and annotation parsing for IOP-Compass intraoral photographs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class DatasetConfig:
    """Typed view over dataset config."""

    name: str
    root: Path
    patient_dir_regex: str
    image_patterns: tuple[str, ...]
    annotation_pattern: str
    view_map: dict[str, str]
    views_required: tuple[str, ...]
    fdi_labels: tuple[int, ...]
    inference_long_side: int = 2048
    eval_long_side: int = 1024
    training_imgsz: int = 640

    @property
    def fdi_to_index(self) -> dict[int, int]:
        """FDI code -> 0-based index."""
        return {fdi: i for i, fdi in enumerate(self.fdi_labels)}

    @property
    def index_to_fdi(self) -> dict[int, int]:
        """0-based index -> FDI code."""
        return {i: fdi for i, fdi in enumerate(self.fdi_labels)}


def load_dataset_config(path: str | Path) -> DatasetConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    ds = raw["dataset"]
    res = raw.get("resolution", {})

    image_patterns = ds.get("image_patterns")
    if not image_patterns:
        if "image_pattern" in ds:
            image_patterns = [ds["image_pattern"]]
        else:
            image_patterns = ["IOP_{view_token}_{pid}.png", "IOP_{view_token}_RawImage_{pid}.png"]

    return DatasetConfig(
        name=ds.get("name", "iop_compass"),
        root=Path(ds.get("root", ".")),
        patient_dir_regex=ds.get("patient_dir_regex", r"^Patient_(?P<pid>\d+)$"),
        image_patterns=tuple(image_patterns),
        annotation_pattern=ds.get("annotation_pattern", "IOP_{view_token}_{pid}.json"),
        view_map=dict(ds.get("view_map", {
            "Center": "frontal",
            "Left": "left_buccal",
            "Right": "right_buccal",
            "Upper": "upper_occlusal",
            "Down": "lower_occlusal"
        })),
        views_required=tuple(ds.get("views_required", [
            "frontal", "left_buccal", "right_buccal", "upper_occlusal", "lower_occlusal"
        ])),
        fdi_labels=tuple(int(x) for x in ds.get("fdi_labels", [
            11, 12, 13, 14, 15, 16, 17, 18,
            21, 22, 23, 24, 25, 26, 27, 28,
            31, 32, 33, 34, 35, 36, 37, 38,
            41, 42, 43, 44, 45, 46, 47, 48
        ])),
        inference_long_side=int(res.get("inference_long_side", 2048)),
        eval_long_side=int(res.get("eval_long_side", 1024)),
        training_imgsz=int(res.get("training_imgsz", 640)),
    )


def parse_fdi(value: Any) -> int | None:
    """Parse an FDI tooth code (returns None if invalid)."""
    if value is None:
        return None
    try:
        fdi = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    # 2-digit FDI: quadrants 1-4 for permanent dentition, teeth 1-8
    if fdi // 10 in (1, 2, 3, 4) and 1 <= fdi % 10 <= 8:
        return fdi
    # Also support primary teeth quadrants 5-8 if present
    if fdi // 10 in (5, 6, 7, 8) and 1 <= fdi % 10 <= 5:
        return fdi
    return None


@dataclass
class ToothInstance:
    """Single annotated tooth instance."""

    appearance_idx: int
    fdi: int | None
    pixel_area: float
    bbox: tuple[int, int, int, int]  # x_min, y_min, x_max, y_max
    centroid: tuple[float, float]
    contours: list[list[tuple[int, int]]]  # list of polygon contours
    raw_fdi: str | None = None

    @property
    def arch(self) -> str:
        if self.fdi is None:
            return "unknown"
        return "upper" if self.fdi // 10 in (1, 2, 5, 6) else "lower"

    @property
    def quadrant(self) -> int | None:
        return None if self.fdi is None else self.fdi // 10

    @property
    def is_valid(self) -> bool:
        return self.fdi is not None and self.pixel_area > 0 and len(self.contours) > 0


@dataclass
class ImageRecord:
    """Single intraoral photograph record with annotations."""

    patient_key: str  # e.g. "Patient_2"
    patient_id: str  # e.g. "2"
    view_token: str  # e.g. "Center"
    view_label: str  # e.g. "frontal"
    image_path: Path | None
    annotation_path: Path | None
    case_name: str | None = None
    width: int | None = None
    height: int | None = None
    instances: list[ToothInstance] = field(default_factory=list)

    @property
    def image_id(self) -> str:
        return f"{self.patient_key}_{self.view_token}"

    @property
    def is_complete(self) -> bool:
        return self.image_path is not None and self.image_path.exists() and self.annotation_path is not None and self.annotation_path.exists()


@dataclass
class PatientRecord:
    """Full 5-view clinical intraoral record of a patient."""

    patient_key: str
    patient_id: str
    images: dict[str, ImageRecord]  # view_label -> ImageRecord

    def is_complete(self, views_required: tuple[str, ...]) -> bool:
        return all(v in self.images and self.images[v].is_complete for v in views_required)


def _as_pairs(points: Any) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not points:
        return out
    for p in points:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            out.append((int(round(float(p[0]))), int(round(float(p[1])))))
    return out


def parse_annotation(path: Path) -> tuple[str | None, str | None, list[ToothInstance]]:
    """Parse an annotation JSON file supporting teeth and shapes schemas."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    source_pid = payload.get("patient_id")
    case_name = payload.get("case_name")
    instances: list[ToothInstance] = []

    if isinstance(payload.get("teeth"), list):
        for i, row in enumerate(payload["teeth"], start=1):
            contours_raw = row.get("contours") or []
            contours = [_as_pairs(c) for c in contours_raw]
            if not contours:
                single = _as_pairs(row.get("contour"))
                contours = [single] if single else []

            raw_fdi = row.get("FDI_NUM", row.get("fdi", row.get("label")))
            bbox = (
                int(row.get("x_min", 0)),
                int(row.get("y_min", 0)),
                int(row.get("x_max", 0)),
                int(row.get("y_max", 0)),
            )

            # Fallback bbox computation if missing
            if bbox == (0, 0, 0, 0) and contours:
                all_pts = [pt for c in contours for pt in c]
                if all_pts:
                    xs = [p[0] for p in all_pts]
                    ys = [p[1] for p in all_pts]
                    bbox = (min(xs), min(ys), max(xs), max(ys))

            centroid = (
                float(row.get("centroid_x", (bbox[0] + bbox[2]) / 2.0)),
                float(row.get("centroid_y", (bbox[1] + bbox[3]) / 2.0)),
            )

            instances.append(
                ToothInstance(
                    appearance_idx=int(row.get("appearance_idx", i)),
                    fdi=parse_fdi(raw_fdi),
                    pixel_area=float(row.get("pixel_area", 0.0) or 0.0),
                    bbox=bbox,
                    centroid=centroid,
                    contours=contours,
                    raw_fdi=None if raw_fdi is None else str(raw_fdi),
                )
            )
    elif isinstance(payload.get("shapes"), list):
        for i, shape in enumerate(payload["shapes"], start=1):
            pts = _as_pairs(shape.get("points"))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            raw_fdi = shape.get("label")
            bbox = (min(xs), min(ys), max(xs), max(ys))
            instances.append(
                ToothInstance(
                    appearance_idx=i,
                    fdi=parse_fdi(raw_fdi),
                    pixel_area=float(max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))),
                    bbox=bbox,
                    centroid=(sum(xs) / len(xs), sum(ys) / len(ys)),
                    contours=[pts],
                    raw_fdi=None if raw_fdi is None else str(raw_fdi),
                )
            )

    return source_pid, case_name, instances


def discover_patient(patient_dir: Path, config: DatasetConfig | None = None) -> PatientRecord | None:
    """Scan a single patient directory (e.g. Patient_2) and parse all views."""
    m = re.match(r"^Patient_(?P<pid>\d+)$", patient_dir.name)
    if not m:
        return None
    pid = m.group("pid")
    patient_key = patient_dir.name

    view_map = config.view_map if config else {
        "Center": "frontal",
        "Left": "left_buccal",
        "Right": "right_buccal",
        "Upper": "upper_occlusal",
        "Down": "lower_occlusal"
    }

    images: dict[str, ImageRecord] = {}

    for view_token, view_label in view_map.items():
        # Search for image
        img_candidates = [
            patient_dir / f"IOP_{view_token}_{pid}.png",
            patient_dir / f"IOP_{view_token}_RawImage_{pid}.png",
            patient_dir / f"IOP_{view_token}_{pid}.jpg",
            patient_dir / f"IOP_{view_token}_RawImage_{pid}.jpg",
        ]
        img_path = None
        for cand in img_candidates:
            if cand.exists():
                img_path = cand
                break

        # Search for annotation
        ann_candidates = [
            patient_dir / f"IOP_{view_token}_{pid}.json",
            patient_dir / f"IOP_{view_token}_annotation_{pid}.json",
        ]
        ann_path = None
        for cand in ann_candidates:
            if cand.exists():
                ann_path = cand
                break

        width, height = None, None
        case_name = None
        instances = []
        if ann_path and ann_path.exists():
            _, case_name, instances = parse_annotation(ann_path)

        if img_path and img_path.exists():
            try:
                from PIL import Image
                with Image.open(img_path) as pimg:
                    width, height = pimg.size
            except Exception:
                im = cv2.imread(str(img_path))
                if im is not None:
                    height, width = im.shape[:2]

        images[view_label] = ImageRecord(
            patient_key=patient_key,
            patient_id=pid,
            view_token=view_token,
            view_label=view_label,
            image_path=img_path,
            annotation_path=ann_path,
            case_name=case_name,
            width=width,
            height=height,
            instances=instances,
        )

    return PatientRecord(patient_key=patient_key, patient_id=pid, images=images)

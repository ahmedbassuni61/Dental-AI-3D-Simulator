"""Dataset manifest scanner and integrity audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .adapter import DatasetConfig, PatientRecord, discover_patient


@dataclass
class DatasetManifest:
    root: Path
    patients: dict[str, PatientRecord] = field(default_factory=dict)
    total_images: int = 0
    total_teeth: int = 0
    missing_views: dict[str, int] = field(default_factory=dict)

    @property
    def patient_keys(self) -> list[str]:
        return sorted(list(self.patients.keys()))


def build_manifest(root: Path, config: DatasetConfig | None = None) -> DatasetManifest:
    """Scan root directory and collect all patient records."""
    root = Path(root)
    patient_dirs = sorted([p for p in root.glob("Patient_*") if p.is_dir()])
    if not patient_dirs and root.exists():
        sub_patients = sorted([p for p in root.rglob("Patient_*") if p.is_dir()])
        if sub_patients:
            root = sub_patients[0].parent
            patient_dirs = sorted([p for p in root.glob("Patient_*") if p.is_dir()])

    manifest = DatasetManifest(root=root)

    from tqdm import tqdm

    for pdir in tqdm(patient_dirs, desc="Scanning patients"):
        prec = discover_patient(pdir, config=config)
        if prec is None:
            continue

        manifest.patients[prec.patient_key] = prec
        for view_label, im_rec in prec.images.items():
            if im_rec.is_complete:
                manifest.total_images += 1
                manifest.total_teeth += len(im_rec.instances)
            else:
                manifest.missing_views[view_label] = manifest.missing_views.get(view_label, 0) + 1

    return manifest

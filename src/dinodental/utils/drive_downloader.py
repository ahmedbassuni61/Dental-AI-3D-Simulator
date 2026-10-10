"""Google Drive dataset download and synchronization utilities."""

from __future__ import annotations

import os
import re
import shutil
import zipfile
from pathlib import Path

import gdown

DEFAULT_DRIVE_FOLDER_ID = "1excpeHPfB7o2YZ_jGyEAwg1Tay5bXBvw"
DEFAULT_DRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{DEFAULT_DRIVE_FOLDER_ID}"


def extract_drive_folder_id(url_or_id: str) -> str:
    """Extract folder ID from Google Drive URL or return raw ID."""
    m = re.search(r"folders/([a-zA-Z0-9_\-]+)", url_or_id)
    if m:
        return m.group(1)
    m = re.search(r"id=([a-zA-Z0-9_\-]+)", url_or_id)
    if m:
        return m.group(1)
    return url_or_id.strip()


def download_from_google_drive(
    url_or_id: str = DEFAULT_DRIVE_FOLDER_URL,
    output_dir: str | Path = "data/iop_compass_raw",
    quiet: bool = False,
) -> Path | None:
    """Download public dataset folder from Google Drive without cookie requirement."""
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    folder_id = extract_drive_folder_id(url_or_id)

    print(f"[*] Downloading dataset folder from Google Drive: id={folder_id}")
    print(f"[*] Target destination: {out_path}")

    try:
        # Crucial: use_cookies=False avoids 'Expecting value: line 1 column 1' JSON error on public links
        gdown.download_folder(
            id=folder_id,
            output=str(out_path),
            quiet=quiet,
            use_cookies=False,
            remaining_ok=True,
        )
        print("[+] Download complete.")

        # Find location of Patient_* folders (could be nested inside a downloaded subfolder)
        patient_samples = list(out_path.rglob("Patient_*"))
        if patient_samples:
            resolved_root = patient_samples[0].parent
            print(f"[+] Found {len(patient_samples)} patient folders in: {resolved_root}")
            return resolved_root
        return out_path
    except Exception as e:
        print(f"[!] Warning: Automated folder download encountered an issue: {e}")
        return None

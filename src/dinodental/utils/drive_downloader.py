"""Google Drive dataset download and synchronization utilities."""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

import gdown


DEFAULT_DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1excpeHPfB7o2YZ_jGyEAwg1Tay5bXBvw"


def download_from_google_drive(
    url_or_id: str = DEFAULT_DRIVE_FOLDER_URL,
    output_dir: str | Path = "data/iop_compass_raw",
    quiet: bool = False,
) -> bool:
    """Download dataset folder from Google Drive using gdown."""
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[*] Downloading dataset from Google Drive: {url_or_id}")
    print(f"[*] Target destination: {out_path}")

    try:
        # Check if ID or full URL
        if "drive.google.com" in url_or_id:
            gdown.download_folder(url=url_or_id, output=str(out_path), quiet=quiet, remaining_ok=True)
        else:
            gdown.download_folder(id=url_or_id, output=str(out_path), quiet=quiet, remaining_ok=True)
        print("[+] Download complete.")
        return True
    except Exception as e:
        print(f"[!] Warning: Automated folder download encountered an issue: {e}")
        print("[*] Note: If the Google Drive folder has restricted access or requires sign-in:")
        print("    1. Download the dataset zip directly from Drive in your browser.")
        print(f"    2. Extract it into: {out_path}")
        return False


def unpack_zip_if_present(zip_path: Path, extract_to: Path) -> bool:
    """Extract archive if present."""
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        return False
    print(f"[*] Unpacking archive: {zip_path} -> {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print("[+] Archive extraction complete.")
    return True

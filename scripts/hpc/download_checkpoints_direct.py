#!/usr/bin/env python3
"""Direct Google Drive downloader for 3DTeethSAM checkpoints on HPC."""

import os
import sys
import time
import urllib.request
from pathlib import Path

FILES = [
    {
        "name": "best.pth",
        "url": "https://drive.usercontent.google.com/download?id=1amHW73IP-eJ9Tu7toq_-n8USADplti8v&export=download&confirm=t",
        "expected_bytes": 1701295825,
        "targets": [
            Path("/nfs/slurm/alexgp008/DinoDental/ckpts/best.pth"),
        ],
    },
    {
        "name": "sam2.1_hiera_large.pt",
        "url": "https://drive.usercontent.google.com/download?id=1YItMXF0S8xtLOwj7QBZ0KAKcfxGjhbRy&export=download&confirm=t",
        "expected_bytes": 898083611,
        "targets": [
            Path("/nfs/slurm/alexgp008/DinoDental/ckpts/sam2.1_hiera_large.pt"),
            Path("/nfs/slurm/alexgp008/DinoDental/model/sam2/checkpoints/sam2.1_hiera_large.pt"),
        ],
    },
]


def download_file(url: str, dest: Path, expected_size: int, label: str) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"[{label}] Already exists ({dest.stat().st_size / (1024*1024):.1f} MB). Skipping download.")
        return True

    print(f"[{label}] Downloading to {dest} (~{expected_size / (1024*1024):.1f} MB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    t0 = time.time()
    downloaded = 0
    chunk_size = 1024 * 1024  # 1MB chunks

    with urllib.request.urlopen(req) as resp, open(dest, "wb") as f_out:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f_out.write(chunk)
            downloaded += len(chunk)
            if downloaded % (50 * 1024 * 1024) < chunk_size:
                elapsed = time.time() - t0
                rate = (downloaded / (1024 * 1024)) / (elapsed + 1e-6)
                pct = (downloaded / expected_size) * 100
                print(f"[{label}] {downloaded / (1024*1024):.1f} / {expected_size / (1024*1024):.1f} MB ({pct:.1f}%) at {rate:.2f} MB/s")

    elapsed = time.time() - t0
    rate = (downloaded / (1024 * 1024)) / (elapsed + 1e-6)
    print(f"[{label}] Finished in {elapsed:.1f}s ({rate:.2f} MB/s).")
    return True


def main():
    print("=" * 70)
    print("🚀 Starting High-Speed Checkpoint Ingestion on HPC Cluster")
    print("=" * 70)

    for item in FILES:
        primary_dest = item["targets"][0]
        download_file(item["url"], primary_dest, item["expected_bytes"], item["name"])
        
        # Link or copy to secondary targets
        for sec in item["targets"][1:]:
            sec.parent.mkdir(parents=True, exist_ok=True)
            if not sec.exists() or sec.stat().st_size != item["expected_bytes"]:
                print(f"Linking {primary_dest} -> {sec}")
                try:
                    os.link(str(primary_dest), str(sec))
                except OSError:
                    import shutil
                    shutil.copy2(str(primary_dest), str(sec))

    print("=" * 70)
    print("✅ All 3DTeethSAM checkpoints installed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run 3DTeethSAM segmentation on 01F4JV8X_upper.obj on HPC GPU."""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

REPO_ROOT = Path("/nfs/slurm/alexgp008/DinoDental")
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "dinodental" / "surface3d" / "teethsam"))
sys.path.insert(0, str(REPO_ROOT))

from dinodental.surface3d import MeshSegmenter3D

def main():
    obj_path = REPO_ROOT / "data" / "scans3d" / "01F4JV8X_upper.obj"
    out_dir = REPO_ROOT / "logs" / "output_3d" / "sample_upper_result"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("🦷 Starting 3DTeethSAM Deep Learning Segmentation on 01F4JV8X_upper.obj")
    print(f"Input: {obj_path}")
    print(f"Output Directory: {out_dir}")
    print("=" * 70)

    segmenter = MeshSegmenter3D(device="cuda:0")
    res = segmenter.segment_and_export_unity(
        mesh_path=obj_path,
        output_dir=out_dir,
        arch_type="upper",
        scale_to_meters=True,
    )

    print("=" * 70)
    print("✅ Segmentation & Unity Multi-Object Export Succeeded!")
    print(f"Total Vertices: {res['total_vertices']:,}")
    print(f"Total Faces: {res['total_faces']:,}")
    print(f"Gingiva Faces: {res['gum_faces']:,}")
    print(f"Unique Segments: {res['unique_segments']}")
    print("Parts Summary:")
    for part, faces in res["parts_summary"].items():
        print(f"  • {part}: {faces:,} faces")
    print("=" * 70)

if __name__ == "__main__":
    main()

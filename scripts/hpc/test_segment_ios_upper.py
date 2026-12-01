#!/usr/bin/env python3
"""Run 3DTeethSAM segmentation on ios_upper.stl on HPC GPU."""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "surface3d" / "teethsam"))
sys.path.insert(0, str(REPO_ROOT))

from dinodental.surface3d import MeshSegmenter3D

def main():
    stl_path = REPO_ROOT / "data" / "scans3d" / "ios_upper.stl"
    out_dir = REPO_ROOT / "logs" / "output_3d" / "ios_upper_result"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("🦷 Starting 3DTeethSAM Deep Learning Segmentation on ios_upper.stl")
    print(f"Input: {stl_path} ({stl_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Output Directory: {out_dir}")
    print("=" * 70)

    segmenter = MeshSegmenter3D(device="cuda:0")
    res = segmenter.segment_and_export_unity(
        mesh_path=stl_path,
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
    print(f"Generated OBJ: {res['output_obj']}")
    print(f"Generated MTL: {res['output_mtl']}")
    print(f"Generated GLB: {res['output_glb']}")
    print(f"Generated FBX: {res.get('output_fbx')}")
    wt = res.get("closed_teeth_watertight", {})
    if wt:
        print(f"Closed Teeth Watertight: {sum(1 for v in wt.values() if v)}/{len(wt)} ({wt})")
    print("=" * 70)

if __name__ == "__main__":
    main()

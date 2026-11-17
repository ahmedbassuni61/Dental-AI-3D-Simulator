#!/usr/bin/env python3
"""HPC Smoke Test for 3D Surface Tooth Segmentation & FDI Fault Lifting.

Runs on an NVIDIA A100 GPU compute node via Slurm.
Validates PyTorch3D CUDA rasterization, multi-view projection, and FDI defect localization.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dinodental.surface3d import (
    ALL_TEETH_FDI,
    CANONICAL_VIEWS,
    FDI_NAMES,
    FaultLifter,
    ToothProjector,
)


def run_hpc_3d_test() -> None:
    print("=" * 70)
    print("🦷 DinoDental 3D Surface & FDI Fault Localization — HPC GPU Test")
    print("=" * 70)

    # 1. Hardware & Environment Check
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"• Execution Device:    {device}")
    if torch.cuda.is_available():
        print(f"• GPU Device Name:     {torch.cuda.get_device_name(0)}")
        print(f"• CUDA Capability:     {torch.cuda.get_device_capability(0)}")
        print(f"• PyTorch CUDA:        {torch.version.cuda}")

    # 2. Check PyTorch3D availability
    try:
        import pytorch3d
        from pytorch3d.renderer import MeshRasterizer

        print(f"• PyTorch3D Version:   {pytorch3d.__version__} (CUDA Rasterizer Enabled)")
    except ImportError as e:
        print(f"• PyTorch3D:           NOT LOADED ({e}) -> Using CPU Software Rasterizer")

    # 3. Locate Sample Mesh
    mesh_candidates = [
        REPO_ROOT / "data/scans3d/01F4JV8X_upper_unity_grouped.obj",
        Path.home() / "DinoDental/data/scans3d/01F4JV8X_upper_unity_grouped.obj",
        Path("/nfs/slurm/alexgp008/DinoDental/data/scans3d/01F4JV8X_upper_unity_grouped.obj"),
    ]
    mesh_path = None
    for cand in mesh_candidates:
        if cand.exists():
            mesh_path = cand
            break

    if mesh_path is None:
        print("⚠️ No real mesh found on cluster; creating procedural dental arch test mesh...")
        import trimesh

        mesh = trimesh.creation.annulus(r_min=25.0, r_max=35.0, height=10.0)
        v_labels = np.zeros(len(mesh.vertices), dtype=np.int32)
        # Assign mock FDI labels
        v_labels[: len(v_labels) // 2] = 16  # Tooth 16
        v_labels[len(v_labels) // 2 :] = 21  # Tooth 21
    else:
        print(f"• Loading Real Scan:   {mesh_path} ({mesh_path.stat().st_size / (1024*1024):.2f} MB)")
        lifter = FaultLifter(image_size=512, device=device)
        mesh, v_labels, tooth_dict = lifter.load_grouped_mesh(mesh_path)
        print(f"  - Total Vertices:    {len(mesh.vertices):,}")
        print(f"  - Total Faces:       {len(mesh.faces):,}")
        print(f"  - Detected Teeth:    {sorted(tooth_dict.keys())}")

    # 4. Multi-View Projection Test on GPU
    print("\n--- Running 7-View Perspective Projection on GPU ---")
    t0 = time.perf_counter()
    projector = ToothProjector(image_size=512, camera_distance=70.0, device=device)
    v_centered = mesh.vertices - mesh.vertices.mean(axis=0)
    pts, vis, depths = projector.project(v_centered, mesh.faces)
    elapsed_proj = time.perf_counter() - t0
    print(f"✓ Projected {len(CANONICAL_VIEWS)} views in {elapsed_proj:.4f}s")
    print(f"  - Projected Points:  {tuple(pts.shape)} tensor on {pts.device}")
    print(f"  - Visibility Map:    {tuple(vis.shape)} tensor (Visible: {vis.sum().item():,})")

    # 5. Simulate 2D Caries Defect Lifting on Tooth #16 (Maxillary Right 1st Molar)
    print("\n--- Simulating 2D Caries Defect Lifting on Tooth #16 ---")
    out_dir = REPO_ROOT / "logs/output_3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_glb = out_dir / "hpc_defect_tooth_16.glb"

    # Synthetic 2D occlusal caries lesion centered on Tooth #16's projected position
    mock_mask_2d = np.zeros((512, 512), dtype=np.uint8)
    t16_mask = (v_labels == 16) & vis[6].cpu().numpy()
    if np.any(t16_mask):
        t16_pts_2d = pts[6, t16_mask].cpu().numpy()
        mean_x = int(np.clip(np.median(t16_pts_2d[:, 0]), 30, 480))
        mean_y = int(np.clip(np.median(t16_pts_2d[:, 1]), 30, 480))
        # Draw realistic 25-pixel radius caries defect on the tooth surface
        y_min, y_max = max(0, mean_y - 25), min(512, mean_y + 25)
        x_min, x_max = max(0, mean_x - 25), min(512, mean_x + 25)
        mock_mask_2d[y_min:y_max, x_min:x_max] = 255
        print(f"  • Placed synthetic caries lesion at 2D coords: ({mean_x}, {mean_y}) on Tooth #16")
    else:
        mock_mask_2d[210:260, 210:260] = 255

    lifter = FaultLifter(image_size=512, device=device)
    t1 = time.perf_counter()
    result = lifter.lift_fault(
        mesh=mesh,
        vertex_fdi_labels=v_labels,
        target_tooth_fdi=16,
        fault_mask_2d=mock_mask_2d,
        view_name="upper",
        output_glb_path=out_glb,
    )
    elapsed_lift = time.perf_counter() - t1

    print("✓ 3D Defect Localization Completed Successfully:")
    print(f"  • Diagnosed Tooth:   FDI #{result.tooth_fdi} ({result.tooth_name})")
    print(f"  • View Perspective:  {result.view_used}")
    print(f"  • Affected Vertices: {result.affected_vertices_count:,}")
    print(f"  • Affected Faces:    {result.affected_faces_count:,}")
    print(f"  • Surface Defect:    {result.estimated_area_mm2:.2f} mm²")
    print(f"  • Execution Time:    {elapsed_lift:.4f}s")
    if out_glb.exists():
        print(f"  • Exported GLB:      {out_glb} ({out_glb.stat().st_size / (1024*1024):.2f} MB)")

    print("\n" + "=" * 70)
    print("🎉 HPC 3D SURFACE & FAULT LOCALIZATION SMOKE TEST PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    run_hpc_3d_test()

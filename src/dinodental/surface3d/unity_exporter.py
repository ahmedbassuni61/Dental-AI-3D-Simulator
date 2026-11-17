"""Unity Multi-Object Grouped OBJ & GLB Exporter for Segmented Dental Meshes.

Exports a single .obj file with named object groups ('o gum_00', 'o tooth_11', ...)
scaled to Unity meters (0.001x), accompanied by .mtl materials and .glb binary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from dinodental.surface3d.fdi_constants import (
    CARIES_FAULT_COLOR_RGB255,
    FDI_COLORS_RGB255,
    FDI_NAMES,
    GINGIVA_COLOR_RGB255,
    HEALTHY_TOOTH_COLOR_RGB255,
)


def export_unity_grouped_obj(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    output_obj_path: str | Path,
    scale_to_meters: bool = True,
    write_mtl: bool = True,
    export_glb: bool = True,
    caries_teeth: set[int] | list[int] | None = None,
) -> dict[str, Any]:
    """Export segmented dental mesh to a single Unity-ready multi-object OBJ file.

    Args:
        mesh: Raw 3D mesh (Trimesh)
        labels: Integer array [V] of per-vertex segmentation labels (0 = gum, 11..48 = teeth)
        output_obj_path: Path where the output .obj will be written
        scale_to_meters: Whether to convert millimeters to Unity meters (* 0.001)
        write_mtl: Whether to generate a companion .mtl material library
        export_glb: Whether to also export a colorized .glb file for Gradio gr.Model3D
        caries_teeth: Optional set/list of FDI numbers diagnosed with caries (colored Red, others Green)

    Returns:
        Summary dict containing counts, file paths, and detected FDI classes.
    """
    output_obj_path = Path(output_obj_path)
    output_obj_path.parent.mkdir(parents=True, exist_ok=True)
    base_stem = output_obj_path.stem
    mtl_path = output_obj_path.parent / f"{base_stem}.mtl"
    glb_path = output_obj_path.parent / f"{base_stem}.glb"

    # 1. Scale coordinates (Unity uses meters, dental scans are in mm)
    if scale_to_meters:
        # Check if already in meters
        extents_max = mesh.extents.max()
        scale_factor = 0.001 if extents_max > 1.0 else 1.0
    else:
        scale_factor = 1.0

    vertices = mesh.vertices * scale_factor
    faces = mesh.faces
    face_labels = labels[faces]
    unique_ids = np.unique(labels)

    # 2. Generate companion .mtl material library if requested
    if write_mtl:
        with open(mtl_path, "w", encoding="utf-8") as f_mtl:
            f_mtl.write(f"# Material Library for {output_obj_path.name}\n\n")

            # Gingiva material
            gr, gg, gb = [c / 255.0 for c in GINGIVA_COLOR_RGB255]
            f_mtl.write("newmtl mat_gum_00\n")
            f_mtl.write(f"Kd {gr:.4f} {gg:.4f} {gb:.4f}\n")
            f_mtl.write(f"Ka {gr*0.5:.4f} {gg*0.5:.4f} {gb*0.5:.4f}\n")
            f_mtl.write("Ks 0.1000 0.1000 0.1000\nNs 20.0\nillum 2\n\n")

            # Tooth materials
            caries_set = {int(x) for x in caries_teeth} if caries_teeth is not None else None
            for seg_id in unique_ids:
                if seg_id == 0:
                    continue
                fdi = int(seg_id)
                if caries_set is not None:
                    col = CARIES_FAULT_COLOR_RGB255 if fdi in caries_set else HEALTHY_TOOTH_COLOR_RGB255
                else:
                    col = FDI_COLORS_RGB255.get(fdi, (230, 230, 230))
                tr, tg, tb = [c / 255.0 for c in col]
                f_mtl.write(f"newmtl mat_tooth_{fdi}\n")
                f_mtl.write(f"Kd {tr:.4f} {tg:.4f} {tb:.4f}\n")
                f_mtl.write(f"Ka {tr*0.5:.4f} {tg*0.5:.4f} {tb*0.5:.4f}\n")
                f_mtl.write("Ks 0.3000 0.3000 0.3000\nNs 45.0\nillum 2\n\n")

    # 3. Write a single .obj file with named object groups ('o part_name')
    parts_summary: dict[str, int] = {}
    with open(output_obj_path, "w", encoding="utf-8") as f_obj:
        f_obj.write("# Segmented Dental Arch for Unity (DinoDental Multi-Object Format)\n")
        if write_mtl:
            f_obj.write(f"mtllib {mtl_path.name}\n")

        # Write all vertices once (format: v x y z)
        for v in vertices:
            f_obj.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # Write faces grouped under each tooth/gum object name (OBJ uses 1-based indexing)
        for seg_id in unique_ids:
            # Majority rule: at least 2 vertices belong to this segment
            face_mask = np.sum(face_labels == seg_id, axis=1) >= 2
            part_faces = faces[face_mask]

            if len(part_faces) == 0:
                continue

            part_name = "gum_00" if seg_id == 0 else f"tooth_{int(seg_id)}"
            parts_summary[part_name] = len(part_faces)

            f_obj.write(f"\no {part_name}\n")
            if write_mtl:
                f_obj.write(f"usemtl mat_{part_name}\n")

            for face in part_faces:
                f_obj.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")

    # 4. Export colorized GLB for Gradio / Web viewers
    if export_glb:
        v_count = len(mesh.vertices)
        v_colors = np.full((v_count, 4), 220, dtype=np.uint8)
        # Gingiva
        v_colors[labels == 0, :3] = GINGIVA_COLOR_RGB255
        # Teeth
        caries_set = {int(x) for x in caries_teeth} if caries_teeth is not None else None
        for seg_id in unique_ids:
            if seg_id == 0:
                continue
            fdi = int(seg_id)
            if caries_set is not None:
                col = CARIES_FAULT_COLOR_RGB255 if fdi in caries_set else HEALTHY_TOOTH_COLOR_RGB255
            else:
                col = FDI_COLORS_RGB255.get(fdi, (230, 230, 230))
            v_colors[labels == seg_id, :3] = col
        v_colors[:, 3] = 255

        glb_mesh = mesh.copy()
        if scale_to_meters:
            glb_mesh.apply_scale(scale_factor)
        glb_mesh.visual.vertex_colors = v_colors
        glb_mesh.export(str(glb_path))

    return {
        "output_obj": output_obj_path,
        "output_mtl": mtl_path if write_mtl else None,
        "output_glb": glb_path if export_glb else None,
        "total_vertices": len(vertices),
        "total_faces": len(faces),
        "unique_segments": [int(s) for s in unique_ids],
        "parts_summary": parts_summary,
    }

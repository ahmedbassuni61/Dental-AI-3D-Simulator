"""Clinical FDI 2D-to-3D Fault Lifting & Surface Defect Localization.

Bridges 2D pathology detections (YOLO26m tooth FDI + DINOv3 caries masks)
with 3D intraoral surface meshes using camera raycasting and anatomical FDI gating.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from dinodental.surface3d.fdi_constants import (
    CARIES_FAULT_COLOR_RGB255,
    FDI_COLORS_RGB255,
    FDI_NAMES,
    GINGIVA_COLOR_RGB255,
    VIEW_NAME_TO_CANONICAL_INDEX,
)
from dinodental.surface3d.projector import ToothProjector

logger = logging.getLogger("dinodental.surface3d.fault_lifter")


@dataclass
class SurfaceDefectResult:
    """Summary of a 3D surface fault localization."""

    tooth_fdi: int
    tooth_name: str
    view_used: str
    affected_vertices_count: int
    affected_faces_count: int
    estimated_area_mm2: float
    output_glb_path: Path | None = None
    output_obj_path: Path | None = None


class FaultLifter:
    """Lifts 2D detected dental faults onto 3D tooth surfaces with FDI safety gating."""

    def __init__(
        self,
        image_size: int = 512,
        camera_distance: float = 70.0,
        device: str = "cuda",
        prefer_pytorch3d: bool = True,
    ) -> None:
        self.projector = ToothProjector(
            image_size=image_size,
            camera_distance=camera_distance,
            device=device,
            prefer_pytorch3d=prefer_pytorch3d,
        )
        self.image_size = image_size

    def load_grouped_mesh(
        self, mesh_path: str | Path
    ) -> tuple[trimesh.Trimesh, np.ndarray, dict[int, np.ndarray]]:
        """Load an OBJ mesh with object groupings ('o tooth_XX', 'o gum_00').

        Returns:
            unified_mesh: Combined trimesh.Trimesh
            vertex_fdi_labels: Array of shape [V] containing FDI integer per vertex (0 = gum)
            tooth_vertex_indices: Dict mapping FDI number -> array of vertex indices
        """
        mesh_path = Path(mesh_path)
        if not mesh_path.exists():
            raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

        # Parse OBJ line-by-line to preserve discrete object groups
        vertices_all: list[list[float]] = []
        faces_by_obj: dict[str, list[list[int]]] = {}
        curr_obj = "default"

        with open(mesh_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.strip().split()
                    vertices_all.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith("o "):
                    curr_obj = line.strip().split()[1]
                    if curr_obj not in faces_by_obj:
                        faces_by_obj[curr_obj] = []
                elif line.startswith("f "):
                    parts = line.strip().split()[1:]
                    face = [int(p.split("/")[0]) - 1 for p in parts[:3]]
                    if curr_obj not in faces_by_obj:
                        faces_by_obj[curr_obj] = []
                    faces_by_obj[curr_obj].append(face)

        v_np = np.array(vertices_all, dtype=np.float32)
        total_v = len(v_np)
        vertex_fdi = np.zeros(total_v, dtype=np.int32)
        tooth_indices: dict[int, list[int]] = {}

        all_faces: list[list[int]] = []
        for obj_name, obj_faces in faces_by_obj.items():
            if not obj_faces:
                continue
            all_faces.extend(obj_faces)
            f_arr = np.array(obj_faces, dtype=np.int64)
            obj_v_idx = np.unique(f_arr.flatten())

            if "tooth_" in obj_name:
                try:
                    fdi = int(obj_name.replace("tooth_", ""))
                    vertex_fdi[obj_v_idx] = fdi
                    tooth_indices[fdi] = obj_v_idx.tolist()
                except ValueError:
                    pass

        f_np = np.array(all_faces, dtype=np.int64) if all_faces else np.zeros((0, 3), dtype=np.int64)
        unified_mesh = trimesh.Trimesh(vertices=v_np, faces=f_np, process=False)
        tooth_v_dict = {fdi: np.array(idx, dtype=np.int64) for fdi, idx in tooth_indices.items()}

        return unified_mesh, vertex_fdi, tooth_v_dict

    def lift_fault(
        self,
        mesh: trimesh.Trimesh,
        vertex_fdi_labels: np.ndarray,
        target_tooth_fdi: int,
        fault_mask_2d: np.ndarray,
        view_name: str = "upper",
        output_glb_path: str | Path | None = None,
    ) -> SurfaceDefectResult:
        """Lift a 2D fault mask onto the 3D surface with anatomical FDI gating.

        Args:
            mesh: The intraoral 3D mesh
            vertex_fdi_labels: Array [V] with FDI tooth numbers (0 = gum)
            target_tooth_fdi: FDI number of the tooth diagnosed with the fault (e.g. 16)
            fault_mask_2d: Binary 2D mask [H, W] of the fault
            view_name: Viewing perspective ('upper', 'lower', 'front', etc.)
            output_glb_path: Optional path to save the colorized 3D model (.glb)
        """
        # Resolve canonical view index
        canonical_idx = VIEW_NAME_TO_CANONICAL_INDEX.get(view_name.lower(), 6)

        # Center mesh for camera projection
        v_orig = mesh.vertices.copy()
        center = v_orig.mean(axis=0)
        v_centered = v_orig - center

        # Run multi-view projection
        proj_pts, vis_mask, depths = self.projector.project(v_centered, mesh.faces)

        # Extract 2D projected coordinates for target view
        pts_view = proj_pts[canonical_idx].cpu().numpy()  # [V, 2] in pixel coords
        vis_view = vis_mask[canonical_idx].cpu().numpy()  # [V] bool

        H, W = fault_mask_2d.shape[:2]
        # Scale to match fault_mask dimensions if needed
        scale_x = W / float(self.image_size)
        scale_y = H / float(self.image_size)

        px = np.clip(np.round(pts_view[:, 0] * scale_x).astype(int), 0, W - 1)
        py = np.clip(np.round(pts_view[:, 1] * scale_y).astype(int), 0, H - 1)

        # 1. Pixel intersection test: vertex projects inside 2D fault mask
        mask_binary = (fault_mask_2d > 0).astype(bool)
        in_mask = mask_binary[py, px]

        # 2. Visibility constraint: vertex must be visible from this camera angle
        visible_in_view = vis_view.astype(bool)

        # 3. CRITICAL: Anatomical FDI safety gating
        # Only vertices strictly belonging to target_tooth_fdi can be marked!
        is_target_tooth = vertex_fdi_labels == target_tooth_fdi

        defect_vertices = in_mask & visible_in_view & is_target_tooth
        affected_v_count = int(np.sum(defect_vertices))

        # Determine affected faces
        face_has_defect = defect_vertices[mesh.faces].any(axis=1)
        affected_f_count = int(np.sum(face_has_defect))

        # Calculate metric defect surface area (in mm² if mesh is metric scale)
        if len(mesh.area_faces) > 0 and affected_f_count > 0:
            # Check scale: human teeth arches are ~50-80mm width.
            # If coordinates are in meters (e.g. max extent ~0.08m), scale area by 1e6
            extents_max = mesh.extents.max()
            scale_to_mm2 = 1.0e6 if extents_max < 1.0 else 1.0
            area_mm2 = float(np.sum(mesh.area_faces[face_has_defect]) * scale_to_mm2)
        else:
            area_mm2 = 0.0

        # Export colored GLB if requested
        out_glb = Path(output_glb_path) if output_glb_path else None
        if out_glb is not None:
            self.export_colorized_glb(
                mesh=mesh,
                vertex_fdi_labels=vertex_fdi_labels,
                defect_vertex_mask=defect_vertices,
                output_path=out_glb,
            )

        tooth_name = FDI_NAMES.get(target_tooth_fdi, f"Tooth #{target_tooth_fdi}")
        return SurfaceDefectResult(
            tooth_fdi=target_tooth_fdi,
            tooth_name=tooth_name,
            view_used=view_name,
            affected_vertices_count=affected_v_count,
            affected_faces_count=affected_f_count,
            estimated_area_mm2=round(area_mm2, 2),
            output_glb_path=out_glb,
        )

    def export_colorized_glb(
        self,
        mesh: trimesh.Trimesh,
        vertex_fdi_labels: np.ndarray,
        defect_vertex_mask: np.ndarray,
        output_path: str | Path,
    ) -> None:
        """Export self-contained GLB with PBR vertex colors for each FDI tooth and fault."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        v_count = len(mesh.vertices)
        colors = np.full((v_count, 4), 220, dtype=np.uint8)

        # 1. Base gingiva color
        gum_mask = vertex_fdi_labels == 0
        colors[gum_mask, :3] = GINGIVA_COLOR_RGB255

        # 2. Tooth colors by FDI
        for fdi, color in FDI_COLORS_RGB255.items():
            t_mask = vertex_fdi_labels == fdi
            if np.any(t_mask):
                colors[t_mask, :3] = color

        # 3. Defect overlay (High-visibility diagnostic red)
        colors[defect_vertex_mask, :3] = CARIES_FAULT_COLOR_RGB255
        colors[:, 3] = 255  # Fully opaque

        export_mesh = mesh.copy()
        export_mesh.visual.vertex_colors = colors

        export_mesh.export(str(output_path))
        logger.info(f"[FaultLifter] Exported colorized 3D defect model to: {output_path}")

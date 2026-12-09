"""3D Dental Mesh Segmentation Engine.

Takes raw intraoral scans (.stl, .obj), processes per-vertex FDI tooth and gum labels,
and exports Unity-ready multi-object meshes ('o gum_00', 'o tooth_11', ...).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import trimesh

from dinodental.surface3d.fdi_constants import (
    FDI_NAMES,
    LOWER_TEETH_FDI,
    UPPER_TEETH_FDI,
)
from dinodental.surface3d.graph_cuts import DentalGraphCutSmoother
from dinodental.surface3d.projector import ToothProjector
from dinodental.surface3d.unity_exporter import export_unity_grouped_obj

logger = logging.getLogger("dinodental.surface3d.segmenter")


class MeshSegmenter3D:
    """Segments 3D dental scan meshes into individual teeth and gingiva."""

    def __init__(
        self,
        image_size: int = 512,
        device: str = "cpu",
        prefer_pytorch3d: bool = True,
    ) -> None:
        self.device = device
        self.projector = ToothProjector(
            image_size=image_size,
            device=device,
            prefer_pytorch3d=prefer_pytorch3d,
        )
        self.smoother = DentalGraphCutSmoother()

    def segment_and_export_unity(
        self,
        mesh_path: str | Path,
        labels_json_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        arch_type: str = "upper",
        scale_to_meters: bool = True,
        auto_decimate: bool = True,
        target_faces: int = 60000,
        caries_teeth: set[int] | list[int] | None = None,
        fuse_templates: bool = True,
        template_dir: str | Path | None = None,
        template_decimation_ratio: float = 1.0,
        export_fbx: bool = True,
        predict_landmarks: bool = True,
        landmarks_ckpt: str | Path | None = None,
    ) -> dict[str, Any]:
        """Process 3D dental mesh and export Unity-grouped OBJ and GLB assets.

        Args:
            mesh_path: Path to input .stl or .obj mesh
            labels_json_path: Optional JSON file containing per-vertex 'labels'
            output_dir: Output directory for exported files
            arch_type: 'upper' or 'lower' arch
            scale_to_meters: Whether to scale coordinates to Unity meters (0.001x)
        """
        t_total0 = time.perf_counter()
        mesh_path = Path(mesh_path)
        if not mesh_path.exists():
            raise FileNotFoundError(f"Input mesh not found: {mesh_path}")

        out_dir = Path(output_dir) if output_dir else mesh_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = mesh_path.stem.replace(" ", "_")
        out_obj = out_dir / f"{base_name}_unity_grouped.obj"

        # 1. Load mesh
        logger.info(f"[MeshSegmenter3D] Loading mesh from: {mesh_path}")
        raw_mesh = trimesh.load(str(mesh_path), process=False)
        if isinstance(raw_mesh, trimesh.Scene):
            # Dump scene into single geometry if multiple
            raw_mesh = trimesh.util.concatenate(list(raw_mesh.geometry.values()))

        # Check if vertex count is already aligned or raw STL needs merge
        is_stl = mesh_path.suffix.lower() == ".stl"

        # 2. Extract or predict labels
        labels = None

        # Case A: User supplied ground-truth labels JSON
        if labels_json_path is not None and Path(labels_json_path).exists():
            logger.info(f"[MeshSegmenter3D] Loading per-vertex labels from JSON: {labels_json_path}")
            with open(labels_json_path, "r", encoding="utf-8") as f:
                seg_data = json.load(f)
            labels = np.array(seg_data["labels"], dtype=np.int32)

            # If STL has unmerged duplicate vertices while labels match unique vertices
            if len(labels) != len(raw_mesh.vertices) and is_stl:
                logger.info("[MeshSegmenter3D] Merging STL vertices to match label array...")
                mesh_clean = raw_mesh.copy()
                mesh_clean.merge_vertices()
                if len(labels) == len(mesh_clean.vertices):
                    raw_mesh = mesh_clean

        # Case B: Mesh is already a grouped OBJ
        if labels is None and mesh_path.suffix.lower() == ".obj":
            labels = self._extract_labels_from_grouped_obj(mesh_path, len(raw_mesh.vertices))

        # Case C: Automated 3DTeethSAM deep learning segmentation (No geometric fallback)
        segmentation_s = 0.0
        if labels is None:
            logger.info("[MeshSegmenter3D] Running automated 3DTeethSAM deep learning segmentation...")
            t_seg0 = time.perf_counter()
            from .teethsam_engine import TeethSAMInferenceEngine
            engine = TeethSAMInferenceEngine(device=self.device)
            labels, raw_mesh = engine.segment_mesh(
                mesh_path=mesh_path,
                arch_type=arch_type,
                num_views=7,
                auto_decimate=auto_decimate,
                target_faces=target_faces,
            )
            segmentation_s = round(time.perf_counter() - t_seg0, 4)
            logger.info("[MeshSegmenter3D] 3DTeethSAM deep learning segmentation completed successfully!")

        # 3. Export Unity-ready multi-object OBJ, FBX, and GLB
        logger.info(f"[MeshSegmenter3D] Exporting Unity grouped OBJ/FBX/GLB to: {out_obj}")
        export_summary = export_unity_grouped_obj(
            mesh=raw_mesh,
            labels=labels,
            output_obj_path=out_obj,
            scale_to_meters=scale_to_meters,
            write_mtl=True,
            export_glb=True,
            export_fbx=export_fbx,
            fuse_templates=fuse_templates,
            template_dir=template_dir,
            template_decimation_ratio=template_decimation_ratio,
            arch_type=arch_type,
            fusion_device=self.device,
            caries_teeth=caries_teeth,
            predict_landmarks=predict_landmarks,
            landmarks_ckpt=landmarks_ckpt,
        )

        # Detailed anatomical breakdown
        unique_ids = export_summary["unique_segments"]
        caries_set = {int(x) for x in caries_teeth} if caries_teeth is not None else None
        fusion_per_tooth = export_summary.get("fusion_summary", {}).get("per_tooth", {})
        detected_teeth = []
        for fdi in unique_ids:
            if fdi == 0:
                continue
            is_caries = (caries_set is not None) and (fdi in caries_set)
            status = "🔴 Caries (Red)" if is_caries else ("🟢 Healthy (Green)" if caries_set is not None else "FDI Identified")
            t_key = f"tooth_{fdi}"
            t_fuse = fusion_per_tooth.get(t_key, {})
            detected_teeth.append({
                "fdi": fdi,
                "name": FDI_NAMES.get(fdi, f"Tooth #{fdi}"),
                "faces": export_summary["parts_summary"].get(t_key, 0),
                "dentin_faces": export_summary["parts_summary"].get(f"{t_key}_dentin", 0),
                "pulp_faces": export_summary["parts_summary"].get(f"{t_key}_pulp", 0),
                "align_method": t_fuse.get("align_method"),
                "matched_landmarks": t_fuse.get("matched_landmarks", 0),
                "fusion_rmse_mm": t_fuse.get("rmse_mm"),
                "fusion_fitness": t_fuse.get("fitness"),
                "is_caries": is_caries,
                "status": status,
            })
        export_summary["detected_teeth"] = detected_teeth
        export_summary["gum_faces"] = export_summary["parts_summary"].get("gum_00", 0)
        export_summary["caries_teeth_found"] = [t["fdi"] for t in detected_teeth if t["is_caries"]]
        export_summary["healthy_teeth_found"] = [t["fdi"] for t in detected_teeth if not t["is_caries"]]
        timing_s = dict(export_summary.get("timing_s") or {})
        timing_s["segmentation_s"] = segmentation_s
        timing_s["total_s"] = round(time.perf_counter() - t_total0, 4)
        export_summary["timing_s"] = timing_s

        return export_summary

    def _extract_labels_from_grouped_obj(self, obj_path: Path, num_vertices: int) -> np.ndarray | None:
        """Parse object names ('o tooth_XX') if present in OBJ."""
        labels = np.zeros(num_vertices, dtype=np.int32)
        has_groups = False
        curr_label = 0

        with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("o "):
                    name = line.strip().split()[1]
                    if name.startswith("tooth_"):
                        try:
                            curr_label = int(name.replace("tooth_", ""))
                            has_groups = True
                        except ValueError:
                            curr_label = 0
                    else:
                        curr_label = 0
                elif line.startswith("f ") and curr_label > 0:
                    parts = line.strip().split()[1:]
                    for p in parts[:3]:
                        v_idx = int(p.split("/")[0]) - 1
                        if 0 <= v_idx < num_vertices:
                            labels[v_idx] = curr_label

        return labels if has_groups else None

    def _auto_segment_mesh(self, mesh: trimesh.Trimesh, arch_type: str = "upper") -> np.ndarray:
        """Automated geometric partitioning for raw dental arches based on FDI order."""
        v = mesh.vertices
        center = v.mean(axis=0)
        v_c = v - center

        labels = np.zeros(len(v), dtype=np.int32)

        # In standard intraoral scans:
        # Z axis is crown-root direction (teeth tips are at extremes)
        # X axis is Left-Right, Y axis is Anterior-Posterior
        z_min, z_max = v_c[:, 2].min(), v_c[:, 2].max()
        z_range = z_max - z_min

        # Gum is located near the base (top for upper maxilla, bottom for lower mandible)
        # If upper: teeth crowns have more positive/negative Z depending on scan orientation
        # Identify teeth vertices by distance from the palate base
        z_mid = z_min + 0.35 * z_range if arch_type == "upper" else z_min + 0.35 * z_range
        teeth_mask = v_c[:, 2] > z_mid if arch_type == "upper" else v_c[:, 2] < (z_max - 0.35 * z_range)

        # Angle in the occlusal plane (X-Y) for dental arch parametrization
        angles = np.arctan2(v_c[:, 1], v_c[:, 0])  # [-pi, pi]
        
        # Upper Arch FDI classes ordered around the arch:
        # Right molars to Left molars: 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27
        teeth_fdi = (
            [17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27]
            if arch_type == "upper"
            else [47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37]
        )

        # Slice arch into 14 angular sectors
        num_teeth = len(teeth_fdi)
        teeth_angles = angles[teeth_mask]
        if len(teeth_angles) > 0:
            a_min, a_max = np.percentile(teeth_angles, 2), np.percentile(teeth_angles, 98)
            bins = np.linspace(a_min, a_max, num_teeth + 1)

            teeth_indices = np.where(teeth_mask)[0]
            bin_assignments = np.digitize(angles[teeth_mask], bins) - 1
            bin_assignments = np.clip(bin_assignments, 0, num_teeth - 1)

            for b_idx, fdi in enumerate(teeth_fdi):
                assigned_v = teeth_indices[bin_assignments == b_idx]
                labels[assigned_v] = fdi

        return labels

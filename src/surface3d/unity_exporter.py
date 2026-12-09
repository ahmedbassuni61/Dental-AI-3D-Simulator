"""Unity Multi-Object Grouped OBJ, GLB & FBX Exporter for Segmented Dental Meshes.

Exports segmented dental arches where each tooth ('tooth_11', ...) is fused with
ToothFairy3 anatomical templates (roots, inner dentin, pulp cavity/canals) and
written as:
- A single multi-object FBX 7.4 ASCII file ('*_unity_grouped.fbx') with each
  tooth layer and 'gum_00' as a separate clickable object & material in Unity
- A grouped Wavefront OBJ ('*_unity_grouped.obj') + companion MTL
- A colorized multi-node GLB scene ('*_unity_grouped.glb') for Gradio/WebGL
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import trimesh

from dinodental.surface3d.fdi_constants import (
    CARIES_FAULT_COLOR_RGB255,
    DENTIN_COLOR_RGB255,
    FDI_COLORS_RGB255,
    GINGIVA_COLOR_RGB255,
    HEALTHY_TOOTH_COLOR_RGB255,
    PULP_COLOR_RGB255,
)
from dinodental.surface3d.landmarks import (
    get_cached_landmark_detector,
    save_landmarks_json,
)
from dinodental.surface3d.template_fusion import ToothTemplateFuser


def _format_fbx_array(values: np.ndarray | list[Any], fmt: str, per_line: int = 12) -> str:
    """Format a flat numeric sequence for FBX 7.4 ASCII ``a:`` blocks."""
    chunks: list[str] = []
    formatted = [fmt.format(v) for v in values]
    for i in range(0, len(formatted), per_line):
        chunks.append(",".join(formatted[i : i + per_line]))
    return ",\n            ".join(chunks)


def export_unity_fbx(
    parts: list[dict[str, Any]],
    output_fbx_path: str | Path,
    unit_scale: float = 100.0,
) -> Path:
    """Export multiple closed segmented meshes into a single Unity-ready FBX 7.4 ASCII file.

    Each entry in ``parts`` must contain:
      - ``name`` (str): Node/object name in Unity Hierarchy (e.g. ``'tooth_11'``, ``'gum_00'``)
      - ``vertices`` (np.ndarray): Local ``(V, 3)`` vertex positions
      - ``faces`` (np.ndarray): Local ``(F, 3)`` triangle indices
      - ``color_rgb255`` (tuple[int, int, int]): Diffuse material color (0..255)
    """
    out_path = Path(output_fbx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    valid_parts = [p for p in parts if len(p["vertices"]) > 0 and len(p["faces"]) > 0]
    n_parts = len(valid_parts)

    now = datetime.now()

    geom_ids = [1000000 + i * 10 + 1 for i in range(n_parts)]
    model_ids = [1000000 + i * 10 + 2 for i in range(n_parts)]
    mat_ids = [1000000 + i * 10 + 3 for i in range(n_parts)]

    total_defs = 1 + 3 * n_parts

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("; FBX 7.4.0 project file\n")
        f.write("; Created by DinoDental 3D Pipeline\n")
        f.write("; ----------------------------------------------------\n\n")

        f.write("FBXHeaderExtension:  {\n")
        f.write("    FBXHeaderVersion: 1003\n")
        f.write("    FBXVersion: 7400\n")
        f.write("    CreationTimeStamp:  {\n")
        f.write("        Version: 1000\n")
        f.write(f"        Year: {now.year}\n")
        f.write(f"        Month: {now.month}\n")
        f.write(f"        Day: {now.day}\n")
        f.write(f"        Hour: {now.hour}\n")
        f.write(f"        Minute: {now.minute}\n")
        f.write(f"        Second: {now.second}\n")
        f.write("        Millisecond: 0\n")
        f.write("    }\n")
        f.write('    Creator: "DinoDental Unity FBX Exporter"\n')
        f.write("}\n\n")

        f.write("GlobalSettings:  {\n")
        f.write("    Version: 1000\n")
        f.write("    Properties70:  {\n")
        f.write('        P: "UpAxis", "int", "Integer", "",1\n')
        f.write('        P: "UpAxisSign", "int", "Integer", "",1\n')
        f.write('        P: "FrontAxis", "int", "Integer", "",2\n')
        f.write('        P: "FrontAxisSign", "int", "Integer", "",1\n')
        f.write('        P: "CoordAxis", "int", "Integer", "",0\n')
        f.write('        P: "CoordAxisSign", "int", "Integer", "",1\n')
        f.write('        P: "OriginalUpAxis", "int", "Integer", "",1\n')
        f.write('        P: "OriginalUpAxisSign", "int", "Integer", "",1\n')
        f.write(f'        P: "UnitScaleFactor", "double", "Number", "",{unit_scale:g}\n')
        f.write(f'        P: "OriginalUnitScaleFactor", "double", "Number", "",{unit_scale:g}\n')
        f.write("    }\n")
        f.write("}\n\n")

        f.write("Documents:  {\n")
        f.write("    Count: 1\n")
        f.write('    Document: 100000, "Scene", "Scene" {\n')
        f.write("        Properties70:  {\n")
        f.write('            P: "SourceObject", "object", "", ""\n')
        f.write('            P: "ActiveAnimStackName", "KString", "", "", ""\n')
        f.write("        }\n")
        f.write("        RootNode: 0\n")
        f.write("    }\n")
        f.write("}\n\n")

        f.write("References:  {\n}\n\n")

        f.write("Definitions:  {\n")
        f.write("    Version: 100\n")
        f.write(f"    Count: {total_defs}\n")
        f.write('    ObjectType: "GlobalSettings" {\n        Count: 1\n    }\n')
        f.write(f'    ObjectType: "Model" {{\n        Count: {n_parts}\n    }}\n')
        f.write(f'    ObjectType: "Geometry" {{\n        Count: {n_parts}\n    }}\n')
        f.write(f'    ObjectType: "Material" {{\n        Count: {n_parts}\n    }}\n')
        f.write("}\n\n")

        f.write("Objects:  {\n")
        for idx, part in enumerate(valid_parts):
            name = part["name"]
            verts = np.asarray(part["vertices"], dtype=np.float64)
            faces = np.asarray(part["faces"], dtype=np.int64)
            rgb = part["color_rgb255"]
            r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0

            sub_tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            v_norms = np.asarray(sub_tm.vertex_normals, dtype=np.float64)
            if len(v_norms) != len(verts):
                v_norms = np.zeros_like(verts)
                v_norms[:, 2] = 1.0

            # FBX encodes polygon termination by negating the last vertex index: -(idx + 1)
            poly_idx = faces.copy()
            poly_idx[:, 2] = -(poly_idx[:, 2] + 1)
            flat_verts = verts.reshape(-1)
            flat_polys = poly_idx.reshape(-1)
            flat_norms = v_norms.reshape(-1)

            f.write(f'    Geometry: {geom_ids[idx]}, "Geometry::{name}", "Mesh" {{\n')
            f.write(f"        Vertices: *{len(flat_verts)} {{\n")
            f.write(f"            a: {_format_fbx_array(flat_verts, '{:.6f}', per_line=12)}\n")
            f.write("        }\n")
            f.write(f"        PolygonVertexIndex: *{len(flat_polys)} {{\n")
            f.write(f"            a: {_format_fbx_array(flat_polys, '{:d}', per_line=18)}\n")
            f.write("        }\n")
            f.write("        GeometryVersion: 124\n")
            f.write("        LayerElementNormal: 0 {\n")
            f.write("            Version: 101\n")
            f.write('            Name: ""\n')
            f.write('            MappingInformationType: "ByVertice"\n')
            f.write('            ReferenceInformationType: "Direct"\n')
            f.write(f"            Normals: *{len(flat_norms)} {{\n")
            f.write(f"                a: {_format_fbx_array(flat_norms, '{:.5f}', per_line=12)}\n")
            f.write("            }\n")
            f.write("        }\n")
            f.write("        LayerElementMaterial: 0 {\n")
            f.write("            Version: 101\n")
            f.write('            Name: ""\n')
            f.write('            MappingInformationType: "AllSame"\n')
            f.write('            ReferenceInformationType: "IndexToDirect"\n')
            f.write("            Materials: *1 {\n                a: 0\n            }\n")
            f.write("        }\n")
            f.write("        Layer: 0 {\n")
            f.write("            Version: 100\n")
            f.write('            LayerElement:  {\n                Type: "LayerElementNormal"\n                TypedIndex: 0\n            }\n')
            f.write('            LayerElement:  {\n                Type: "LayerElementMaterial"\n                TypedIndex: 0\n            }\n')
            f.write("        }\n")
            f.write("    }\n")

            f.write(f'    Model: {model_ids[idx]}, "Model::{name}", "Mesh" {{\n')
            f.write("        Version: 232\n")
            f.write("        Properties70:  {\n")
            f.write('            P: "ScalingMax", "Vector3D", "Vector", "",0,0,0\n')
            f.write('            P: "DefaultAttributeIndex", "int", "Integer", "",0\n')
            f.write('            P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0\n')
            f.write('            P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,0\n')
            f.write('            P: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1\n')
            f.write("        }\n")
            f.write("        Shading: T\n")
            f.write('        Culling: "CullingOff"\n')
            f.write("    }\n")

            ks = 0.1 if name == "gum_00" else 0.3
            ns = 20 if name == "gum_00" else 45
            f.write(f'    Material: {mat_ids[idx]}, "Material::mat_{name}", "" {{\n')
            f.write("        Version: 102\n")
            f.write('        ShadingModel: "phong"\n')
            f.write("        MultiLayer: 0\n")
            f.write("        Properties70:  {\n")
            f.write(f'            P: "DiffuseColor", "Color", "", "A",{r:.4f},{g:.4f},{b:.4f}\n')
            f.write(f'            P: "Diffuse", "Vector3D", "Vector", "",{r:.4f},{g:.4f},{b:.4f}\n')
            f.write(f'            P: "AmbientColor", "Color", "", "A",{r * 0.5:.4f},{g * 0.5:.4f},{b * 0.5:.4f}\n')
            f.write(f'            P: "SpecularColor", "Color", "", "A",{ks:.4f},{ks:.4f},{ks:.4f}\n')
            f.write(f'            P: "ShininessExponent", "Number", "", "A",{ns}\n')
            f.write('            P: "TransparencyFactor", "Number", "", "A",0\n')
            f.write("        }\n")
            f.write("    }\n")
        f.write("}\n\n")

        f.write("Connections:  {\n")
        for idx in range(n_parts):
            f.write(f'    C: "OO",{model_ids[idx]},0\n')
            f.write(f'    C: "OO",{geom_ids[idx]},{model_ids[idx]}\n')
            f.write(f'    C: "OO",{mat_ids[idx]},{model_ids[idx]}\n')
        f.write("}\n\n")

        f.write("Takes:  {\n")
        f.write('    Current: ""\n')
        f.write("}\n")

    return out_path


def _extract_isolated_part(
    vertices: np.ndarray,
    faces: np.ndarray,
    seg_id: int,
    face_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract compact local vertices and faces for a single segment label."""
    face_mask = np.sum(face_labels == seg_id, axis=1) >= 2
    part_faces = faces[face_mask]
    if len(part_faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    uniq_v, inverse = np.unique(part_faces, return_inverse=True)
    local_verts = vertices[uniq_v]
    local_faces = inverse.reshape(-1, 3)
    return local_verts, local_faces


def _part_sort_key(name: str) -> tuple[int, int, int]:
    if name == "gum_00":
        return (0, 0, 0)
    if name.startswith("tooth_"):
        parts = name.split("_")
        try:
            fdi = int(parts[1])
        except (IndexError, ValueError):
            fdi = 999
        layer_order = 0
        if len(parts) > 2:
            if parts[2] == "dentin":
                layer_order = 1
            elif parts[2] == "pulp":
                layer_order = 2
            else:
                layer_order = 3
        return (1, fdi, layer_order)
    return (2, 0, 0)


def _clean_spurious_tooth_segments(
    vertices: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Reassign tiny stray noise fragments (<15% component or <3mm / <30 faces) back to gum (0)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    cleaned = np.asarray(labels, dtype=np.int32).copy()
    if len(vertices) == 0 or len(faces) == 0:
        return cleaned

    in_meters = float(np.ptp(vertices, axis=0).max()) <= 0.5
    min_extent = 0.0030 if in_meters else 3.0
    min_area = 1.5e-5 if in_meters else 15.0

    for seg_id_raw in np.unique(cleaned):
        seg_id = int(seg_id_raw)
        if seg_id <= 0:
            continue

        face_mask = np.sum(cleaned[faces] == seg_id, axis=1) >= 2
        part_faces = faces[face_mask]
        if len(part_faces) < 30:
            cleaned[cleaned == seg_id] = 0
            continue

        uniq_v, inv = np.unique(part_faces, return_inverse=True)
        local_f = inv.reshape(-1, 3)
        # Weld coincident vertex coordinates so un-welded STL meshes group into real components
        tol_scale = 1e5 if in_meters else 1e2
        coords_q = np.round(vertices[uniq_v] * tol_scale).astype(np.int64)
        _, weld_inv = np.unique(coords_q, axis=0, return_inverse=True)
        weld_f = weld_inv[local_f]
        n_w = int(weld_inv.max()) + 1
        e01 = weld_f[:, [0, 1]]
        e12 = weld_f[:, [1, 2]]
        e20 = weld_f[:, [2, 0]]
        edges = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
        adj = sparse.coo_matrix(
            (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
            shape=(n_w, n_w),
        ).tocsr()
        n_comp, comp_labels = connected_components(adj, directed=False)
        if n_comp > 1:
            face_comp = comp_labels[weld_f[:, 0]]
            counts = np.bincount(face_comp, minlength=n_comp)
            max_c = int(counts.max())
            keep_comp = counts >= max(15, int(0.15 * max_c))
            keep_comp[int(np.argmax(counts))] = True
            drop_mask = ~keep_comp[comp_labels[weld_inv]]
            drop_verts = uniq_v[drop_mask]
            if len(drop_verts) > 0:
                cleaned[drop_verts] = 0

        surviving_mask = np.sum(cleaned[faces] == seg_id, axis=1) >= 2
        surviving_faces = faces[surviving_mask]
        if len(surviving_faces) < 30:
            cleaned[cleaned == seg_id] = 0
            continue

        sv = vertices[np.unique(surviving_faces)]
        ext = float(np.ptp(sv, axis=0).max())
        area = float(trimesh.Trimesh(vertices=vertices, faces=surviving_faces, process=False).area)
        if ext < min_extent or area < min_area:
            cleaned[cleaned == seg_id] = 0

    return cleaned


def _export_parts_to_glb(
    parts: list[dict[str, Any]],
    glb_path: Path,
    fallback_mesh: trimesh.Trimesh,
) -> None:
    scene = trimesh.Scene()
    for part in parts:
        p_verts = part["vertices"]
        p_faces = part["faces"]
        col = part["color_rgb255"]
        v_cols = np.empty((len(p_verts), 4), dtype=np.uint8)
        v_cols[:, 0] = col[0]
        v_cols[:, 1] = col[1]
        v_cols[:, 2] = col[2]
        v_cols[:, 3] = 255
        sub_tm = trimesh.Trimesh(vertices=p_verts, faces=p_faces, process=False)
        sub_tm.visual.vertex_colors = v_cols
        scene.add_geometry(sub_tm, node_name=part["name"], geom_name=part["name"])
    if len(scene.geometry) > 0:
        scene.export(str(glb_path))
    else:
        fallback_mesh.export(str(glb_path))


def export_unity_grouped_obj(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    output_obj_path: str | Path,
    scale_to_meters: bool = True,
    write_mtl: bool = True,
    export_glb: bool = True,
    export_fbx: bool = True,
    fuse_templates: bool = True,
    template_dir: str | Path | None = None,
    template_decimation_ratio: float = 1.0,
    arch_type: str = "upper",
    fusion_device: str = "cpu",
    caries_teeth: set[int] | list[int] | None = None,
    predict_landmarks: bool = True,
    landmarks_ckpt: str | Path | None = None,
) -> dict[str, Any]:
    """Export segmented dental mesh (plus optional landmarks & ToothFairy3 anatomy) to OBJ, FBX, and GLB."""
    output_obj_path = Path(output_obj_path)
    output_obj_path.parent.mkdir(parents=True, exist_ok=True)
    base_stem = output_obj_path.stem
    mtl_path = output_obj_path.parent / f"{base_stem}.mtl"
    glb_path = output_obj_path.parent / f"{base_stem}.glb"
    surface_glb_path = output_obj_path.parent / f"{base_stem}_surface_fdi.glb"
    fbx_path = output_obj_path.parent / f"{base_stem}.fbx"
    landmarks_json_path = output_obj_path.parent / f"{base_stem}_landmarks.json"

    # 1. Scale coordinates (Unity uses meters, dental scans are in mm)
    extents_max = float(mesh.extents.max()) if len(mesh.vertices) > 0 else 1.0
    if scale_to_meters:
        scale_factor = 0.001 if extents_max > 1.0 else 1.0
        fbx_unit_scale = 100.0
    else:
        scale_factor = 1.0
        fbx_unit_scale = 100.0 if extents_max <= 1.0 else 0.1

    vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale_factor
    faces = np.asarray(mesh.faces, dtype=np.int64)
    cleaned_labels = _clean_spurious_tooth_segments(vertices, faces, labels)
    face_labels = cleaned_labels[faces]
    unique_ids = np.unique(cleaned_labels)
    caries_set = {int(x) for x in caries_teeth} if caries_teeth is not None else None

    # 2. Isolate each segment as a Trimesh and snapshot original surface FDI parts
    seg_meshes: dict[str, trimesh.Trimesh] = {}
    surface_parts: list[dict[str, Any]] = []
    for seg_id_raw in unique_ids:
        seg_id = int(seg_id_raw)
        local_v, local_f = _extract_isolated_part(vertices, faces, seg_id, face_labels)
        if len(local_f) == 0:
            continue
        part_name = "gum_00" if seg_id == 0 else f"tooth_{seg_id}"
        seg_meshes[part_name] = trimesh.Trimesh(vertices=local_v, faces=local_f, process=False)
        if seg_id == 0:
            s_col = GINGIVA_COLOR_RGB255
        elif caries_set is not None:
            s_col = CARIES_FAULT_COLOR_RGB255 if seg_id in caries_set else HEALTHY_TOOTH_COLOR_RGB255
        else:
            s_col = FDI_COLORS_RGB255.get(seg_id, (230, 230, 230))
        surface_parts.append({
            "seg_id": seg_id,
            "name": part_name,
            "vertices": local_v,
            "faces": local_f,
            "color_rgb255": s_col,
        })

    if export_glb:
        _export_parts_to_glb(surface_parts, surface_glb_path, mesh)

    # 2b. Predict 3DTeethLand landmarks directly on the new patient surface scan
    timing_s: dict[str, float] = {
        "landmark_load_s": 0.0,
        "landmark_predict_s": 0.0,
        "template_fusion_s": 0.0,
        "export_s": 0.0,
    }
    def _sync_cuda() -> None:
        if "cuda" in str(fusion_device).lower() and torch.cuda.is_available():
            torch.cuda.synchronize()

    patient_landmarks: dict[str, Any] | None = None
    saved_landmarks_path: Path | None = None
    if predict_landmarks and len(vertices) > 0 and np.any(cleaned_labels > 0):
        try:
            t_lm_load0 = time.perf_counter()
            detector = get_cached_landmark_detector(ckpt_path=landmarks_ckpt, device=fusion_device)
            detector._ensure_model_loaded()
            _sync_cuda()
            timing_s["landmark_load_s"] = round(time.perf_counter() - t_lm_load0, 4)

            scan_tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            in_meters_scaled = bool(scale_to_meters or extents_max <= 1.0)
            _sync_cuda()
            t_lm_pred0 = time.perf_counter()
            patient_landmarks = detector.predict(
                scan_tm,
                cleaned_labels,
                arch_type=arch_type,
                input_in_meters=in_meters_scaled,
            )
            _sync_cuda()
            timing_s["landmark_predict_s"] = round(time.perf_counter() - t_lm_pred0, 4)
            if patient_landmarks is not None:
                saved_landmarks_path = save_landmarks_json(patient_landmarks, landmarks_json_path)
        except Exception as exc:
            import logging
            logging.getLogger("dinodental.surface3d.unity_exporter").warning(
                f"[Exporter] Landmark prediction failed ({exc}); continuing with arch fallback."
            )
            patient_landmarks = None

    # 3. Fuse segmented crowns with ToothFairy3 roots, dentin, and pulp cavity
    fusion_summary: dict[str, Any] = {
        "applied": False,
        "reason": "disabled",
        "matched_teeth": [],
        "per_tooth": {},
    }
    if fuse_templates and seg_meshes:
        _sync_cuda()
        t_fuse0 = time.perf_counter()
        fuser = ToothTemplateFuser(
            template_dir=template_dir,
            device=fusion_device,
            decimation_ratio=template_decimation_ratio,
        )
        seg_meshes, fusion_summary = fuser.fuse_arch(
            seg_meshes,
            arch_type=arch_type,
            input_in_meters=None,
            patient_landmarks=patient_landmarks,
        )
        _sync_cuda()
        timing_s["template_fusion_s"] = round(time.perf_counter() - t_fuse0, 4)

    t_exp0 = time.perf_counter()

    # 4. Assemble ordered exported parts with anatomical/diagnostic colors
    exported_parts: list[dict[str, Any]] = []
    parts_summary: dict[str, int] = {}

    for part_name in sorted(seg_meshes.keys(), key=_part_sort_key):
        part_mesh = seg_meshes[part_name]
        local_v = np.asarray(part_mesh.vertices, dtype=np.float64)
        local_f = np.asarray(part_mesh.faces, dtype=np.int64)
        if len(local_v) == 0 or len(local_f) == 0:
            continue

        if part_name == "gum_00":
            seg_id = 0
            col = GINGIVA_COLOR_RGB255
        elif part_name.startswith("tooth_"):
            tokens = part_name.split("_")
            try:
                seg_id = int(tokens[1])
            except (IndexError, ValueError):
                seg_id = 0
            if part_name.endswith("_dentin"):
                col = DENTIN_COLOR_RGB255
            elif part_name.endswith("_pulp"):
                col = PULP_COLOR_RGB255
            elif caries_set is not None:
                col = CARIES_FAULT_COLOR_RGB255 if seg_id in caries_set else HEALTHY_TOOTH_COLOR_RGB255
            else:
                col = FDI_COLORS_RGB255.get(seg_id, (230, 230, 230))
        else:
            seg_id = 0
            col = (220, 220, 220)

        parts_summary[part_name] = int(len(local_f))
        exported_parts.append({
            "seg_id": seg_id,
            "name": part_name,
            "vertices": local_v,
            "faces": local_f,
            "color_rgb255": col,
        })

    # 5. Companion .mtl material library
    if write_mtl:
        with open(mtl_path, "w", encoding="utf-8") as f_mtl:
            f_mtl.write(f"# Material Library for {output_obj_path.name}\n\n")
            for part in exported_parts:
                col = part["color_rgb255"]
                tr, tg, tb = col[0] / 255.0, col[1] / 255.0, col[2] / 255.0
                ks = 0.1 if part["name"] == "gum_00" else 0.3
                ns = 20.0 if part["name"] == "gum_00" else 45.0
                f_mtl.write(f"newmtl mat_{part['name']}\n")
                f_mtl.write(f"Kd {tr:.4f} {tg:.4f} {tb:.4f}\n")
                f_mtl.write(f"Ka {tr * 0.5:.4f} {tg * 0.5:.4f} {tb * 0.5:.4f}\n")
                f_mtl.write(f"Ks {ks:.4f} {ks:.4f} {ks:.4f}\nNs {ns:.1f}\nillum 2\n\n")

    # 6. Write Wavefront OBJ with isolated objects ('o gum_00', 'o tooth_XX', 'o tooth_XX_dentin', 'o tooth_XX_pulp')
    total_vertices = 0
    total_faces = 0
    with open(output_obj_path, "w", encoding="utf-8") as f_obj:
        f_obj.write("# Segmented Dental Arch for Unity (DinoDental Multi-Object Format)\n")
        if write_mtl:
            f_obj.write(f"mtllib {mtl_path.name}\n")

        v_offset = 1  # OBJ indices are 1-based
        for part in exported_parts:
            p_verts = part["vertices"]
            p_faces = part["faces"]
            f_obj.write(f"\no {part['name']}\n")
            if write_mtl:
                f_obj.write(f"usemtl mat_{part['name']}\n")
            for v in p_verts:
                f_obj.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in p_faces:
                f_obj.write(f"f {face[0] + v_offset} {face[1] + v_offset} {face[2] + v_offset}\n")
            v_offset += len(p_verts)
            total_vertices += len(p_verts)
            total_faces += len(p_faces)

    # 7. Export Unity Multi-Object FBX (.fbx)
    if export_fbx and exported_parts:
        export_unity_fbx(exported_parts, fbx_path, unit_scale=fbx_unit_scale)

    # 8. Export multi-node colorized GLB scene for Gradio / Web viewers
    if export_glb:
        _export_parts_to_glb(exported_parts, glb_path, mesh)
    timing_s["export_s"] = round(time.perf_counter() - t_exp0, 4)

    return {
        "output_obj": output_obj_path,
        "output_mtl": mtl_path if write_mtl else None,
        "output_glb": glb_path if export_glb else None,
        "output_surface_glb": surface_glb_path if export_glb else None,
        "output_fbx": fbx_path if (export_fbx and exported_parts) else None,
        "output_landmarks_json": saved_landmarks_path,
        "landmarks": patient_landmarks,
        "total_vertices": total_vertices,
        "total_faces": total_faces,
        "unique_segments": [int(s) for s in unique_ids],
        "parts_summary": parts_summary,
        "exported_parts": exported_parts,
        "fusion_summary": fusion_summary,
        "timing_s": timing_s,
    }

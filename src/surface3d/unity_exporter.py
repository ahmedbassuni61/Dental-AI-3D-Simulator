"""Unity Multi-Object Grouped OBJ, GLB & FBX Exporter for Segmented Dental Meshes.

Exports segmented dental arches where each tooth ('tooth_11', ...) is closed
from below (sealing open gingival/cervical base loops) and written both as:
- A single multi-object FBX 7.4 ASCII file ('*_unity_grouped.fbx') with each
  tooth and 'gum_00' as a separate clickable object & material in Unity
- A grouped Wavefront OBJ ('*_unity_grouped.obj') + companion MTL
- A colorized multi-node GLB scene ('*_unity_grouped.glb') for Gradio/WebGL
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from dinodental.surface3d.fdi_constants import (
    CARIES_FAULT_COLOR_RGB255,
    FDI_COLORS_RGB255,
    GINGIVA_COLOR_RGB255,
    HEALTHY_TOOTH_COLOR_RGB255,
)


def _cap_closed_loop(
    loop: list[int],
    verts_list: list[np.ndarray],
    cap_faces: list[list[int]],
    existing_face_sets: set[frozenset[int]],
) -> int:
    """Triangulate a single directed boundary loop using consistent outward winding.

    A boundary half-edge ``u -> v`` on the shell requires the adjacent cap
    triangle to traverse ``v -> u`` so adjacent face normals remain outward.
    """
    k = len(loop)
    if k < 3:
        return 0

    if k == 3:
        tri_key = frozenset(loop)
        if tri_key in existing_face_sets:
            return 0
        cap_faces.append([loop[2], loop[1], loop[0]])
        existing_face_sets.add(tri_key)
        return 1

    if k == 4:
        t1 = [loop[2], loop[1], loop[0]]
        t2 = [loop[3], loop[2], loop[0]]
        added = 0
        for tri in (t1, t2):
            tri_key = frozenset(tri)
            if tri_key not in existing_face_sets:
                cap_faces.append(tri)
                existing_face_sets.add(tri_key)
                added += 1
        return added

    # Fan triangulation from the loop centroid cleanly seals arbitrary cervical rims
    loop_coords = np.asarray([verts_list[idx] for idx in loop], dtype=np.float64)
    center = loop_coords.mean(axis=0)
    center_idx = len(verts_list)
    verts_list.append(center)

    for i in range(k):
        u = loop[i]
        v = loop[(i + 1) % k]
        cap_faces.append([v, u, center_idx])
    return k


def close_tooth_bottom(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Close open bottom boundary loops of a segmented tooth sub-mesh.

    Args:
        vertices: Local vertex coordinates of shape ``(V, 3)``.
        faces: Local triangle vertex indices of shape ``(F, 3)``.

    Returns:
        Tuple of ``(closed_vertices, closed_faces, stats)``.
    """
    v_arr = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)

    if len(v_arr) == 0 or len(f_arr) == 0:
        return v_arr, f_arr, {"loops_closed": 0, "cap_faces": 0, "watertight": False}

    # Drop degenerate triangles with repeated vertex indices
    non_deg = (f_arr[:, 0] != f_arr[:, 1]) & (f_arr[:, 1] != f_arr[:, 2]) & (f_arr[:, 2] != f_arr[:, 0])
    f_arr = f_arr[non_deg]
    if len(f_arr) == 0:
        return v_arr, f_arr, {"loops_closed": 0, "cap_faces": 0, "watertight": False}

    sub = trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=False)
    orig_norm_sum = sub.face_normals.sum(axis=0)

    # Normalize local winding consistency without flipping the whole crown inside out
    trimesh.repair.fix_winding(sub)
    if float(np.dot(sub.face_normals.sum(axis=0), orig_norm_sum)) < 0.0:
        sub.invert()

    v_clean = np.asarray(sub.vertices, dtype=np.float64)
    f_clean = np.asarray(sub.faces, dtype=np.int64)

    # Identify unpaired boundary half-edges
    directed_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in f_clean:
        ia, ib, ic = int(a), int(b), int(c)
        directed_counts[(ia, ib)] += 1
        directed_counts[(ib, ic)] += 1
        directed_counts[(ic, ia)] += 1

    adj: dict[int, list[int]] = defaultdict(list)
    total_boundary_edges = 0
    for (u, v), cnt in directed_counts.items():
        diff = cnt - directed_counts.get((v, u), 0)
        for _ in range(max(0, diff)):
            adj[u].append(v)
            total_boundary_edges += 1

    if total_boundary_edges == 0:
        return v_clean, f_clean, {"loops_closed": 0, "cap_faces": 0, "watertight": bool(sub.is_watertight)}

    verts_list: list[np.ndarray] = [row.copy() for row in v_clean]
    cap_faces: list[list[int]] = []
    existing_face_sets = {frozenset((int(a), int(b), int(c))) for a, b, c in f_clean}
    loops_closed = 0

    def _pick_next(curr_v: int, prev_v: int | None) -> int:
        candidates = adj[curr_v]
        if len(candidates) == 1 or prev_v is None:
            return candidates.pop()
        prev_dir = verts_list[curr_v] - verts_list[prev_v]
        prev_norm = float(np.linalg.norm(prev_dir))
        if prev_norm < 1e-12:
            return candidates.pop()
        prev_unit = prev_dir / prev_norm
        best_idx = 0
        best_dot = -2.0
        for idx, cand_v in enumerate(candidates):
            step = verts_list[cand_v] - verts_list[curr_v]
            step_norm = float(np.linalg.norm(step))
            score = float(np.dot(prev_unit, step / step_norm)) if step_norm > 1e-12 else -1.0
            if score > best_dot:
                best_dot = score
                best_idx = idx
        return candidates.pop(best_idx)

    # Trace closed boundary loops (also splits figure-8 pinch cycles cleanly)
    active_starts = list(adj.keys())
    for start_v in active_starts:
        while adj.get(start_v):
            nxt = adj[start_v].pop()
            loop: list[int] = [start_v]
            in_loop: dict[int, int] = {start_v: 0}
            prev_v: int | None = start_v
            curr_v = nxt

            steps = 0
            max_steps = total_boundary_edges + 4
            while steps < max_steps:
                steps += 1
                if curr_v in in_loop:
                    cut_idx = in_loop[curr_v]
                    cycle = loop[cut_idx:]
                    if len(cycle) >= 3:
                        added = _cap_closed_loop(cycle, verts_list, cap_faces, existing_face_sets)
                        if added > 0:
                            loops_closed += 1
                    if cut_idx == 0:
                        break
                    # Trim closed sub-cycle and continue outer loop from pinch vertex
                    for removed_v in loop[cut_idx:]:
                        in_loop.pop(removed_v, None)
                    loop = loop[:cut_idx]
                    in_loop[curr_v] = len(loop)
                    loop.append(curr_v)
                else:
                    in_loop[curr_v] = len(loop)
                    loop.append(curr_v)

                if not adj.get(curr_v):
                    # Handle rare open chains that fail to close
                    if len(loop) >= 3:
                        added = _cap_closed_loop(loop, verts_list, cap_faces, existing_face_sets)
                        if added > 0:
                            loops_closed += 1
                    break

                nxt_v = _pick_next(curr_v, prev_v)
                prev_v = curr_v
                curr_v = nxt_v

    closed_verts = np.asarray(verts_list, dtype=np.float64)
    closed_faces = (
        np.vstack([f_clean, np.asarray(cap_faces, dtype=np.int64)])
        if cap_faces
        else f_clean
    )

    closed_mesh = trimesh.Trimesh(vertices=closed_verts, faces=closed_faces, process=False)
    if closed_mesh.is_watertight and float(closed_mesh.volume) < 0.0:
        closed_mesh.invert()
        closed_faces = np.asarray(closed_mesh.faces, dtype=np.int64)

    return (
        np.asarray(closed_mesh.vertices, dtype=np.float64),
        closed_faces,
        {
            "loops_closed": loops_closed,
            "cap_faces": len(cap_faces),
            "watertight": bool(closed_mesh.is_watertight),
        },
    )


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


def export_unity_grouped_obj(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    output_obj_path: str | Path,
    scale_to_meters: bool = True,
    write_mtl: bool = True,
    export_glb: bool = True,
    export_fbx: bool = True,
    close_tooth_bottoms: bool = True,
    caries_teeth: set[int] | list[int] | None = None,
) -> dict[str, Any]:
    """Export segmented dental mesh to Unity-ready OBJ, FBX, and GLB assets.

    Each segmented tooth (``seg_id > 0``) has its open cervical base sealed
    from below by default so every tooth forms a closed clickable solid in Unity.
    """
    output_obj_path = Path(output_obj_path)
    output_obj_path.parent.mkdir(parents=True, exist_ok=True)
    base_stem = output_obj_path.stem
    mtl_path = output_obj_path.parent / f"{base_stem}.mtl"
    glb_path = output_obj_path.parent / f"{base_stem}.glb"
    fbx_path = output_obj_path.parent / f"{base_stem}.fbx"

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
    face_labels = labels[faces]
    unique_ids = np.unique(labels)
    caries_set = {int(x) for x in caries_teeth} if caries_teeth is not None else None

    # 2. Isolate each segment & close each tooth from below
    exported_parts: list[dict[str, Any]] = []
    parts_summary: dict[str, int] = {}
    closed_watertight: dict[str, bool] = {}

    for seg_id_raw in unique_ids:
        seg_id = int(seg_id_raw)
        local_v, local_f = _extract_isolated_part(vertices, faces, seg_id, face_labels)
        if len(local_f) == 0:
            continue

        if seg_id == 0:
            part_name = "gum_00"
            col = GINGIVA_COLOR_RGB255
        else:
            part_name = f"tooth_{seg_id}"
            if caries_set is not None:
                col = CARIES_FAULT_COLOR_RGB255 if seg_id in caries_set else HEALTHY_TOOTH_COLOR_RGB255
            else:
                col = FDI_COLORS_RGB255.get(seg_id, (230, 230, 230))

            if close_tooth_bottoms:
                local_v, local_f, cap_stats = close_tooth_bottom(local_v, local_f)
                closed_watertight[part_name] = bool(cap_stats["watertight"])

        parts_summary[part_name] = int(len(local_f))
        exported_parts.append({
            "seg_id": seg_id,
            "name": part_name,
            "vertices": local_v,
            "faces": local_f,
            "color_rgb255": col,
        })

    # 3. Companion .mtl material library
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

    # 4. Write Wavefront OBJ with isolated objects ('o gum_00', 'o tooth_XX')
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

    # 5. Export Unity Multi-Object FBX (.fbx)
    if export_fbx and exported_parts:
        export_unity_fbx(exported_parts, fbx_path, unit_scale=fbx_unit_scale)

    # 6. Export multi-node colorized GLB scene for Gradio / Web viewers
    if export_glb:
        scene = trimesh.Scene()
        for part in exported_parts:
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
            mesh.export(str(glb_path))

    return {
        "output_obj": output_obj_path,
        "output_mtl": mtl_path if write_mtl else None,
        "output_glb": glb_path if export_glb else None,
        "output_fbx": fbx_path if (export_fbx and exported_parts) else None,
        "total_vertices": total_vertices,
        "total_faces": total_faces,
        "unique_segments": [int(s) for s in unique_ids],
        "parts_summary": parts_summary,
        "closed_teeth_watertight": closed_watertight,
    }

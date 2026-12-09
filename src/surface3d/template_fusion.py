"""3-Layer ToothFairy3 Template Fusion & Translucent X-Ray Visualization.

Aligns ToothFairy3 anatomical templates (outer+roots, inner dentin, pulp cavity)
to 3DTeethSAM segmented patient intraoral crowns via batched PyTorch yaw-locked
ICP, preserving all anatomical layers per tooth without losing any object.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

logger = logging.getLogger("dinodental.surface3d.template_fusion")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def resolve_template_dir(template_dir: str | Path | None = None) -> Path | None:
    """Resolve the ToothFairy3 3-layer templates directory across HPC and local paths."""
    if template_dir is not None:
        explicit = Path(template_dir)
        if not explicit.exists():
            raise FileNotFoundError(f"Requested template_dir does not exist: {explicit}")
        return explicit

    env_dir = os.environ.get("DINODENTAL_TEMPLATE_DIR", "").strip()
    user_name = os.environ.get("USER") or os.environ.get("USERNAME") or "alexgp008"
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path("/scratch/alexgp008/toothfairy3_templates"),
        Path(f"/scratch/{user_name}/toothfairy3_templates"),
        Path("/nfs/slurm/alexgp008/scratch/toothfairy3_templates"),
        REPO_ROOT / "data" / "toothfairy3_templates",
        Path("/content/tf3_templates"),
    ])
    for cand in candidates:
        if cand.exists() and any(cand.glob("tooth_*_outer.stl")):
            return cand
    return None


def fast_submesh(mesh: trimesh.Trimesh, face_mask: np.ndarray) -> trimesh.Trimesh | None:
    """Extract a compact submesh from a boolean face mask."""
    faces = mesh.faces[face_mask]
    if len(faces) == 0:
        return None
    uniq, inv = np.unique(faces, return_inverse=True)
    return trimesh.Trimesh(vertices=mesh.vertices[uniq], faces=inv.reshape(-1, 3), process=False)


def _safe_centroid(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return finite geometric centroid even for open/zero-volume meshes where `mesh.centroid` can NaN."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) == 0:
        return np.zeros(3, dtype=np.float64)
    if mesh.is_watertight and abs(float(mesh.volume)) > 1e-12:
        c = np.asarray(mesh.centroid, dtype=np.float64)
        if np.all(np.isfinite(c)):
            return c
    return verts.mean(axis=0)


def _outward_face_normals(mesh: trimesh.Trimesh) -> np.ndarray:
    fn = np.asarray(mesh.face_normals, dtype=np.float64).copy()
    if len(fn) == 0:
        return fn
    check = float(np.mean(np.sum((mesh.triangles_center - _safe_centroid(mesh)) * fn, axis=1)))
    if check < 0.0:
        fn = -fn

    # Repair tiny locally inverted sliver triangles caused by vertex clamping pinches
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    pos = areas > 1e-12
    if np.any(pos) and len(fn) > 4:
        med_area = float(np.median(areas[pos]))
        adj = mesh.face_adjacency
        if len(adj) > 0:
            nbr_sum = np.zeros_like(fn)
            w0 = areas[adj[:, 1]]
            w1 = areas[adj[:, 0]]
            np.add.at(nbr_sum, adj[:, 0], fn[adj[:, 1]] * w0[:, None])
            np.add.at(nbr_sum, adj[:, 1], fn[adj[:, 0]] * w1[:, None])
            nbr_norm = np.linalg.norm(nbr_sum, axis=1)
            has_nbr = nbr_norm > 1e-12
            dots = np.sum(fn * nbr_sum, axis=1) / np.where(has_nbr, nbr_norm, 1.0)
            inverted = (areas < (0.25 * med_area)) & has_nbr & (dots < -0.25)
            if np.any(inverted):
                fn[inverted] = -fn[inverted]

    return fn


def _nearest_surface_points(
    mesh: trimesh.Trimesh,
    pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find exact closest 3D surface points & triangle IDs via Open3D/rtree, with exact NumPy triangle fallback."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    if len(pts_arr) == 0 or len(mesh.faces) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )

    valid_tris = np.nonzero(np.asarray(mesh.area_faces, dtype=np.float64) > 1e-11)[0]
    if len(valid_tris) == 0:
        valid_tris = np.arange(len(mesh.faces), dtype=np.int64)
    all_faces = np.asarray(mesh.faces, dtype=np.int64)[valid_tris]
    verts = np.asarray(mesh.vertices, dtype=np.float64)

    try:
        import open3d as o3d

        scene = o3d.t.geometry.RaycastingScene()
        t_mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(verts.astype(np.float32)),
            o3d.core.Tensor(all_faces.astype(np.int32)),
        )
        scene.add_triangles(t_mesh)
        ans = scene.compute_closest_points(o3d.core.Tensor(pts_arr.astype(np.float32)))
        cp = ans["points"].numpy().astype(np.float64)
        tri_ids = valid_tris[ans["primitive_ids"].numpy().astype(np.int64)]
        dists = np.linalg.norm(pts_arr - cp, axis=1)
        return cp, dists, tri_ids
    except Exception:
        pass

    if len(valid_tris) == len(mesh.faces):
        try:
            closest_pts, dists, tri_ids = mesh.nearest.on_surface(pts_arr)
            return (
                np.asarray(closest_pts, dtype=np.float64),
                np.asarray(dists, dtype=np.float64),
                np.asarray(tri_ids, dtype=np.int64),
            )
        except Exception:
            pass

    from scipy.spatial import cKDTree

    centers = np.asarray(mesh.triangles_center, dtype=np.float64)[valid_tris]
    k = min(8, len(all_faces))
    _, cand = cKDTree(centers).query(pts_arr, k=k)
    if k == 1:
        cand = cand[:, None]

    tris = verts[all_faces[cand]]  # (N, k, 3, 3)
    A = tris[:, :, 0, :]
    B = tris[:, :, 1, :]
    C = tris[:, :, 2, :]
    P = pts_arr[:, None, :]

    ab = B - A
    ac = C - A
    ap = P - A
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = P - B
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp_v = P - C
    d5 = np.sum(ab * cp_v, axis=-1)
    d6 = np.sum(ac * cp_v, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom_f = va + vb + vc
    safe_df = np.where(np.abs(denom_f) > 1e-18, denom_f, 1.0)
    proj = A + ab * (vb / safe_df)[..., None] + ac * (vc / safe_df)[..., None]

    # Boundary Voronoi regions overwrite inside projection cleanly
    e_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-18, (d4 - d3) + (d5 - d6), 1.0)
    proj = np.where(e_bc[..., None], B + w_bc[..., None] * (C - B), proj)

    e_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = d2 / np.where(np.abs(d2 - d6) > 1e-18, d2 - d6, 1.0)
    proj = np.where(e_ac[..., None], A + w_ac[..., None] * ac, proj)

    e_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    w_ab = d1 / np.where(np.abs(d1 - d3) > 1e-18, d1 - d3, 1.0)
    proj = np.where(e_ab[..., None], A + w_ab[..., None] * ab, proj)

    v_c = (d6 >= 0.0) & (d5 <= d6)
    proj = np.where(v_c[..., None], C, proj)

    v_b = (d3 >= 0.0) & (d4 <= d3)
    proj = np.where(v_b[..., None], B, proj)

    v_a = (d1 <= 0.0) & (d2 <= 0.0)
    proj = np.where(v_a[..., None], A, proj)

    sq_d = np.sum((proj - P) ** 2, axis=-1)
    best_j = np.argmin(sq_d, axis=1)
    row_i = np.arange(len(pts_arr))
    closest_pts = proj[row_i, best_j]
    best_tri_ids = valid_tris[cand[row_i, best_j]]
    dists = np.sqrt(sq_d[row_i, best_j])
    return closest_pts, dists, best_tri_ids.astype(np.int64)


def detect_ios_occlusal_axis(scan_meshes: dict[str, trimesh.Trimesh]) -> np.ndarray:
    """Compute the occlusal axis normal to the dental arch plane, pointing toward crowns."""
    tooth_meshes = [m for k, m in scan_meshes.items() if k.startswith("tooth_") and len(m.vertices) > 0]
    if not tooth_meshes:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if len(tooth_meshes) >= 3:
        centroids = np.array([m.centroid for m in tooth_meshes], dtype=np.float64)
        teeth_mid = centroids.mean(axis=0)
        centered = centroids - teeth_mid
        _, sv, vh = np.linalg.svd(centered, full_matrices=False)
        line_axis = vh[0] / max(float(np.linalg.norm(vh[0])), 1e-12)

        gum = scan_meshes.get("gum_00")
        # Guard degenerate rank-1 (nearly collinear) tooth arrangements (e.g. anterior-only segments)
        if len(sv) >= 2 and float(sv[1]) >= 0.08 * max(float(sv[0]), 1e-12):
            up = vh[-1]
        elif gum is not None and len(gum.vertices) > 0:
            raw_dir = teeth_mid - np.asarray(gum.centroid, dtype=np.float64)
            raw_dir = raw_dir - np.dot(raw_dir, line_axis) * line_axis
            up = raw_dir if float(np.linalg.norm(raw_dir)) > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            raw_dir = np.mean([_outward_face_normals(m).mean(axis=0) for m in tooth_meshes if len(m.faces) > 0], axis=0)
            raw_dir = raw_dir - np.dot(raw_dir, line_axis) * line_axis
            up = raw_dir if float(np.linalg.norm(raw_dir)) > 1e-6 else vh[-1]
        up = up / max(float(np.linalg.norm(up)), 1e-12)

        if gum is not None and len(gum.vertices) > 0:
            from scipy.spatial import cKDTree

            gum_verts = np.asarray(gum.vertices, dtype=np.float64)
            if len(gum_verts) > 8000:
                step = max(1, len(gum_verts) // 8000)
                gum_verts = gum_verts[::step][:8000]
            gum_tree = cKDTree(gum_verts)
            pos_pts, neg_pts = [], []
            for m in tooth_meshes:
                verts = np.asarray(m.vertices, dtype=np.float64)
                proj = verts @ up
                hi = proj >= float(np.percentile(proj, 85))
                lo = proj <= float(np.percentile(proj, 15))
                if np.any(hi):
                    pos_pts.append(verts[hi])
                if np.any(lo):
                    neg_pts.append(verts[lo])
            if pos_pts and neg_pts:
                d_pos = float(gum_tree.query(np.vstack(pos_pts))[0].mean())
                d_neg = float(gum_tree.query(np.vstack(neg_pts))[0].mean())
                if abs(d_pos - d_neg) > 1e-5:
                    if d_pos < d_neg:
                        up = -up
                elif float(np.dot(up, teeth_mid - gum.centroid)) < 0.0:
                    up = -up
            elif float(np.dot(up, teeth_mid - gum.centroid)) < 0.0:
                up = -up
        else:
            mean_norm = np.mean([_outward_face_normals(m).mean(axis=0) for m in tooth_meshes if len(m.faces) > 0], axis=0)
            if float(np.dot(up, mean_norm)) < 0.0:
                up = -up
        return up

    mean_norm = np.mean([_outward_face_normals(m).mean(axis=0) for m in tooth_meshes if len(m.faces) > 0], axis=0)
    norm = float(np.linalg.norm(mean_norm))
    if norm > 1e-8:
        return mean_norm / norm
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def detect_template_crown_axis(
    template_dir: str | Path,
    arch_type: str = "upper",
    flip: bool = False,
) -> np.ndarray:
    """Determine the crown-pointing unit vector in template space for upper or lower arch."""
    tdir = Path(template_dir)
    is_lower = arch_type.strip().lower() == "lower"
    meta_path = tdir / "templates_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            key = "lower_crown_axis" if is_lower else "upper_crown_axis"
            if key in meta and len(meta[key]) == 3:
                up = np.asarray(meta[key], dtype=np.float64)
                norm = float(np.linalg.norm(up))
                if norm > 1e-8:
                    up = up / norm
                    return -up if flip else up
        except Exception as exc:
            logger.warning(f"[TemplateFusion] Failed reading {meta_path}: {exc}")

    fdi_anteriors = (31, 32, 33, 41, 42, 43) if is_lower else (11, 12, 13, 21, 22, 23)
    anteriors = [
        trimesh.load(str(tdir / f"tooth_{fdi}_outer.stl"), force="mesh", process=False)
        for fdi in fdi_anteriors
        if (tdir / f"tooth_{fdi}_outer.stl").exists()
    ]
    if not anteriors:
        anteriors = [
            trimesh.load(str(p), force="mesh", process=False)
            for p in sorted(tdir.glob("tooth_*_outer.stl"))[:6]
        ]
    if not anteriors:
        up = np.array([0.0, 0.0, 1.0 if is_lower else -1.0], dtype=np.float64)
        return -up if flip else up

    axis = int(np.argmax(np.mean([m.extents for m in anteriors], axis=0)))
    other = [a for a in range(3) if a != axis]
    hi_s, lo_s = [], []
    for m in anteriors:
        h = m.vertices[:, axis]
        h_min, span = float(h.min()), max(float(h.max() - h.min()), 1e-8)
        hi = m.vertices[(h >= h_min + 0.65 * span) & (h <= h_min + 0.90 * span)][:, other]
        lo = m.vertices[(h >= h_min + 0.10 * span) & (h <= h_min + 0.35 * span)][:, other]
        if len(hi) > 10 and len(lo) > 10:
            hi_s.append(float(np.linalg.norm(hi.max(axis=0) - hi.min(axis=0))))
            lo_s.append(float(np.linalg.norm(lo.max(axis=0) - lo.min(axis=0))))

    sign = 1.0 if (not hi_s or np.mean(hi_s) >= np.mean(lo_s)) else -1.0
    if flip:
        sign = -sign
    up = np.zeros(3, dtype=np.float64)
    up[axis] = sign
    return up


def rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute 3x3 rotation matrix rotating unit vector `a` onto unit vector `b`."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(a, ortho)
        ax /= max(float(np.linalg.norm(ax)), 1e-12)
        return -np.eye(3, dtype=np.float64) + 2.0 * np.outer(ax, ax)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def _kabsch_3d(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    with_scaling: bool = False,
    scale_bounds: tuple[float, float] = (0.75, 1.30),
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute proper (det=+1) Kabsch/Umeyama transform mapping `src_pts -> dst_pts`."""
    if len(src_pts) < 3 or len(dst_pts) != len(src_pts):
        return None
    mu_s = src_pts.mean(axis=0)
    mu_d = dst_pts.mean(axis=0)
    sc = src_pts - mu_s
    dc = dst_pts - mu_d
    s_var = float(np.sum(sc * sc))
    if s_var < 1e-10:
        return None
    sv = np.linalg.svd(sc, compute_uv=False)
    if len(sv) < 2 or float(sv[1]) < 1e-5:
        return None

    H = dc.T @ sc
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if float(np.linalg.det(U @ Vt)) >= 0.0 else -1.0
    R = U @ np.diag([1.0, 1.0, d]) @ Vt

    if with_scaling:
        sc_rot = sc @ R.T
        s_raw = float(np.sum(sc_rot * dc) / max(s_var, 1e-12))
        s = float(np.clip(s_raw, scale_bounds[0], scale_bounds[1]))
    else:
        s = 1.0

    t = mu_d - s * (R @ mu_s)
    return R, t, s


def compute_landmark_kabsch_transform(
    tmpl_lm: dict[str, Any],
    pat_lm: dict[str, Any],
    tpl_up: np.ndarray | None = None,
    ios_up: np.ndarray | None = None,
    R_arch: np.ndarray | None = None,
    max_tilt_deg: float = 30.0,
    max_arch_dev_deg: float = 55.0,
) -> tuple[np.ndarray, np.ndarray, float, int] | None:
    """Compute 6-DoF similarity transform `(R, t, s, n_pairs)` aligning template landmarks to patient landmarks."""
    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []

    for cls_name in ("Mesial", "Distal", "FacialPoint", "OuterPoint", "InnerPoint"):
        sv = tmpl_lm.get(cls_name)
        dv = pat_lm.get(cls_name)
        if sv is not None and dv is not None:
            src_list.append(np.asarray(sv, dtype=np.float64))
            dst_list.append(np.asarray(dv, dtype=np.float64))

    s_cusps = tmpl_lm.get("Cusp")
    d_cusps = pat_lm.get("Cusp")
    if isinstance(s_cusps, list) and isinstance(d_cusps, list) and len(s_cusps) > 0 and len(d_cusps) > 0:
        src_list.append(np.mean(np.asarray(s_cusps, dtype=np.float64), axis=0))
        dst_list.append(np.mean(np.asarray(d_cusps, dtype=np.float64), axis=0))

    if len(src_list) < 3:
        return None

    res = _kabsch_3d(
        np.stack(src_list, axis=0),
        np.stack(dst_list, axis=0),
        with_scaling=True,
        scale_bounds=(0.75, 1.30),
    )
    if res is None:
        return None

    R, t, s = res
    if tpl_up is not None and ios_up is not None:
        u_tpl = np.asarray(tpl_up, dtype=np.float64)
        u_ios = np.asarray(ios_up, dtype=np.float64)
        u_tpl = u_tpl / max(float(np.linalg.norm(u_tpl)), 1e-12)
        u_ios = u_ios / max(float(np.linalg.norm(u_ios)), 1e-12)
        min_cos = float(np.cos(np.deg2rad(max_tilt_deg)))
        if float(np.dot(R @ u_tpl, u_ios)) < min_cos:
            return None
    if R_arch is not None:
        arch_dev_deg = float(np.degrees(np.arccos(np.clip((np.trace(R @ R_arch.T) - 1.0) / 2.0, -1.0, 1.0))))
        if arch_dev_deg > float(max_arch_dev_deg):
            return None

    return R, t, s, len(src_list)


def compute_arch_kabsch_init(
    work_meshes: dict[str, trimesh.Trimesh],
    cbct_centroids_m: dict[str, list[float]] | None,
    tpl_up: np.ndarray,
    ios_up: np.ndarray,
    arch_type: str = "upper",
) -> np.ndarray | None:
    """Compute rigid arch-level Kabsch rotation from shared tooth centroids (fallback when landmarks are absent)."""
    if not cbct_centroids_m:
        return None

    quad_prefixes = ("tooth_1", "tooth_2") if arch_type.strip().lower() == "upper" else ("tooth_3", "tooth_4")
    src_c: list[np.ndarray] = []
    dst_c: list[np.ndarray] = []
    for name, mesh in sorted(work_meshes.items()):
        if not name.startswith(quad_prefixes) or name not in cbct_centroids_m:
            continue
        if len(mesh.vertices) == 0:
            continue
        src_c.append(np.asarray(cbct_centroids_m[name], dtype=np.float64))
        dst_c.append(np.asarray(mesh.centroid, dtype=np.float64))

    if len(src_c) < 3:
        return None

    res = _kabsch_3d(np.stack(src_c, axis=0), np.stack(dst_c, axis=0), with_scaling=False)
    if res is None:
        return None
    R_arch, _, _ = res
    if float(np.dot(R_arch @ tpl_up, ios_up)) < 0.50:
        return None
    return R_arch


def _rodrigues_between_batched(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 minimal rotation matrices rotating unit vectors `a` -> `b`."""
    B = a.shape[0]
    device, dtype = a.device, a.dtype
    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
    v = torch.linalg.cross(a, b, dim=-1)
    c = (a * b).sum(dim=-1).clamp(-0.9999, 1.0)
    vx = torch.zeros((B, 3, 3), device=device, dtype=dtype)
    vx[:, 0, 1] = -v[:, 2]
    vx[:, 0, 2] = v[:, 1]
    vx[:, 1, 0] = v[:, 2]
    vx[:, 1, 2] = -v[:, 0]
    vx[:, 2, 0] = -v[:, 1]
    vx[:, 2, 1] = v[:, 0]
    factor = 1.0 / (1.0 + c).clamp(min=1e-6)
    return eye3 + vx + torch.bmm(vx, vx) * factor[:, None, None]


def _clamp_relative_rotation_swing_twist(
    R_cand: torch.Tensor,
    R_init: torch.Tensor,
    u_ref: torch.Tensor,
    max_tilt_rad: float,
    max_yaw_rad: float,
) -> torch.Tensor:
    """Clamp `R_cand @ R_init.T` swing (tilt from `u_ref`) & twist (yaw around `u_ref`)."""
    B = R_cand.shape[0]
    device, dtype = R_cand.device, R_cand.dtype
    u = u_ref / u_ref.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    R_rel = torch.bmm(R_cand, R_init.transpose(1, 2))

    # Swing: geodesic rotation of u -> u_new, clamped to max_tilt_rad
    u_new = torch.bmm(R_rel, u.unsqueeze(-1)).squeeze(-1)
    u_new = u_new / u_new.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    dot = (u * u_new).sum(dim=-1).clamp(-1.0, 1.0)
    tilt = torch.acos(dot)
    perp = u_new - dot[:, None] * u
    perp_dir = perp / perp.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    max_t = torch.tensor(float(max_tilt_rad), device=device, dtype=dtype)
    u_clamped = torch.where(
        (tilt > max_t)[:, None],
        torch.cos(max_t) * u + torch.sin(max_t) * perp_dir,
        u_new,
    )

    R_swing_full = _rodrigues_between_batched(u, u_new)
    R_swing_clamped = _rodrigues_between_batched(u, u_clamped)

    # Twist: pure axial rotation around u
    R_twist = torch.bmm(R_swing_full.transpose(1, 2), R_rel)
    skew_vec = torch.stack(
        [
            R_twist[:, 2, 1] - R_twist[:, 1, 2],
            R_twist[:, 0, 2] - R_twist[:, 2, 0],
            R_twist[:, 1, 0] - R_twist[:, 0, 1],
        ],
        dim=-1,
    )
    sin_yaw = 0.5 * (skew_vec * u).sum(dim=-1)
    cos_yaw = 0.5 * (R_twist[:, 0, 0] + R_twist[:, 1, 1] + R_twist[:, 2, 2] - 1.0)
    yaw = torch.atan2(sin_yaw, cos_yaw).clamp(-float(max_yaw_rad), float(max_yaw_rad))

    Ku = torch.zeros((B, 3, 3), device=device, dtype=dtype)
    Ku[:, 0, 1] = -u[:, 2]
    Ku[:, 0, 2] = u[:, 1]
    Ku[:, 1, 0] = u[:, 2]
    Ku[:, 1, 2] = -u[:, 0]
    Ku[:, 2, 0] = -u[:, 1]
    Ku[:, 2, 1] = u[:, 0]
    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
    R_twist_clamped = (
        eye3
        + torch.sin(yaw)[:, None, None] * Ku
        + (1.0 - torch.cos(yaw))[:, None, None] * torch.bmm(Ku, Ku)
    )

    R_rel_clamped = torch.bmm(R_swing_clamped, R_twist_clamped)
    return torch.bmm(R_rel_clamped, R_init)


@torch.no_grad()
def batched_icp_6dof_bounded_gpu(
    src: torch.Tensor,
    tgt: torch.Tensor,
    R_init: torch.Tensor,
    t_init: torch.Tensor,
    s_init: torch.Tensor,
    tooth_up_init: torch.Tensor,
    max_dist: float,
    iters: int,
    with_scaling: bool = False,
    max_tilt_rad: float = float(np.deg2rad(12.0)),
    max_yaw_rad: float = float(np.deg2rad(18.0)),
    R_anchor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched 6-DoF SVD-ICP bounded in tilt & yaw relative to `R_anchor` (or `R_init`)."""
    B = src.shape[0]
    device, dtype = src.device, src.dtype
    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
    R_ref = R_init if R_anchor is None else R_anchor

    R_cum = R_init.clone()
    t_cum = t_init.clone()
    s_cum = s_init.clone()
    cur = s_cum[:, None, None] * torch.bmm(src, R_cum.transpose(1, 2)) + t_cum[:, None, :]

    for _ in range(iters):
        dists, nn_idx = torch.cdist(cur, tgt).min(dim=-1)
        matched = torch.gather(tgt, 1, nn_idx.unsqueeze(-1).expand(-1, -1, 3))

        mask = (dists < max_dist).to(dtype).unsqueeze(-1)
        cnt = mask.sum(dim=1, keepdim=True)
        valid = cnt.squeeze(-1).squeeze(-1) >= 12
        safe_cnt = cnt.clamp(min=1.0)

        mu_s = (cur * mask).sum(dim=1, keepdim=True) / safe_cnt
        mu_t = (matched * mask).sum(dim=1, keepdim=True) / safe_cnt
        sc = (cur - mu_s) * mask
        tc = (matched - mu_t) * mask

        H = torch.bmm(tc.transpose(1, 2), sc)
        U, _, Vh = torch.linalg.svd(H)
        det = torch.linalg.det(torch.bmm(U, Vh))
        D = eye3.clone()
        D[:, 2, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
        R_step_raw = torch.bmm(torch.bmm(U, D), Vh)

        R_cand = torch.bmm(R_step_raw, R_cum)
        R_bounded = _clamp_relative_rotation_swing_twist(
            R_cand, R_ref, tooth_up_init, max_tilt_rad=max_tilt_rad, max_yaw_rad=max_yaw_rad
        )
        R_step = torch.bmm(R_bounded, R_cum.transpose(1, 2))

        if with_scaling:
            sc_rot = torch.bmm(sc, R_step.transpose(1, 2))
            num = (sc_rot * tc).sum(dim=(1, 2))
            den = (sc * sc).sum(dim=(1, 2)).clamp(min=1e-12)
            step_s = (num / den).clamp(0.95, 1.05)
        else:
            step_s = torch.ones(B, device=device, dtype=dtype)

        t_step = mu_t.squeeze(1) - step_s[:, None] * torch.bmm(mu_s, R_step.transpose(1, 2)).squeeze(1)

        R_step = torch.where(valid[:, None, None], R_step, eye3)
        t_step = torch.where(valid[:, None], t_step, torch.zeros_like(t_step))
        step_s = torch.where(valid, step_s, torch.ones_like(step_s))

        cur = step_s[:, None, None] * torch.bmm(cur, R_step.transpose(1, 2)) + t_step[:, None, :]
        R_cum = torch.where(valid[:, None, None], R_bounded, R_cum)
        s_cum = s_cum * step_s
        t_cum = step_s[:, None] * torch.bmm(R_step, t_cum.unsqueeze(-1)).squeeze(-1) + t_step

    dists, _ = torch.cdist(cur, tgt).min(dim=-1)
    inliers = dists < max_dist
    fitness = inliers.to(dtype).mean(dim=-1)
    rmse = torch.sqrt(((dists * inliers.to(dtype)) ** 2).sum(dim=-1) / inliers.sum(dim=-1).clamp(min=1))
    return R_cum, t_cum, s_cum, fitness, rmse


@torch.no_grad()
def batched_icp_gpu(
    src: torch.Tensor,
    tgt: torch.Tensor,
    R_init: torch.Tensor,
    t_init: torch.Tensor,
    s_init: torch.Tensor,
    ios_up: torch.Tensor,
    max_dist: float,
    iters: int,
    with_scaling: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched PyTorch yaw-locked ICP around `ios_up` (zero pitch/roll drift)."""
    B = src.shape[0]
    device, dtype = src.device, src.dtype
    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)

    u = ios_up / ios_up.norm().clamp(min=1e-12)
    ref = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
    if torch.abs(torch.dot(u, ref)) > 0.9:
        ref = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype)
    e1 = torch.linalg.cross(u, ref)
    e1 = e1 / e1.norm().clamp(min=1e-12)
    e2 = torch.linalg.cross(u, e1)

    ux, uy, uz = u[0], u[1], u[2]
    K_skew = torch.tensor(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        device=device,
        dtype=dtype,
    )
    K_sq = K_skew @ K_skew

    R_cum = R_init.clone()
    t_cum = t_init.clone()
    s_cum = s_init.clone()
    cur = s_cum[:, None, None] * torch.bmm(src, R_cum.transpose(1, 2)) + t_cum[:, None, :]

    for _ in range(iters):
        dists, nn_idx = torch.cdist(cur, tgt).min(dim=-1)
        matched = torch.gather(tgt, 1, nn_idx.unsqueeze(-1).expand(-1, -1, 3))

        mask = (dists < max_dist).to(dtype).unsqueeze(-1)
        cnt = mask.sum(dim=1, keepdim=True)
        valid = cnt.squeeze(-1).squeeze(-1) >= 12
        safe_cnt = cnt.clamp(min=1.0)

        mu_s = (cur * mask).sum(dim=1, keepdim=True) / safe_cnt
        mu_t = (matched * mask).sum(dim=1, keepdim=True) / safe_cnt
        sc = (cur - mu_s) * mask
        tc = (matched - mu_t) * mask

        sx = (sc * e1).sum(dim=-1)
        sy = (sc * e2).sum(dim=-1)
        tx = (tc * e1).sum(dim=-1)
        ty = (tc * e2).sum(dim=-1)

        c_num = (sx * tx + sy * ty).sum(dim=1)
        s_num = (sx * ty - sy * tx).sum(dim=1)
        theta = torch.atan2(s_num, c_num)

        R_step = (
            eye3
            + torch.sin(theta)[:, None, None] * K_skew[None]
            + (1.0 - torch.cos(theta))[:, None, None] * K_sq[None]
        )

        if with_scaling:
            sc_rot = torch.bmm(sc, R_step.transpose(1, 2))
            num = (sc_rot * tc).sum(dim=(1, 2))
            den = (sc * sc).sum(dim=(1, 2)).clamp(min=1e-12)
            step_s = (num / den).clamp(0.95, 1.05)
        else:
            step_s = torch.ones(B, device=device, dtype=dtype)

        t_step = mu_t.squeeze(1) - step_s[:, None] * torch.bmm(mu_s, R_step.transpose(1, 2)).squeeze(1)

        R_step = torch.where(valid[:, None, None], R_step, eye3)
        t_step = torch.where(valid[:, None], t_step, torch.zeros_like(t_step))
        step_s = torch.where(valid, step_s, torch.ones_like(step_s))

        cur = step_s[:, None, None] * torch.bmm(cur, R_step.transpose(1, 2)) + t_step[:, None, :]
        R_cum = torch.bmm(R_step, R_cum)
        s_cum = s_cum * step_s
        t_cum = step_s[:, None] * torch.bmm(R_step, t_cum.unsqueeze(-1)).squeeze(-1) + t_step

    dists, _ = torch.cdist(cur, tgt).min(dim=-1)
    inliers = dists < max_dist
    fitness = inliers.to(dtype).mean(dim=-1)
    rmse = torch.sqrt(((dists * inliers.to(dtype)) ** 2).sum(dim=-1) / inliers.sum(dim=-1).clamp(min=1))
    return R_cum, t_cum, s_cum, fitness, rmse


def _build_crown_envelope(
    ios_crown: trimesh.Trimesh,
    ios_up: np.ndarray,
    n_bins: int = 36,
    grid_res: int = 16,
) -> dict[str, Any]:
    """Build a tooth-local cylindrical envelope, 2D triangle ceiling grid, & occlusal tree for `ios_crown`."""
    from scipy.spatial import cKDTree

    u = np.asarray(ios_up, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(u, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(u, ref)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(u, e1)

    origin = np.asarray(ios_crown.centroid, dtype=np.float64)
    rel = np.asarray(ios_crown.vertices, dtype=np.float64) - origin
    x = rel @ e1
    y = rel @ e2
    z = rel @ u
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    bins = np.floor(((theta + np.pi) / (2.0 * np.pi)) * n_bins).astype(np.int64) % n_bins

    h_rim = np.full(n_bins, np.nan, dtype=np.float64)
    r_rim = np.full(n_bins, np.nan, dtype=np.float64)
    r_max = np.full(n_bins, np.nan, dtype=np.float64)

    for b in range(n_bins):
        mask = bins == b
        if not np.any(mask):
            continue
        zb = z[mask]
        rb = r[mask]
        h_rim[b] = float(np.percentile(zb, 5))
        low = zb <= float(np.percentile(zb, 25))
        r_rim[b] = float(np.median(rb[low])) if np.any(low) else float(np.median(rb))
        r_max[b] = float(np.max(rb))

    def _interp_circular(arr: np.ndarray, fallback: float) -> np.ndarray:
        valid = np.nonzero(~np.isnan(arr))[0]
        if len(valid) == 0:
            return np.full_like(arr, fallback)
        if len(valid) == len(arr):
            return arr
        xp = np.concatenate([valid - n_bins, valid, valid + n_bins]).astype(np.float64)
        fp = np.concatenate([arr[valid], arr[valid], arr[valid]])
        return np.interp(np.arange(n_bins, dtype=np.float64), xp, fp)

    h_rim = _interp_circular(h_rim, float(np.percentile(z, 5)))
    r_rim = _interp_circular(r_rim, float(np.median(r)))
    r_max = _interp_circular(r_max, float(np.max(r)))

    h_rim_smooth = h_rim.copy()
    r_rim_smooth = r_rim.copy()
    for _ in range(2):
        h_rim_smooth = 0.25 * np.roll(h_rim_smooth, -1) + 0.50 * h_rim_smooth + 0.25 * np.roll(h_rim_smooth, 1)
        r_rim_smooth = 0.25 * np.roll(r_rim_smooth, -1) + 0.50 * r_rim_smooth + 0.25 * np.roll(r_rim_smooth, 1)
    h_rim_cut = np.minimum(h_rim_smooth, float(np.percentile(z, 35)))

    upper_mask = z >= h_rim[bins]
    if not np.any(upper_mask):
        upper_mask = np.ones(len(z), dtype=bool)
    xy_upper = np.column_stack([x[upper_mask], y[upper_mask]])
    z_upper = z[upper_mask]
    xy_tree = cKDTree(xy_upper)

    z_min = float(z.min())
    z_max = float(z.max())
    cervical_z = float(np.percentile(z, 15))

    faces = np.asarray(ios_crown.faces, dtype=np.int64)
    if len(faces) > 0:
        tri_x_all = x[faces]
        tri_y_all = y[faces]
        tri_z_all = z[faces]
        denom_all = (
            (tri_y_all[:, 1] - tri_y_all[:, 2]) * (tri_x_all[:, 0] - tri_x_all[:, 2])
            + (tri_x_all[:, 2] - tri_x_all[:, 1]) * (tri_y_all[:, 0] - tri_y_all[:, 2])
        )
        valid_tri = np.abs(denom_all) > 1e-14
        tri_x = tri_x_all[valid_tri]
        tri_y = tri_y_all[valid_tri]
        tri_z = tri_z_all[valid_tri]
        tri_denom = denom_all[valid_tri]
    else:
        tri_x = np.zeros((0, 3), dtype=np.float64)
        tri_y = np.zeros((0, 3), dtype=np.float64)
        tri_z = np.zeros((0, 3), dtype=np.float64)
        tri_denom = np.zeros(0, dtype=np.float64)

    G = int(grid_res)
    gx_min = float(x.min()) - 1e-5
    gx_max = float(x.max()) + 1e-5
    gy_min = float(y.min()) - 1e-5
    gy_max = float(y.max()) + 1e-5
    gx_step = max((gx_max - gx_min) / G, 1e-8)
    gy_step = max((gy_max - gy_min) / G, 1e-8)

    grid_cells: list[list[int]] = [[] for _ in range(G * G)]
    if len(tri_denom) > 0:
        tx_min = tri_x.min(axis=1)
        tx_max = tri_x.max(axis=1)
        ty_min = tri_y.min(axis=1)
        ty_max = tri_y.max(axis=1)
        cx0 = np.clip(np.floor((tx_min - gx_min) / gx_step).astype(np.int64), 0, G - 1)
        cx1 = np.clip(np.floor((tx_max - gx_min) / gx_step).astype(np.int64), 0, G - 1)
        cy0 = np.clip(np.floor((ty_min - gy_min) / gy_step).astype(np.int64), 0, G - 1)
        cy1 = np.clip(np.floor((ty_max - gy_min) / gy_step).astype(np.int64), 0, G - 1)
        for ti in range(len(tri_denom)):
            for cy_i in range(int(cy0[ti]), int(cy1[ti]) + 1):
                row_off = cy_i * G
                for cx_i in range(int(cx0[ti]), int(cx1[ti]) + 1):
                    grid_cells[row_off + cx_i].append(ti)
    grid_tris = [np.asarray(cell, dtype=np.int64) for cell in grid_cells]

    fn = _outward_face_normals(ios_crown)
    top_tris = (fn @ u) > 0.05 if len(fn) > 0 else np.zeros(0, dtype=bool)
    if np.any(top_tris) and len(faces) == len(top_tris):
        top_v_idx = np.unique(faces[top_tris])
    else:
        top_v_idx = np.nonzero(z >= h_rim[bins])[0]
    if len(top_v_idx) == 0:
        top_v_idx = np.arange(len(z), dtype=np.int64)
    top_xy_tree = cKDTree(np.column_stack([x[top_v_idx], y[top_v_idx]]))
    top_z = z[top_v_idx]

    return {
        "origin": origin,
        "e1": e1,
        "e2": e2,
        "u": u,
        "n_bins": n_bins,
        "x": x,
        "y": y,
        "z": z,
        "r": r,
        "bins": bins,
        "h_rim": h_rim,
        "h_rim_cut": h_rim_cut,
        "r_rim": r_rim,
        "r_rim_smooth": r_rim_smooth,
        "r_max": r_max,
        "xy_tree": xy_tree,
        "z_upper": z_upper,
        "z_min": z_min,
        "z_max": z_max,
        "cervical_z": cervical_z,
        "tri_x": tri_x,
        "tri_y": tri_y,
        "tri_z": tri_z,
        "tri_denom": tri_denom,
        "grid_res": G,
        "gx_min": gx_min,
        "gx_max": gx_max,
        "gy_min": gy_min,
        "gy_max": gy_max,
        "gx_step": gx_step,
        "gy_step": gy_step,
        "grid_tris": grid_tris,
        "top_xy_tree": top_xy_tree,
        "top_z": top_z,
    }


def _to_cylindrical(env: dict[str, Any], pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rel = np.asarray(pts, dtype=np.float64) - env["origin"]
    x = rel @ env["e1"]
    y = rel @ env["e2"]
    z = rel @ env["u"]
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    bins = np.floor(((theta + np.pi) / (2.0 * np.pi)) * env["n_bins"]).astype(np.int64) % env["n_bins"]
    return x, y, z, r, bins


def _query_exact_ios_ceiling(env: dict[str, Any], qx: np.ndarray, qy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Query exact maximum IOS surface height at each `(qx, qy)` via 2D triangle barycentric projection."""
    qx = np.asarray(qx, dtype=np.float64)
    qy = np.asarray(qy, dtype=np.float64)
    n_q = len(qx)
    z_top = np.full(n_q, -np.inf, dtype=np.float64)
    inside = np.zeros(n_q, dtype=bool)
    if n_q == 0 or len(env["tri_denom"]) == 0:
        return z_top, inside

    G = int(env["grid_res"])
    cx = np.floor((qx - env["gx_min"]) / env["gx_step"]).astype(np.int64)
    cy = np.floor((qy - env["gy_min"]) / env["gy_step"]).astype(np.int64)
    in_bounds = (cx >= 0) & (cx < G) & (cy >= 0) & (cy < G)
    valid_q = np.nonzero(in_bounds)[0]
    if len(valid_q) == 0:
        return z_top, inside

    cids = cy[valid_q] * G + cx[valid_q]
    order = np.argsort(cids)
    sorted_q = valid_q[order]
    sorted_cids = cids[order]
    uniq_cids, start_idx = np.unique(sorted_cids, return_index=True)
    end_idx = np.concatenate([start_idx[1:], [len(sorted_cids)]])

    tri_x = env["tri_x"]
    tri_y = env["tri_y"]
    tri_z = env["tri_z"]
    tri_denom = env["tri_denom"]
    grid_tris = env["grid_tris"]

    for u_i in range(len(uniq_cids)):
        cid = int(uniq_cids[u_i])
        t_idx = grid_tris[cid]
        if len(t_idx) == 0:
            continue
        q_idx = sorted_q[start_idx[u_i]:end_idx[u_i]]
        px = qx[q_idx][:, None]
        py = qy[q_idx][:, None]

        tx = tri_x[t_idx]
        ty = tri_y[t_idx]
        tz = tri_z[t_idx]
        den = tri_denom[t_idx][None, :]

        x0, x1, x2 = tx[:, 0][None, :], tx[:, 1][None, :], tx[:, 2][None, :]
        y0, y1, y2 = ty[:, 0][None, :], ty[:, 1][None, :], ty[:, 2][None, :]
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
        w2 = 1.0 - w0 - w1

        hit = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        zh = np.where(hit, w0 * tz[:, 0][None, :] + w1 * tz[:, 1][None, :] + w2 * tz[:, 2][None, :], -np.inf)
        best_z = zh.max(axis=1)
        is_hit = np.isfinite(best_z)
        if np.any(is_hit):
            hit_q = q_idx[is_hit]
            z_top[hit_q] = best_z[is_hit]
            inside[hit_q] = True

    return z_top, inside


def _query_local_crown_radius(env: dict[str, Any], q_bins: np.ndarray, q_z: np.ndarray) -> np.ndarray:
    out = np.empty(len(q_bins), dtype=np.float64)
    n_bins = env["n_bins"]
    for idx in range(len(q_bins)):
        b = int(q_bins[idx])
        zv = float(q_z[idx]) - 0.0002
        in_bin = (env["bins"] == b) & (env["z"] >= zv)
        if np.any(in_bin):
            out[idx] = float(np.percentile(env["r"][in_bin], 90))
        else:
            adj = (
                ((env["bins"] == b) | (env["bins"] == (b - 1) % n_bins) | (env["bins"] == (b + 1) % n_bins))
                & (env["z"] >= zv)
            )
            if np.any(adj):
                out[idx] = float(np.percentile(env["r"][adj], 90))
            else:
                out[idx] = 0.0002
    return out


def _enforce_below_ios_surface(
    mesh: trimesh.Trimesh,
    env: dict[str, Any],
    margin_z: float,
    margin_r: float,
    max_z_cap: float | None = None,
    root_mode: bool = False,
) -> trimesh.Trimesh:
    """Strictly clamp every vertex of `mesh` under the real IOS crown surface & within its silhouette."""
    if len(mesh.vertices) == 0:
        return mesh

    vx, vy, vz, vr, vbins = _to_cylindrical(env, mesh.vertices)
    rim_z = env["h_rim"][vbins]

    abs_cap = env["z_max"] - margin_z
    if max_z_cap is not None:
        abs_cap = min(abs_cap, float(max_z_cap))
    vz = np.minimum(vz, abs_cap)
    if root_mode:
        vz = np.minimum(vz, rim_z)

    z_top, inside = _query_exact_ios_ceiling(env, vx, vy)
    if np.any(inside):
        vz[inside] = np.minimum(vz[inside], z_top[inside] - margin_z)

    above_out = np.nonzero((~inside) & (vz > (rim_z - 0.0005)))[0]
    if len(above_out) > 0:
        is_interior_hole = vr[above_out] < (env["r_max"][vbins[above_out]] * 0.85)
        hole_idx = above_out[is_interior_hole]
        if len(hole_idx) > 0:
            k = min(6, len(env["top_z"]))
            _, knn = env["top_xy_tree"].query(np.column_stack([vx[hole_idx], vy[hole_idx]]), k=k)
            if k == 1:
                hole_ceil = env["top_z"][knn] - margin_z
            else:
                hole_ceil = np.min(env["top_z"][knn], axis=1) - margin_z
            vz[hole_idx] = np.minimum(vz[hole_idx], hole_ceil)

        out_idx = above_out[~is_interior_hole]
        if len(out_idx) > 0:
            r_mult = max(1.0 - margin_r / 0.012, 0.88)
            lo_s = np.full(len(out_idx), 0.25, dtype=np.float64)
            hi_s = np.full(len(out_idx), 1.00, dtype=np.float64)
            found = np.zeros(len(out_idx), dtype=bool)
            best_s = np.full(len(out_idx), 0.25, dtype=np.float64)
            best_zt = np.full(len(out_idx), env["cervical_z"], dtype=np.float64)
            for _ in range(7):
                mid_s = 0.5 * (lo_s + hi_s)
                zt_m, in_m = _query_exact_ios_ceiling(env, vx[out_idx] * mid_s, vy[out_idx] * mid_s)
                found |= in_m
                best_s = np.where(in_m, mid_s, best_s)
                best_zt = np.where(in_m, zt_m, best_zt)
                lo_s = np.where(in_m, mid_s, lo_s)
                hi_s = np.where(in_m, hi_s, mid_s)

            if np.any(found):
                s_use = best_s[found] * r_mult
                hit = out_idx[found]
                vx[hit] *= s_use
                vy[hit] *= s_use
                vz[hit] = np.minimum(vz[hit], best_zt[found] - margin_z)
            still = out_idx[~found]
            if len(still) > 0:
                vz[still] = np.minimum(vz[still], np.minimum(rim_z[still], env["cervical_z"]) - margin_z)

    # Final verification pass after radial inward pulls
    z_top_f, inside_f = _query_exact_ios_ceiling(env, vx, vy)
    if np.any(inside_f):
        vz[inside_f] = np.minimum(vz[inside_f], z_top_f[inside_f] - margin_z)
    vz = np.minimum(vz, abs_cap)
    if root_mode:
        vz = np.minimum(vz, rim_z)

    out = mesh.copy()
    out.vertices = (
        env["origin"][None, :]
        + vx[:, None] * env["e1"][None, :]
        + vy[:, None] * env["e2"][None, :]
        + vz[:, None] * env["u"][None, :]
    )
    out.fix_normals()
    return out


def _is_valid_ios_crown(mesh: trimesh.Trimesh, ios_up: np.ndarray) -> bool:
    """Return True only when `mesh` represents a real crown (not stray edentulous gum noise)."""
    if len(mesh.faces) < 30 or len(mesh.vertices) < 18:
        return False
    u = np.asarray(ios_up, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    z_proj = mesh.vertices @ u
    height = float(z_proj.max() - z_proj.min())
    if height < 0.0020:
        return False
    horiz_span = float(np.max(mesh.extents))
    if horiz_span < 0.0030:
        return False
    if float(mesh.area) < 1.5e-5:
        return False
    return True


def build_lower_root_fast(
    tpl_outer_aligned: trimesh.Trimesh,
    ios_crown: trimesh.Trimesh,
    ios_up: np.ndarray,
    style: str = "root_only",
    inset: float = 0.00035,
    env: dict[str, Any] | None = None,
) -> trimesh.Trimesh | None:
    """Extract aligned template roots cleanly below the patient's cervical rim via face pruning."""
    if env is None:
        env = _build_crown_envelope(ios_crown, ios_up)
    m = tpl_outer_aligned.copy()

    if style == "root_only":
        vx, vy, vz, vr, vbins = _to_cylindrical(env, m.vertices)
        rim_cut_all = env.get("h_rim_cut", env["h_rim"])
        v_ok = vz <= (rim_cut_all[vbins] + 0.0006)
        keep_faces = np.all(v_ok[m.faces], axis=1)
        sub = fast_submesh(m, keep_faces)
        if sub is None or len(sub.faces) < 20:
            return None
        m = sub

        # Smooth collar tuck into the gingival sulcus without crushing vertices onto a flat plane
        vx, vy, vz, vr, vbins = _to_cylindrical(env, m.vertices)
        rim_z = env.get("h_rim_cut", env["h_rim"])[vbins]
        rim_r = env.get("r_rim_smooth", env["r_rim"])[vbins]

        w = np.clip((vz - (rim_z - 0.0025)) / 0.0025, 0.0, 1.0)
        target_r = np.maximum(rim_r - inset, 0.0003)
        tuck = (w > 0.0) & (vr > target_r) & (vr > 1e-8)
        if np.any(tuck):
            new_r = vr[tuck] * (1.0 - w[tuck]) + target_r[tuck] * w[tuck]
            scale = new_r / vr[tuck]
            vx[tuck] *= scale
            vy[tuck] *= scale

        m.vertices = (
            env["origin"][None, :]
            + vx[:, None] * env["e1"][None, :]
            + vy[:, None] * env["e2"][None, :]
            + vz[:, None] * env["u"][None, :]
        )

        # Tuck any collar vertices extending outside the crown skirt cleanly inside instead of deleting the skirt
        near_crown = np.nonzero(vz > (env["z_min"] - 0.0002))[0]
        if len(near_crown) > 0:
            closest, _, tri_ids = _nearest_surface_points(ios_crown, m.vertices[near_crown])
            fn_ios = _outward_face_normals(ios_crown)
            sd = np.sum((m.vertices[near_crown] - closest) * fn_ios[tri_ids], axis=1)
            prot = (vz[near_crown] > (env["z_min"] + 0.0004)) & (sd > -0.00015)
            if np.any(prot):
                m.vertices[near_crown[prot]] = closest[prot] - fn_ios[tri_ids[prot]] * 0.00025

        # Prune any face rising above the IOS occlusal ceiling
        vx, vy, vz, _, _ = _to_cylindrical(env, m.vertices)
        z_top, inside = _query_exact_ios_ceiling(env, vx, vy)
        bad_v = (vz > (env["z_max"] - 0.0005)) | (inside & (vz > (z_top - 0.0002)))

        if np.any(bad_v):
            keep = ~np.any(bad_v[m.faces], axis=1)
            sub2 = fast_submesh(m, keep)
            if sub2 is None or len(sub2.faces) < 20:
                return None
            m = sub2

        m.merge_vertices()
        parts = m.split(only_watertight=False)
        if len(parts) > 1:
            kept_parts = [p for p in parts if len(p.faces) >= 25]
            if not kept_parts:
                return None
            m = kept_parts[0] if len(kept_parts) == 1 else trimesh.util.concatenate(kept_parts)

        m.fix_normals()
        return m

    ios_h = ios_crown.vertices @ ios_up
    gumline_h = float(np.percentile(ios_h, 5))
    face_normals = _outward_face_normals(ios_crown)
    v_h = m.vertices @ ios_up
    blend = np.clip((v_h - (gumline_h - 0.0010)) / 0.0010, 0.0, 1.0)
    above_mask = blend > 0.0

    if np.any(above_mask):
        pts = m.vertices[above_mask].copy()
        closest_pts, _, tri_ids = _nearest_surface_points(ios_crown, pts)
        normals = face_normals[tri_ids]
        signed_d = np.sum((pts - closest_pts) * normals, axis=1)
        protruding = signed_d > -inset
        if np.any(protruding):
            w = blend[above_mask][protruding, None]
            target = closest_pts[protruding] - normals[protruding] * inset
            pts[protruding] = pts[protruding] * (1.0 - w) + target * w
            m.vertices[above_mask] = pts

    return m


def _enforce_inside_3d_shell(
    mesh: trimesh.Trimesh,
    shell: trimesh.Trimesh,
    shell_fn: np.ndarray,
    env: dict[str, Any],
    crown_margin: float,
    root_margin: float,
    enforce_ios_cap: bool = True,
) -> trimesh.Trimesh:
    """Push any vertex protruding outside `shell` (IOS crown + root, or dentin) strictly inward in 3D."""
    if len(mesh.vertices) == 0 or len(shell.faces) == 0:
        return mesh

    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    rim_cut_arr = env.get("h_rim_cut", env["h_rim"])

    def _blended_margins(vz_arr: np.ndarray, bins_arr: np.ndarray) -> np.ndarray:
        t = np.clip((vz_arr - (rim_cut_arr[bins_arr] - 0.0020)) / 0.0020, 0.0, 1.0)
        return float(root_margin) * (1.0 - t) + float(crown_margin) * t

    for _ in range(2):
        _, _, vz, _, vbins = _to_cylindrical(env, verts)
        margins = _blended_margins(vz, vbins)
        closest, _, tri_ids = _nearest_surface_points(shell, verts)
        normals = shell_fn[tri_ids]
        sd = np.sum((verts - closest) * normals, axis=1)
        viol = sd > -margins
        if not np.any(viol):
            break
        verts[viol] = closest[viol] - normals[viol] * (margins[viol] + 0.00008)[:, None]

    out = mesh.copy()
    out.vertices = verts
    if enforce_ios_cap:
        out = _enforce_below_ios_surface(
            out,
            env,
            margin_z=crown_margin,
            margin_r=crown_margin,
            root_mode=False,
        )

    verts_f = np.asarray(out.vertices, dtype=np.float64).copy()
    for _ in range(2):
        _, _, vz_f, _, vbins_f = _to_cylindrical(env, verts_f)
        margins_f = _blended_margins(vz_f, vbins_f)
        closest_f, _, tri_ids_f = _nearest_surface_points(shell, verts_f)
        normals_f = shell_fn[tri_ids_f]
        sd_f = np.sum((verts_f - closest_f) * normals_f, axis=1)
        viol_f = sd_f > -(margins_f * 0.85)
        if not np.any(viol_f):
            break
        verts_f[viol_f] = closest_f[viol_f] - normals_f[viol_f] * margins_f[viol_f][:, None]

    # Local core-pullback safety loop for any remaining vertices inside a thin fold
    shell_vx, shell_vy, shell_vz, _, _ = _to_cylindrical(env, shell.vertices)
    shell_z_min = float(shell_vz.min())
    shell_center = _safe_centroid(shell)
    for it in range(18):
        vx_c, vy_c, vz_c, _, vbins_c = _to_cylindrical(env, verts_f)
        closest_c, _, tri_ids_c = _nearest_surface_points(shell, verts_f)
        normals_c = shell_fn[tri_ids_c]
        sd_c = np.sum((verts_f - closest_c) * normals_c, axis=1)
        bad_c = np.nonzero(sd_c > -0.00002)[0]
        if len(bad_c) == 0:
            break
        if it >= 12:
            valid_c = sd_c < -0.00005
            if np.any(valid_c):
                _, nn_idx = cKDTree(verts_f[valid_c]).query(verts_f[bad_c])
                blend = 1.0 if it == 17 else 0.60
                verts_f[bad_c] = (1.0 - blend) * verts_f[bad_c] + blend * verts_f[valid_c][nn_idx]
                continue
        for i in bad_c:
            z_i = vz_c[i]
            slice_mask = np.abs(shell_vz - z_i) <= 0.0018
            if np.any(slice_mask):
                s_idx = np.nonzero(slice_mask)[0]
                dxy = np.hypot(shell_vx[s_idx] - vx_c[i], shell_vy[s_idx] - vy_c[i])
                local_ring = dxy <= 0.0045
                if np.sum(local_ring) >= 6:
                    sub_i = s_idx[local_ring]
                else:
                    sub_i = s_idx[np.argsort(dxy)[:min(16, len(s_idx))]]
                cx = float(np.mean(shell_vx[sub_i]))
                cy = float(np.mean(shell_vy[sub_i]))
                cz = float(np.mean(shell_vz[sub_i]))
            else:
                cx, cy, cz = 0.0, 0.0, z_i
            if z_i > rim_cut_arr[vbins_c[i]]:
                z_tgt = min(z_i, cz) - 0.00018
            elif z_i < (shell_z_min + 0.0004):
                z_tgt = max(z_i, cz) + 0.00018
            else:
                z_tgt = 0.50 * z_i + 0.50 * cz
            core_3d = env["origin"] + cx * env["e1"] + cy * env["e2"] + z_tgt * env["u"]
            alpha = 0.55 if it >= 12 else 0.35
            verts_f[i] = verts_f[i] * (1.0 - alpha) + core_3d * alpha

    out.vertices = verts_f
    out.fix_normals()
    return out


def clamp_dentin_inside_crown(
    dentin: trimesh.Trimesh,
    ios_crown: trimesh.Trimesh,
    ios_up: np.ndarray,
    enamel_margin: float = 0.0007,
    env: dict[str, Any] | None = None,
) -> trimesh.Trimesh:
    """Clamp aligned dentin strictly inside the real IOS crown radially and below the occlusal ceiling."""
    m = dentin.copy()
    if len(m.vertices) == 0 or len(ios_crown.vertices) == 0:
        return m

    if env is None:
        env = _build_crown_envelope(ios_crown, ios_up)
    vx, vy, vz, vr, vbins = _to_cylindrical(env, m.vertices)
    rim_z = env["h_rim"][vbins]

    above = vz > (rim_z - 0.0010)
    if np.any(above):
        w = np.clip((vz[above] - (rim_z[above] - 0.0015)) / 0.0015, 0.0, 1.0)
        r_local = _query_local_crown_radius(env, vbins[above], vz[above])
        r_lim = np.maximum(r_local - enamel_margin, 0.0004)
        vr_a = vr[above]
        shrink = (vr_a > r_lim) & (vr_a > 1e-8)
        if np.any(shrink):
            new_r = vr_a[shrink] * (1.0 - w[shrink]) + r_lim[shrink] * w[shrink]
            scale = new_r / vr_a[shrink]
            vx_a = vx[above].copy()
            vy_a = vy[above].copy()
            vx_a[shrink] *= scale
            vy_a[shrink] *= scale
            vx[above] = vx_a
            vy[above] = vy_a

    m.vertices = (
        env["origin"][None, :]
        + vx[:, None] * env["e1"][None, :]
        + vy[:, None] * env["e2"][None, :]
        + vz[:, None] * env["u"][None, :]
    )
    m = _enforce_below_ios_surface(
        m,
        env,
        margin_z=enamel_margin,
        margin_r=enamel_margin,
        root_mode=False,
    )
    return m


@torch.no_grad()
def enforce_pulp_clearance_gpu(
    pulp: trimesh.Trimesh,
    ios_crown: trimesh.Trimesh,
    ios_pts_gpu: torch.Tensor,
    ios_up: np.ndarray,
    min_margin: float,
    device: torch.device,
    dentin: trimesh.Trimesh | None = None,
    env: dict[str, Any] | None = None,
) -> tuple[trimesh.Trimesh, float]:
    """Keep pulp chamber & canals safely inside both the IOS crown and dentin."""
    m = pulp.copy()
    if len(m.vertices) == 0 or len(ios_crown.vertices) == 0:
        return m, float("nan")

    if env is None:
        env = _build_crown_envelope(ios_crown, ios_up)
    pulp_margin_r = max(min_margin + 0.0004, 0.0010)
    pulp_margin_z = max(min_margin + 0.0005, 0.0011)

    vx, vy, vz, vr, vbins = _to_cylindrical(env, m.vertices)
    rim_z = env["h_rim"][vbins]
    above = vz > (rim_z - 0.0010)
    if np.any(above):
        r_local = _query_local_crown_radius(env, vbins[above], vz[above])
        r_lim = np.maximum(r_local - pulp_margin_r, 0.0002)
        vr_a = vr[above]
        shrink = (vr_a > r_lim) & (vr_a > 1e-8)
        if np.any(shrink):
            scale = r_lim[shrink] / vr_a[shrink]
            vx_a = vx[above].copy()
            vy_a = vy[above].copy()
            vx_a[shrink] *= scale
            vy_a[shrink] *= scale
            vx[above] = vx_a
            vy[above] = vy_a

        m.vertices = (
            env["origin"][None, :]
            + vx[:, None] * env["e1"][None, :]
            + vy[:, None] * env["e2"][None, :]
            + vz[:, None] * env["u"][None, :]
        )

    m = _enforce_below_ios_surface(
        m,
        env,
        margin_z=pulp_margin_z,
        margin_r=pulp_margin_r,
        root_mode=False,
    )

    ios_h = ios_crown.vertices @ ios_up
    cervical_h = float(np.percentile(ios_h, 10))
    in_crown = (m.vertices @ ios_up) >= cervical_h
    if not np.any(in_crown):
        return m, float("nan")

    p_gpu = torch.tensor(m.vertices[in_crown], device=device, dtype=torch.float32)
    min_d = float(torch.cdist(p_gpu, ios_pts_gpu).min().item())
    steps = 0
    while min_d < min_margin and steps < 4:
        c = _safe_centroid(m)
        m.vertices = (m.vertices - c) * 0.94 + c
        p_gpu = torch.tensor(m.vertices[in_crown], device=device, dtype=torch.float32)
        min_d = float(torch.cdist(p_gpu, ios_pts_gpu).min().item())
        steps += 1

    if dentin is not None and len(dentin.vertices) > 0 and len(dentin.faces) > 0:
        d_top = float((dentin.vertices @ env["u"]).max()) - 0.0003
        m_proj = m.vertices @ env["u"]
        if float(m_proj.max()) > d_top:
            m.vertices = m.vertices - np.maximum(m_proj - d_top, 0.0)[:, None] * env["u"][None, :]

        dn = _outward_face_normals(dentin)
        for _ in range(3):
            closest_d, _, tri_ids = _nearest_surface_points(dentin, m.vertices)
            signed_d = np.sum((m.vertices - closest_d) * dn[tri_ids], axis=1)
            if float(signed_d.max()) <= -0.00015:
                break
            c = _safe_centroid(dentin)
            m.vertices = (m.vertices - c) * 0.94 + c

    m = _enforce_below_ios_surface(
        m,
        env,
        margin_z=pulp_margin_z,
        margin_r=pulp_margin_r,
        root_mode=False,
    )
    if dentin is not None and len(dentin.vertices) > 0:
        d_top_final = float((dentin.vertices @ env["u"]).max()) - 0.0002
        m_proj_final = m.vertices @ env["u"]
        if float(m_proj_final.max()) > d_top_final:
            m.vertices = m.vertices - np.maximum(m_proj_final - d_top_final, 0.0)[:, None] * env["u"][None, :]

    return m, min_d


def _decimate_template_mesh(
    mesh: trimesh.Trimesh,
    ratio: float,
    min_faces: int,
) -> trimesh.Trimesh:
    """Quadric-decimate a template layer mesh to `ratio` of its faces (down to `min_faces`)."""
    if ratio >= 0.999 or len(mesh.faces) <= min_faces:
        return mesh
    target = max(min_faces, int(round(len(mesh.faces) * ratio)))
    if target >= len(mesh.faces):
        return mesh

    work = mesh.copy()
    work.merge_vertices()

    try:
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(np.asarray(work.vertices, dtype=np.float64), np.asarray(work.faces, dtype=np.int64))
        simplifier.simplify_mesh(target_count=target, aggressiveness=7, preserve_border=True)
        v_dec, f_dec, _ = simplifier.getMesh()
        if len(f_dec) > 0:
            out = trimesh.Trimesh(
                vertices=np.asarray(v_dec, dtype=np.float64),
                faces=np.asarray(f_dec, dtype=np.int64),
                process=True,
            )
            out.fix_normals()
            return out
    except Exception:
        pass

    try:
        import open3d as o3d

        o3d_m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(work.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(work.faces, dtype=np.int32)),
        )
        o3d_m.remove_duplicated_vertices()
        o3d_m.remove_duplicated_triangles()
        o3d_m = o3d_m.simplify_quadric_decimation(target_number_of_triangles=target)
        if len(o3d_m.triangles) > 0:
            out = trimesh.Trimesh(
                vertices=np.asarray(o3d_m.vertices, dtype=np.float64),
                faces=np.asarray(o3d_m.triangles, dtype=np.int64),
                process=True,
            )
            out.fix_normals()
            return out
    except Exception:
        pass

    return mesh


class ToothTemplateFuser:
    """Fuses segmented IOS crowns (`tooth_XX`) with 3-layer ToothFairy3 templates."""

    def __init__(
        self,
        template_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
        crown_slice_ratio: float = 0.42,
        min_wall_margin_m: float = 0.0006,
        enamel_margin_m: float = 0.0007,
        root_style: str = "root_only",
        decimation_ratio: float = 1.0,
        n_coarse: int = 512,
        n_fine: int = 1024,
        yaw_angles: int = 12,
    ) -> None:
        resolved = resolve_template_dir(template_dir)
        self.template_dir = resolved
        req_dev = str(device)
        self.device = torch.device(req_dev if torch.cuda.is_available() and "cuda" in req_dev else "cpu")
        self.crown_slice_ratio = crown_slice_ratio
        self.min_wall_margin_m = min_wall_margin_m
        self.enamel_margin_m = enamel_margin_m
        self.root_style = root_style
        self.decimation_ratio = float(np.clip(decimation_ratio, 0.10, 1.0))
        self.n_coarse = n_coarse
        self.n_fine = n_fine
        self.yaw_angles = yaw_angles

    def fuse_arch(
        self,
        scan_meshes: dict[str, trimesh.Trimesh],
        arch_type: str = "upper",
        input_in_meters: bool | None = None,
        patient_landmarks: dict[str, Any] | None = None,
    ) -> tuple[dict[str, trimesh.Trimesh], dict[str, Any]]:
        """Fuse segmented tooth meshes in `scan_meshes` with aligned ToothFairy3 layers."""
        t0 = time.perf_counter()
        if self.template_dir is None:
            logger.warning("[TemplateFusion] ToothFairy3 template directory not found; skipping fusion.")
            return dict(scan_meshes), {
                "applied": False,
                "reason": "template_dir_not_found",
                "matched_teeth": [],
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "per_tooth": {},
            }

        tooth_keys = [k for k, m in scan_meshes.items() if k.startswith("tooth_") and len(m.vertices) > 0 and len(m.faces) > 0]
        if not tooth_keys:
            return dict(scan_meshes), {
                "applied": False,
                "reason": "no_teeth_in_scan",
                "matched_teeth": [],
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "per_tooth": {},
            }

        max_tooth_ext = max(float(scan_meshes[k].extents.max()) for k in tooth_keys)
        if input_in_meters is None:
            in_meters = max_tooth_ext <= 0.5
        else:
            in_meters = bool(input_in_meters)

        work_meshes: dict[str, trimesh.Trimesh] = {}
        for k, m in scan_meshes.items():
            mc = m.copy()
            if not in_meters:
                mc.vertices = mc.vertices * 0.001
            work_meshes[k] = mc

        meta: dict[str, Any] = {}
        meta_path = self.template_dir / "templates_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning(f"[TemplateFusion] Failed reading templates_meta.json: {exc}")

        tmpl_landmarks: dict[str, dict[str, Any]] = meta.get("template_landmarks", {})
        cbct_centroids_m: dict[str, list[float]] = meta.get("cbct_centroids_m", {})

        # Normalize patient landmarks to meters matching work_meshes
        pat_lm_per_tooth_m: dict[str, dict[str, Any]] = {}
        if patient_landmarks and isinstance(patient_landmarks.get("per_tooth"), dict):
            lm_units = str(patient_landmarks.get("units", "meters" if in_meters else "mm")).lower()
            lm_scale = 1.0 if lm_units == "meters" else 0.001
            for k, entry in patient_landmarks["per_tooth"].items():
                conv: dict[str, Any] = {"fdi": entry.get("fdi")}
                for cls_name in ("Mesial", "Distal", "FacialPoint", "OuterPoint", "InnerPoint"):
                    if cls_name in entry:
                        conv[cls_name] = [float(v) * lm_scale for v in entry[cls_name]]
                if "Cusp" in entry:
                    conv["Cusp"] = [[float(v) * lm_scale for v in c] for c in entry["Cusp"]]
                pat_lm_per_tooth_m[k] = conv

        ios_up = detect_ios_occlusal_axis(work_meshes)
        tpl_up = detect_template_crown_axis(self.template_dir, arch_type=arch_type)
        R_up = rotation_between_vectors(tpl_up, ios_up)
        R_arch = compute_arch_kabsch_init(
            work_meshes, cbct_centroids_m, tpl_up=tpl_up, ios_up=ios_up, arch_type=arch_type
        )

        names: list[str] = []
        ios_list: list[trimesh.Trimesh] = []
        tpl_outer_list: list[trimesh.Trimesh] = []
        tpl_dentin_list: list[trimesh.Trimesh | None] = []
        tpl_pulp_list: list[trimesh.Trimesh] = []
        T_pre_list: list[np.ndarray] = []
        R_init_units: list[np.ndarray] = []
        init_scales: list[float] = []
        pivots: list[np.ndarray] = []
        src_fine_np: list[np.ndarray] = []
        tgt_fine_np: list[np.ndarray] = []
        align_methods: list[str] = []
        matched_lm_counts: list[int] = []

        for name in sorted(tooth_keys):
            ios_mesh = work_meshes[name]
            if not _is_valid_ios_crown(ios_mesh, ios_up):
                logger.info(f"[TemplateFusion] Skipping {name}: insufficient crown geometry for template fusion.")
                continue
            op = self.template_dir / f"{name}_outer.stl"
            dp = self.template_dir / f"{name}_dentin.stl"
            pp = self.template_dir / f"{name}_pulp.stl"
            if not (op.exists() and pp.exists()):
                continue

            tpl_outer = trimesh.load(str(op), force="mesh", process=True)
            tpl_dentin = trimesh.load(str(dp), force="mesh", process=True) if dp.exists() else None
            tpl_pulp = trimesh.load(str(pp), force="mesh", process=True)

            if self.decimation_ratio < 0.999:
                tpl_outer = _decimate_template_mesh(tpl_outer, self.decimation_ratio, min_faces=600)
                if tpl_dentin is not None:
                    tpl_dentin = _decimate_template_mesh(tpl_dentin, self.decimation_ratio, min_faces=600)
                tpl_pulp = _decimate_template_mesh(tpl_pulp, self.decimation_ratio, min_faces=300)

            proj = tpl_outer.vertices @ tpl_up
            cutoff = float(proj.max() - self.crown_slice_ratio * (proj.max() - proj.min()))
            fc = tpl_outer.vertices[tpl_outer.faces].mean(axis=1)
            tpl_crown = fast_submesh(tpl_outer, (fc @ tpl_up) >= cutoff) or tpl_outer

            lm_res = None
            if name in tmpl_landmarks and name in pat_lm_per_tooth_m:
                lm_res = compute_landmark_kabsch_transform(
                    tmpl_landmarks[name],
                    pat_lm_per_tooth_m[name],
                    tpl_up=tpl_up,
                    ios_up=ios_up,
                    R_arch=R_arch,
                )

            if lm_res is not None:
                R_init, t_lm, init_s, n_lm_pairs = lm_res
                T_pre = np.eye(4, dtype=np.float64)
                T_pre[:3, :3] = R_init * init_s
                T_pre[:3, 3] = t_lm
                align_method = "landmarks_6dof"
            else:
                n_lm_pairs = 0
                if R_arch is not None:
                    R_init = R_arch
                    align_method = "arch_kabsch_6dof"
                else:
                    R_init = R_up
                    align_method = "yaw_search_fallback"
                init_s = float(np.clip(
                    np.linalg.norm(ios_mesh.extents) / max(float(np.linalg.norm(tpl_crown.extents)), 1e-8),
                    0.80,
                    1.25,
                ))
                pts_rot = (tpl_crown.vertices @ R_init.T) * init_s
                delta = ios_mesh.vertices.mean(axis=0) - pts_rot.mean(axis=0)
                delta_h = delta - np.dot(delta, ios_up) * ios_up
                t_pre = delta_h + (
                    float(np.percentile(ios_mesh.vertices @ ios_up, 98))
                    - float(np.percentile(pts_rot @ ios_up, 98))
                ) * ios_up
                T_pre = np.eye(4, dtype=np.float64)
                T_pre[:3, :3] = R_init * init_s
                T_pre[:3, 3] = t_pre

            s_pts, _ = trimesh.sample.sample_surface(tpl_crown, self.n_fine)
            s_pts = (s_pts @ T_pre[:3, :3].T) + T_pre[:3, 3]
            t_pts, _ = trimesh.sample.sample_surface(ios_mesh, self.n_fine)

            names.append(name)
            ios_list.append(ios_mesh)
            tpl_outer_list.append(tpl_outer)
            tpl_dentin_list.append(tpl_dentin)
            tpl_pulp_list.append(tpl_pulp)
            T_pre_list.append(T_pre)
            R_init_units.append(R_init)
            init_scales.append(init_s)
            pivots.append(np.asarray(ios_mesh.centroid, dtype=np.float64))
            src_fine_np.append(s_pts)
            tgt_fine_np.append(t_pts)
            align_methods.append(align_method)
            matched_lm_counts.append(n_lm_pairs)

        if not names:
            return dict(scan_meshes), {
                "applied": False,
                "reason": "no_matching_templates",
                "matched_teeth": [],
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "per_tooth": {},
            }

        T_count = len(names)
        src_fine = torch.tensor(np.stack(src_fine_np), device=self.device, dtype=torch.float32)
        tgt_fine = torch.tensor(np.stack(tgt_fine_np), device=self.device, dtype=torch.float32)
        pivots_t = torch.tensor(np.stack(pivots), device=self.device, dtype=torch.float32)
        ios_up_t = torch.tensor(ios_up, device=self.device, dtype=torch.float32)

        R_rig_all = torch.eye(3, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(T_count, 1, 1)
        t_rig_all = torch.zeros((T_count, 3), device=self.device, dtype=torch.float32)
        s_rig_all = torch.ones(T_count, device=self.device, dtype=torch.float32)
        fit_rig_all = torch.zeros(T_count, device=self.device, dtype=torch.float32)
        rmse_rig_all = torch.zeros(T_count, device=self.device, dtype=torch.float32)

        R_scl_all = R_rig_all.clone()
        t_scl_all = t_rig_all.clone()
        s_scl_all = s_rig_all.clone()
        fit_scl_all = fit_rig_all.clone()
        rmse_scl_all = rmse_rig_all.clone()

        # Group 1: Landmark / Arch 6-DoF Kabsch initialized teeth -> bounded 6-DoF ICP
        idx_6dof = [i for i, m in enumerate(align_methods) if m != "yaw_search_fallback"]
        if idx_6dof:
            idx_t = torch.tensor(idx_6dof, device=self.device, dtype=torch.long)
            B6 = len(idx_6dof)
            eye6 = torch.eye(3, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(B6, 1, 1)
            zeros6 = torch.zeros((B6, 3), device=self.device, dtype=torch.float32)
            ones6 = torch.ones(B6, device=self.device, dtype=torch.float32)

            tooth_ups_np = np.stack([R_init_units[i] @ tpl_up for i in idx_6dof], axis=0)
            tooth_ups_t = torch.tensor(tooth_ups_np, device=self.device, dtype=torch.float32)

            # Tighter bounds when 3DTeethLand landmarks initialized the exact pose
            max_tilt_deg = 12.0 if any(align_methods[i] == "landmarks_6dof" for i in idx_6dof) else 15.0
            max_yaw_deg = 18.0 if any(align_methods[i] == "landmarks_6dof" for i in idx_6dof) else 25.0
            n_c = min(self.n_coarse, self.n_fine)

            R_c6, t_c6, s_c6, _, _ = batched_icp_6dof_bounded_gpu(
                src_fine[idx_t, :n_c, :],
                tgt_fine[idx_t, :n_c, :],
                eye6,
                zeros6,
                ones6,
                tooth_ups_t,
                max_dist=0.0032,
                iters=20,
                with_scaling=False,
                max_tilt_rad=float(np.deg2rad(max_tilt_deg)),
                max_yaw_rad=float(np.deg2rad(max_yaw_deg)),
                R_anchor=eye6,
            )
            R_r6, t_r6, s_r6, fit_r6, rmse_r6 = batched_icp_6dof_bounded_gpu(
                src_fine[idx_t],
                tgt_fine[idx_t],
                R_c6,
                t_c6,
                s_c6,
                tooth_ups_t,
                max_dist=0.0020,
                iters=25,
                with_scaling=False,
                max_tilt_rad=float(np.deg2rad(max_tilt_deg)),
                max_yaw_rad=float(np.deg2rad(max_yaw_deg)),
                R_anchor=eye6,
            )
            R_s6, t_s6, s_s6, fit_s6, rmse_s6 = batched_icp_6dof_bounded_gpu(
                src_fine[idx_t],
                tgt_fine[idx_t],
                R_r6,
                t_r6,
                s_r6,
                tooth_ups_t,
                max_dist=0.0018,
                iters=25,
                with_scaling=True,
                max_tilt_rad=float(np.deg2rad(max_tilt_deg)),
                max_yaw_rad=float(np.deg2rad(max_yaw_deg)),
                R_anchor=eye6,
            )

            R_rig_all[idx_t], t_rig_all[idx_t], s_rig_all[idx_t] = R_r6, t_r6, s_r6
            fit_rig_all[idx_t], rmse_rig_all[idx_t] = fit_r6, rmse_r6
            R_scl_all[idx_t], t_scl_all[idx_t], s_scl_all[idx_t] = R_s6, t_s6, s_s6
            fit_scl_all[idx_t], rmse_scl_all[idx_t] = fit_s6, rmse_s6

        # Group 2: Legacy yaw-search fallback only if <3 teeth matched CBCT centroids or landmarks
        idx_yaw = [i for i, m in enumerate(align_methods) if m == "yaw_search_fallback"]
        if idx_yaw:
            idx_t = torch.tensor(idx_yaw, device=self.device, dtype=torch.long)
            By = len(idx_yaw)
            K = self.yaw_angles
            angles = torch.linspace(0, 2 * np.pi * (1 - 1 / K), K, device=self.device)
            ux, uy, uz = ios_up_t[0], ios_up_t[1], ios_up_t[2]
            K_skew = torch.tensor([[0, -uz, uy], [uz, 0, -ux], [-uy, ux, 0]], device=self.device, dtype=torch.float32)
            eye = torch.eye(3, device=self.device, dtype=torch.float32)
            R_yaws = (
                eye[None]
                + torch.sin(angles)[:, None, None] * K_skew[None]
                + (1 - torch.cos(angles))[:, None, None] * (K_skew @ K_skew)[None]
            )

            R_init_c = R_yaws.unsqueeze(0).expand(By, -1, -1, -1).reshape(By * K, 3, 3)
            piv_exp = pivots_t[idx_t].unsqueeze(1).expand(-1, K, -1).reshape(By * K, 3)
            t_init_c = piv_exp - torch.bmm(R_init_c, piv_exp.unsqueeze(-1)).squeeze(-1)
            s_init_c = torch.ones(By * K, device=self.device, dtype=torch.float32)

            n_c = min(self.n_coarse, self.n_fine)
            src_y = src_fine[idx_t]
            tgt_y = tgt_fine[idx_t]
            src_c = src_y[:, :n_c, :].unsqueeze(1).expand(-1, K, -1, -1).reshape(By * K, n_c, 3)
            tgt_c = tgt_y[:, :n_c, :].unsqueeze(1).expand(-1, K, -1, -1).reshape(By * K, n_c, 3)

            R_c, t_c, s_c, fit_c, rmse_c = batched_icp_gpu(
                src_c, tgt_c, R_init_c, t_init_c, s_init_c, ios_up_t,
                max_dist=0.0032, iters=22, with_scaling=False,
            )
            score_c = fit_c - 180.0 * rmse_c
            best_k = score_c.view(By, K).argmax(dim=1)
            best_idx = torch.arange(By, device=self.device) * K + best_k

            R_ry, t_ry, s_ry, fit_ry, rmse_ry = batched_icp_gpu(
                src_y, tgt_y, R_c[best_idx], t_c[best_idx], s_c[best_idx], ios_up_t,
                max_dist=0.0020, iters=25, with_scaling=False,
            )
            R_sy, t_sy, s_sy, fit_sy, rmse_sy = batched_icp_gpu(
                src_y, tgt_y, R_ry, t_ry, s_ry, ios_up_t,
                max_dist=0.0018, iters=25, with_scaling=True,
            )

            R_rig_all[idx_t], t_rig_all[idx_t], s_rig_all[idx_t] = R_ry, t_ry, s_ry
            fit_rig_all[idx_t], rmse_rig_all[idx_t] = fit_ry, rmse_ry
            R_scl_all[idx_t], t_scl_all[idx_t], s_scl_all[idx_t] = R_sy, t_sy, s_sy
            fit_scl_all[idx_t], rmse_scl_all[idx_t] = fit_sy, rmse_sy

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        R_rig_np, t_rig_np = R_rig_all.cpu().numpy(), t_rig_all.cpu().numpy()
        R_scl_np, t_scl_np, s_scl_np = R_scl_all.cpu().numpy(), t_scl_all.cpu().numpy(), s_scl_all.cpu().numpy()
        fit_rig_np, rmse_rig_np = fit_rig_all.cpu().numpy(), rmse_rig_all.cpu().numpy()
        fit_scl_np, rmse_scl_np = fit_scl_all.cpu().numpy(), rmse_scl_all.cpu().numpy()

        output_meshes: dict[str, trimesh.Trimesh] = {
            k: v for k, v in work_meshes.items() if k not in names
        }
        per_tooth: dict[str, dict[str, Any]] = {}

        for idx, name in enumerate(names):
            init_s = init_scales[idx]
            fs = float(s_scl_np[idx])
            scale_ok = (0.82 <= fs <= 1.22) and (0.75 <= init_s * fs <= 1.30)

            T_delta = np.eye(4, dtype=np.float64)
            if scale_ok:
                T_delta[:3, :3] = R_scl_np[idx] * fs
                T_delta[:3, 3] = t_scl_np[idx]
                fit = float(fit_scl_np[idx])
                rmse = float(rmse_scl_np[idx])
                total_scale = init_s * fs
                mode_tag = "scaled"
            else:
                T_delta[:3, :3] = R_rig_np[idx]
                T_delta[:3, 3] = t_rig_np[idx]
                fit = float(fit_rig_np[idx])
                rmse = float(rmse_rig_np[idx])
                total_scale = init_s
                mode_tag = "rigid"

            T_total = T_delta @ T_pre_list[idx]
            ios_mesh = ios_list[idx]
            if fit < 0.25:
                logger.warning(f"[TemplateFusion] Low ICP fitness ({fit:.3f}) for {name}; keeping original surface only.")
                output_meshes[name] = ios_mesh
                per_tooth[name] = {
                    "mode": "skipped_low_fit",
                    "align_method": align_methods[idx],
                    "matched_landmarks": int(matched_lm_counts[idx]),
                    "scale": round(total_scale, 3),
                    "fitness": round(fit, 4),
                    "rmse_mm": round(rmse * 1000.0, 3),
                    "pulp_clearance_mm": None,
                    "outer_faces": int(len(ios_mesh.faces)),
                    "dentin_faces": 0,
                    "pulp_faces": 0,
                }
                continue

            tpl_outer = tpl_outer_list[idx].copy()
            tpl_dentin = tpl_dentin_list[idx].copy() if tpl_dentin_list[idx] is not None else None
            tpl_pulp = tpl_pulp_list[idx].copy()

            tooth_up = T_total[:3, :3] @ tpl_up
            tu_norm = float(np.linalg.norm(tooth_up))
            if tu_norm > 1e-12:
                tooth_up = tooth_up / tu_norm
            tilt_deg = round(float(np.degrees(np.arccos(np.clip(float(np.dot(tooth_up, ios_up)), -1.0, 1.0)))), 1)
            if float(np.dot(tooth_up, ios_up)) < 0.70:
                tooth_up = ios_up

            tpl_outer.apply_transform(T_total)
            ios_top = float(np.percentile(ios_mesh.vertices @ tooth_up, 99))
            tpl_top = float(np.percentile(tpl_outer.vertices @ tooth_up, 99))
            if tpl_top > ios_top:
                v_shift = (tpl_top - ios_top) * tooth_up
                T_total[:3, 3] = T_total[:3, 3] - v_shift
                tpl_outer.vertices = tpl_outer.vertices - v_shift[None, :]

            env = _build_crown_envelope(ios_mesh, tooth_up)

            if self.root_style == "replace_crown":
                fused_outer = tpl_outer
                shell_fn = _outward_face_normals(fused_outer)
            elif self.root_style == "root_only":
                ext_root = build_lower_root_fast(tpl_outer, ios_mesh, tooth_up, style="root_only", env=env)
                if ext_root is not None:
                    fused_outer = trimesh.util.concatenate([ios_mesh, ext_root])
                    shell_fn = np.vstack([_outward_face_normals(ios_mesh), _outward_face_normals(ext_root)])
                else:
                    fused_outer = ios_mesh.copy()
                    shell_fn = _outward_face_normals(fused_outer)
            else:
                ext_root = build_lower_root_fast(tpl_outer, ios_mesh, tooth_up, self.root_style, env=env)
                fc = ext_root.vertices[ext_root.faces].mean(axis=1)
                closest, d_to_ios, tri_ids = _nearest_surface_points(ios_mesh, fc)
                fn = _outward_face_normals(ios_mesh)
                ios_h = ios_mesh.vertices @ tooth_up
                fc_h = fc @ tooth_up
                gumline_h = float(np.percentile(ios_h, 8))
                crown_top_h = float(np.percentile(ios_h, 98)) - 0.0002
                signed_d = np.sum((fc - closest) * fn[tri_ids], axis=1)
                below_gum = fc_h < gumline_h
                inside_core = (signed_d < -0.0002) & (fc_h <= crown_top_h) & (d_to_ios > 0.0004)
                keep = below_gum | inside_core
                ext_only = fast_submesh(ext_root, keep) or ext_root
                fused_outer = trimesh.util.concatenate([ios_mesh, ext_only])
                shell_fn = np.vstack([fn, _outward_face_normals(ext_only)])

            if tpl_dentin is not None:
                tpl_dentin.apply_transform(T_total)
                tpl_dentin = clamp_dentin_inside_crown(
                    tpl_dentin, ios_mesh, tooth_up, enamel_margin=self.enamel_margin_m, env=env
                )
                tpl_dentin = _enforce_inside_3d_shell(
                    tpl_dentin,
                    fused_outer,
                    shell_fn,
                    env,
                    crown_margin=self.enamel_margin_m,
                    root_margin=0.00035,
                    enforce_ios_cap=True,
                )

            tpl_pulp.apply_transform(T_total)
            tpl_pulp, min_d = enforce_pulp_clearance_gpu(
                tpl_pulp,
                ios_mesh,
                tgt_fine[idx],
                tooth_up,
                min_margin=self.min_wall_margin_m,
                device=self.device,
                dentin=tpl_dentin,
                env=env,
            )
            tpl_pulp = _enforce_inside_3d_shell(
                tpl_pulp,
                fused_outer,
                shell_fn,
                env,
                crown_margin=max(self.min_wall_margin_m + 0.0004, 0.0010),
                root_margin=0.00050,
                enforce_ios_cap=True,
            )
            if tpl_dentin is not None and len(tpl_dentin.faces) > 0:
                dentin_fn = _outward_face_normals(tpl_dentin)
                tpl_pulp = _enforce_inside_3d_shell(
                    tpl_pulp,
                    tpl_dentin,
                    dentin_fn,
                    env,
                    crown_margin=0.00020,
                    root_margin=0.00020,
                    enforce_ios_cap=False,
                )
                # Dual-shell guard: keep pulp inside BOTH fused_outer and dentin
                dvx, dvy, dvz, _, _ = _to_cylindrical(env, tpl_dentin.vertices)
                pv_f = np.asarray(tpl_pulp.vertices, dtype=np.float64).copy()
                for it_j in range(28):
                    cp_o, _, tri_o = _nearest_surface_points(fused_outer, pv_f)
                    sd_o = np.sum((pv_f - cp_o) * shell_fn[tri_o], axis=1)
                    cp_d2, _, tri_d2 = _nearest_surface_points(tpl_dentin, pv_f)
                    sd_d2 = np.sum((pv_f - cp_d2) * dentin_fn[tri_d2], axis=1)
                    viol_o = sd_o > -0.00003
                    viol_d2 = sd_d2 > -0.00002
                    if not (np.any(viol_o) or np.any(viol_d2)):
                        break
                    if it_j >= 16:
                        bad = viol_o | viol_d2
                        valid = (sd_o < -0.00005) & (sd_d2 < -0.00005)
                        if np.any(valid):
                            _, nn_idx = cKDTree(pv_f[valid]).query(pv_f[bad])
                            blend = 1.0 if it_j == 27 else 0.60
                            pv_f[bad] = (1.0 - blend) * pv_f[bad] + blend * pv_f[valid][nn_idx]
                        else:
                            pv_f[bad] = cp_d2[bad] - dentin_fn[tri_d2[bad]] * 0.00020
                        continue

                    if np.any(viol_o):
                        pv_f[viol_o] = cp_o[viol_o] - shell_fn[tri_o[viol_o]] * 0.00025
                    only_d = viol_d2 & ~viol_o
                    if np.any(only_d):
                        if it_j < 6:
                            pv_f[only_d] = cp_d2[only_d] - dentin_fn[tri_d2[only_d]] * 0.00025
                        else:
                            pvx, pvy, pvz, _, _ = _to_cylindrical(env, pv_f[only_d])
                            for k_i, v_idx in enumerate(np.nonzero(only_d)[0]):
                                z_i = pvz[k_i]
                                in_z = np.abs(dvz - z_i) <= 0.0018
                                if np.any(in_z):
                                    dxy = np.hypot(dvx[in_z] - pvx[k_i], dvy[in_z] - pvy[k_i])
                                    local_ring = dxy <= 0.0040
                                    if np.sum(local_ring) >= 6:
                                        sub_idx = np.nonzero(in_z)[0][local_ring]
                                    else:
                                        sub_idx = np.nonzero(in_z)[0][np.argsort(dxy)[:min(16, len(dxy))]]
                                    cx = float(np.mean(dvx[sub_idx]))
                                    cy = float(np.mean(dvy[sub_idx]))
                                    cz = float(np.mean(dvz[sub_idx]))
                                    z_t = 0.45 * z_i + 0.55 * cz
                                    core_3d = env["origin"] + cx * env["e1"] + cy * env["e2"] + z_t * env["u"]
                                    pv_f[v_idx] = (1.0 - 0.45) * pv_f[v_idx] + 0.45 * core_3d
                                else:
                                    pv_f[v_idx] = cp_d2[v_idx] - dentin_fn[tri_d2[v_idx]] * 0.00020
                tpl_pulp.vertices = pv_f
                tpl_pulp.fix_normals()

            output_meshes[name] = fused_outer
            if tpl_dentin is not None:
                output_meshes[f"{name}_dentin"] = tpl_dentin
            output_meshes[f"{name}_pulp"] = tpl_pulp

            per_tooth[name] = {
                "mode": mode_tag,
                "align_method": align_methods[idx],
                "matched_landmarks": int(matched_lm_counts[idx]),
                "tilt_deg": tilt_deg,
                "scale": round(total_scale, 3),
                "fitness": round(fit, 4),
                "rmse_mm": round(rmse * 1000.0, 3),
                "pulp_clearance_mm": None if np.isnan(min_d) else round(min_d * 1000.0, 3),
                "outer_faces": int(len(fused_outer.faces)),
                "dentin_faces": int(len(tpl_dentin.faces)) if tpl_dentin is not None else 0,
                "pulp_faces": int(len(tpl_pulp.faces)),
            }

        if not in_meters:
            for m in output_meshes.values():
                m.vertices = m.vertices * 1000.0

        elapsed_s = time.perf_counter() - t0
        matched = [k for k in names if per_tooth[k]["mode"] != "skipped_low_fit"]
        align_counts: dict[str, int] = {}
        for k in names:
            am = per_tooth[k].get("align_method", "unknown")
            align_counts[am] = align_counts.get(am, 0) + 1
        summary = {
            "applied": bool(matched),
            "device": str(self.device),
            "template_dir": str(self.template_dir),
            "arch_type": arch_type,
            "template_detail_pct": int(round(self.decimation_ratio * 100)),
            "landmarks_used": bool(pat_lm_per_tooth_m),
            "align_method_counts": align_counts,
            "matched_teeth": matched,
            "elapsed_seconds": round(elapsed_s, 3),
            "per_tooth": per_tooth,
        }
        return output_meshes, summary


def build_xray_plotly_figure(
    parts: list[dict[str, Any]],
    caries_teeth: set[int] | list[int] | None = None,
    title: str | None = None,
    patient_landmarks: dict[str, Any] | None = None,
) -> Any:
    """Create an interactive translucent Plotly 3D figure showing gingiva, enamel+roots, dentin, pulp, and landmarks."""
    import plotly.graph_objects as go

    from dinodental.surface3d.landmarks import LANDMARK_COLORS_HEX

    caries_set = {int(x) for x in caries_teeth} if caries_teeth is not None else None
    traces: list[Any] = []
    shown_groups: set[str] = set()

    for part in parts:
        name = str(part["name"])
        verts = np.asarray(part["vertices"], dtype=np.float64)
        faces = np.asarray(part["faces"], dtype=np.int64)
        if len(verts) == 0 or len(faces) == 0:
            continue

        if name == "gum_00":
            color, opacity, group = "#FF7AA2", 0.22, "Gingiva"
        elif name.endswith("_pulp"):
            color, opacity, group = "#FF3B30", 1.00, "Pulp Cavity & Canals"
        elif name.endswith("_dentin"):
            color, opacity, group = "#EECE82", 0.45, "Inner Dentin"
        else:
            group = "Outer Enamel & Roots"
            if caries_set is not None and name.startswith("tooth_"):
                try:
                    fdi = int(name.split("_")[1])
                    color = "#FF4B4B" if fdi in caries_set else "#2ECC71"
                except (IndexError, ValueError):
                    color = "#00E5FF"
            else:
                color = "#00E5FF"
            opacity = 0.26

        show_legend = group not in shown_groups
        shown_groups.add(group)

        traces.append(
            go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                name=name,
                legendgroup=group,
                legendgrouptitle_text=group if show_legend else None,
                showlegend=show_legend,
                color=color,
                opacity=opacity,
                flatshading=False,
                lighting=dict(ambient=0.6, diffuse=0.8, specular=0.3),
                hoverinfo="name",
            )
        )

    if patient_landmarks and isinstance(patient_landmarks.get("objects"), list):
        by_class: dict[str, list[dict[str, Any]]] = {}
        for obj in patient_landmarks["objects"]:
            cls_name = str(obj.get("class", ""))
            if cls_name:
                by_class.setdefault(cls_name, []).append(obj)

        # Match marker scale if parts are in mm instead of meters
        max_part_span = max(
            (float(np.ptp(np.asarray(p["vertices"]), axis=0).max()) for p in parts if len(p.get("vertices", [])) > 0),
            default=0.1,
        )
        lm_units = str(patient_landmarks.get("units", "meters")).lower()
        coord_scale = 1.0
        if lm_units == "meters" and max_part_span > 1.0:
            coord_scale = 1000.0
        elif lm_units != "meters" and max_part_span <= 0.5:
            coord_scale = 0.001

        for idx_c, (cls_name, objs) in enumerate(by_class.items()):
            coords = np.asarray([o["coord"] for o in objs], dtype=np.float64) * coord_scale
            labels = [f"{o.get('tooth', '')} — {cls_name}" for o in objs]
            traces.append(
                go.Scatter3d(
                    x=coords[:, 0],
                    y=coords[:, 1],
                    z=coords[:, 2],
                    mode="markers",
                    name=cls_name,
                    text=labels,
                    hoverinfo="text",
                    legendgroup="Landmarks",
                    legendgrouptitle_text="3D Landmarks" if idx_c == 0 else None,
                    showlegend=True,
                    marker=dict(
                        size=5,
                        color=LANDMARK_COLORS_HEX.get(cls_name, "#FFFFFF"),
                        line=dict(width=1, color="#0B0F17"),
                    ),
                )
            )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title or "Translucent X-Ray Anatomy: Gingiva | Outer Enamel+Roots | Golden Dentin | Pulp Canals",
        height=650,
        paper_bgcolor="#12161F",
        font=dict(color="#F1F5F9"),
        legend=dict(
            bgcolor="rgba(18, 22, 31, 0.85)",
            bordercolor="#334155",
            borderwidth=1,
            itemsizing="constant",
        ),
        scene=dict(
            aspectmode="data",
            bgcolor="#12161F",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
        ),
        margin=dict(l=0, r=0, t=42, b=0),
    )
    return fig

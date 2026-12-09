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


def _compute_template_anatomical_frame(
    tpl_outer: trimesh.Trimesh,
    tooth_name: str,
    cbct_centroids_m: dict[str, list[float]] | None,
    arch_crown_axis: np.ndarray,
    crown_slice_ratio: float = 0.45,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any] | None]:
    """Extract a template's true crown-to-root axis `u_tpl`, orthonormal frame `F_tpl`, and crown landmarks."""
    u_arch = np.asarray(arch_crown_axis, dtype=np.float64)
    u_arch = u_arch / max(float(np.linalg.norm(u_arch)), 1e-12)
    v = np.asarray(tpl_outer.vertices, dtype=np.float64)
    if len(v) < 20:
        return u_arch, None, None

    u_tpl = u_arch.copy()
    for _ in range(6):
        h = v @ u_tpl
        if float(h.max() - h.min()) < 1e-4:
            break
        top = v[h >= np.percentile(h, 72)].mean(axis=0)
        bot = v[h <= np.percentile(h, 28)].mean(axis=0)
        diff = top - bot
        nrm = float(np.linalg.norm(diff))
        if nrm > 1e-4:
            u_cand = diff / nrm
            if float(np.dot(u_cand, u_arch)) > 0.2:
                u_tpl = u_cand

    if not cbct_centroids_m or tooth_name not in cbct_centroids_m:
        return u_tpl, None, None

    try:
        fdi = int(tooth_name.split("_")[1])
    except (IndexError, ValueError):
        return u_tpl, None, None
    q, t = fdi // 10, fdi % 10
    jaw_prefixes = ("tooth_1", "tooth_2") if fdi < 30 else ("tooth_3", "tooth_4")
    jaw_pts = [
        np.asarray(val, dtype=np.float64)
        for k, val in cbct_centroids_m.items()
        if k.startswith(jaw_prefixes)
    ]
    if len(jaw_pts) < 3:
        return u_tpl, None, None
    arch_center = np.mean(np.stack(jaw_pts, axis=0), axis=0)
    c_me = np.asarray(cbct_centroids_m[tooth_name], dtype=np.float64)

    c_prev = cbct_centroids_m.get(f"tooth_{q}{t - 1}")
    c_next = cbct_centroids_m.get(f"tooth_{q}{t + 1}")
    if c_prev is not None and c_next is not None:
        md_raw = np.asarray(c_next, dtype=np.float64) - np.asarray(c_prev, dtype=np.float64)
    elif c_next is not None:
        md_raw = np.asarray(c_next, dtype=np.float64) - c_me
    elif c_prev is not None:
        md_raw = c_me - np.asarray(c_prev, dtype=np.float64)
    else:
        return u_tpl, None, None

    md = md_raw - np.dot(md_raw, u_tpl) * u_tpl
    md_nrm = float(np.linalg.norm(md))
    if md_nrm < 1e-6:
        return u_tpl, None, None
    md_tpl = md / md_nrm

    bl = np.cross(u_tpl, md_tpl)
    if float(np.dot(bl, c_me - arch_center)) < 0.0:
        bl = -bl
    bl_nrm = float(np.linalg.norm(bl))
    if bl_nrm < 1e-6:
        return u_tpl, None, None
    bl_tpl = bl / bl_nrm
    F_tpl = np.column_stack([md_tpl, bl_tpl, u_tpl])

    # Extract clean geometric crown landmarks on the true crown slice along u_tpl
    h = v @ u_tpl
    h_max = float(h.max())
    h_min = float(h.min())
    crown = v[h >= (h_max - float(crown_slice_ratio) * (h_max - h_min))]
    if len(crown) < 30:
        crown = v

    ch = crown @ u_tpl
    ch0, ch1 = float(ch.min()), float(ch.max())
    ch_n = (ch - ch0) / max(ch1 - ch0, 1e-8)
    cmd = crown @ md_tpl
    cbl = crown @ bl_tpl

    def _pick(band_mask: np.ndarray, score: np.ndarray) -> list[float]:
        pts_sub = crown[band_mask] if np.any(band_mask) else crown
        sc_sub = score[band_mask] if np.any(band_mask) else score
        k = max(1, min(15, len(pts_sub) // 20))
        top_idx = np.argpartition(sc_sub, -k)[-k:]
        return [float(x) for x in pts_sub[top_idx].mean(axis=0)]

    occ_mask = ch_n >= 0.88
    occ_pts = crown[occ_mask] if np.any(occ_mask) else crown[np.argmax(ch_n)][None, :]
    L_tpl: dict[str, Any] = {
        "fdi": fdi,
        "Mesial": _pick((ch_n >= 0.55) & (ch_n <= 0.88), -cmd),
        "Distal": _pick((ch_n >= 0.55) & (ch_n <= 0.88), cmd),
        "FacialPoint": _pick((ch_n >= 0.35) & (ch_n <= 0.65), cbl),
        "OuterPoint": _pick((ch_n >= 0.05) & (ch_n <= 0.25), cbl),
        "InnerPoint": _pick((ch_n >= 0.05) & (ch_n <= 0.25), -cbl),
        "Cusp": [[float(x) for x in occ_pts.mean(axis=0)]],
    }
    return u_tpl, F_tpl, L_tpl


def _clamp_axis_tilt(u_cand: np.ndarray, u_ref: np.ndarray, max_tilt_deg: float) -> np.ndarray:
    """Clamp unit vector `u_cand` to lie within `max_tilt_deg` of `u_ref`, preserving azimuth."""
    u = np.asarray(u_cand, dtype=np.float64)
    r = np.asarray(u_ref, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    r = r / max(float(np.linalg.norm(r)), 1e-12)
    min_cos = float(np.cos(np.deg2rad(max_tilt_deg)))
    dot = float(np.dot(u, r))
    if dot >= min_cos:
        return u
    perp = u - dot * r
    p_nrm = float(np.linalg.norm(perp))
    if p_nrm < 1e-8:
        return r
    return min_cos * r + float(np.sin(np.deg2rad(max_tilt_deg))) * (perp / p_nrm)


def _build_patient_landmark_frame(
    pat_lm: dict[str, Any],
    ios_mesh: trimesh.Trimesh,
    ios_up: np.ndarray,
    arch_center: np.ndarray | None,
    det_target: float = 1.0,
    max_tilt_deg: float = 28.0,
) -> np.ndarray | None:
    """Build patient tooth orthonormal frame `[md_pat, bl_pat, u_pat]` from detected landmarks."""
    u_ref = np.asarray(ios_up, dtype=np.float64)
    u_ref = u_ref / max(float(np.linalg.norm(u_ref)), 1e-12)
    crown_c = np.asarray(ios_mesh.vertices.mean(axis=0), dtype=np.float64) if len(ios_mesh.vertices) > 0 else np.zeros(3)
    outward_hint = (crown_c - arch_center) if arch_center is not None else np.zeros(3)

    md_raw = None
    if "Mesial" in pat_lm and "Distal" in pat_lm:
        md_raw = np.asarray(pat_lm["Distal"], dtype=np.float64) - np.asarray(pat_lm["Mesial"], dtype=np.float64)
        if float(np.linalg.norm(md_raw)) < 1e-4:
            md_raw = None

    bl_raw = None
    if "OuterPoint" in pat_lm and "InnerPoint" in pat_lm:
        bl_raw = np.asarray(pat_lm["OuterPoint"], dtype=np.float64) - np.asarray(pat_lm["InnerPoint"], dtype=np.float64)
    elif "FacialPoint" in pat_lm and "InnerPoint" in pat_lm:
        bl_raw = np.asarray(pat_lm["FacialPoint"], dtype=np.float64) - np.asarray(pat_lm["InnerPoint"], dtype=np.float64)
    elif "FacialPoint" in pat_lm:
        bl_raw = np.asarray(pat_lm["FacialPoint"], dtype=np.float64) - crown_c
    elif "OuterPoint" in pat_lm:
        bl_raw = np.asarray(pat_lm["OuterPoint"], dtype=np.float64) - crown_c
    if bl_raw is not None:
        bn = float(np.linalg.norm(bl_raw))
        if bn < 1e-4:
            bl_raw = None
        elif float(np.linalg.norm(outward_hint)) > 1e-4:
            oh = outward_hint / float(np.linalg.norm(outward_hint))
            if float(np.dot(bl_raw / bn, oh)) < -0.30:
                bl_raw = -bl_raw

    if md_raw is None and bl_raw is None:
        return None

    # Crown axis from cervical->occlusal landmarks + plane normal
    d_cusps = pat_lm.get("Cusp")
    if isinstance(d_cusps, list) and len(d_cusps) > 0:
        p_occ = np.mean(np.asarray(d_cusps, dtype=np.float64), axis=0)
    elif "Mesial" in pat_lm and "Distal" in pat_lm:
        p_occ = 0.5 * (np.asarray(pat_lm["Mesial"], dtype=np.float64) + np.asarray(pat_lm["Distal"], dtype=np.float64))
    else:
        p_occ = None

    if "OuterPoint" in pat_lm and "InnerPoint" in pat_lm:
        p_cerv = 0.5 * (np.asarray(pat_lm["OuterPoint"], dtype=np.float64) + np.asarray(pat_lm["InnerPoint"], dtype=np.float64))
    elif "FacialPoint" in pat_lm and "InnerPoint" in pat_lm:
        p_cerv = 0.5 * (np.asarray(pat_lm["FacialPoint"], dtype=np.float64) + np.asarray(pat_lm["InnerPoint"], dtype=np.float64))
    else:
        p_cerv = None

    u_cerv_occ = None
    if p_occ is not None and p_cerv is not None:
        diff = p_occ - p_cerv
        dn = float(np.linalg.norm(diff))
        if dn > 1e-4 and float(np.dot(diff / dn, u_ref)) > 0.50:
            u_cerv_occ = diff / dn

    u_plane = None
    if md_raw is not None and bl_raw is not None:
        cp = np.cross(md_raw, bl_raw)
        cn = float(np.linalg.norm(cp))
        if cn > 1e-7:
            cp /= cn
            if float(np.dot(cp, u_ref)) < 0.0:
                cp = -cp
            u_plane = cp

    if u_cerv_occ is not None and float(np.dot(u_cerv_occ, u_ref)) > 0.75:
        u_pat = 0.65 * u_cerv_occ + 0.35 * (u_plane if u_plane is not None else u_cerv_occ)
    elif u_plane is not None and float(np.dot(u_plane, u_ref)) > 0.50:
        u_pat = u_plane
    elif u_cerv_occ is not None:
        u_pat = u_cerv_occ
    else:
        u_pat = u_ref
    u_pat = _clamp_axis_tilt(u_pat, u_ref, max_tilt_deg=max_tilt_deg)

    bl_pat = None
    if bl_raw is not None:
        bl_o = bl_raw - np.dot(bl_raw, u_pat) * u_pat
        if float(np.linalg.norm(bl_o)) > 1e-5:
            bl_pat = bl_o / float(np.linalg.norm(bl_o))

    md_pat = None
    if md_raw is not None:
        md_o = md_raw - np.dot(md_raw, u_pat) * u_pat
        if float(np.linalg.norm(md_o)) > 1e-5:
            md_pat = md_o / float(np.linalg.norm(md_o))

    if bl_pat is None and md_pat is None:
        return None
    if bl_pat is None:
        bl_o = np.cross(u_pat, md_pat)
        bn = float(np.linalg.norm(bl_o))
        if bn < 1e-6:
            return None
        bl_pat = bl_o / bn
        if float(np.linalg.norm(outward_hint)) > 1e-4 and float(np.dot(bl_pat, outward_hint)) < 0.0:
            bl_pat = -bl_pat

    # Enforce det(bl x u is +md): det([+md_cand, bl_pat, u_pat]) == +1
    md_cand = np.cross(bl_pat, u_pat)
    mn = float(np.linalg.norm(md_cand))
    if mn < 1e-6:
        return None
    md_cand /= mn
    md_final = md_cand if det_target >= 0.0 else -md_cand
    return np.column_stack([md_final, bl_pat, u_pat])


def compute_landmark_kabsch_transform(
    tmpl_lm: dict[str, Any],
    pat_lm: dict[str, Any],
    tpl_up: np.ndarray | None = None,
    ios_up: np.ndarray | None = None,
    R_arch: np.ndarray | None = None,
    max_tilt_deg: float = 30.0,
    max_arch_dev_deg: float = 55.0,
    F_tpl: np.ndarray | None = None,
    F_pat: np.ndarray | None = None,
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

    if len(src_list) < 2:
        return None

    src_arr = np.stack(src_list, axis=0)
    dst_arr = np.stack(dst_list, axis=0)

    def _pose_ok(R_cand: np.ndarray, tilt_lim: float, arch_lim: float) -> bool:
        if tpl_up is not None and ios_up is not None:
            u_tpl = np.asarray(tpl_up, dtype=np.float64)
            u_ios = np.asarray(ios_up, dtype=np.float64)
            u_tpl = u_tpl / max(float(np.linalg.norm(u_tpl)), 1e-12)
            u_ios = u_ios / max(float(np.linalg.norm(u_ios)), 1e-12)
            if float(np.dot(R_cand @ u_tpl, u_ios)) < float(np.cos(np.deg2rad(tilt_lim))):
                return False
        if R_arch is not None:
            arch_dev_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_cand @ R_arch.T) - 1.0) / 2.0, -1.0, 1.0))))
            if arch_dev_deg > float(arch_lim):
                return False
        return True

    if len(src_list) >= 3:
        res = _kabsch_3d(src_arr, dst_arr, with_scaling=True, scale_bounds=(0.75, 1.30))
        if res is not None:
            R, t, s = res
            if _pose_ok(R, max_tilt_deg, max_arch_dev_deg):
                return R, t, s, len(src_list)

    # Landmark-frame fallback: follow detected landmark orientation even when points are nearly coplanar
    if F_tpl is not None and F_pat is not None:
        R_frame = F_pat @ F_tpl.T
        if abs(float(np.linalg.det(R_frame)) - 1.0) < 1e-3 and _pose_ok(R_frame, max(max_tilt_deg, 32.0), max(max_arch_dev_deg, 60.0)):
            mu_s = src_arr.mean(axis=0)
            mu_d = dst_arr.mean(axis=0)
            sc = src_arr - mu_s
            dc = dst_arr - mu_d
            s_var = float(np.sum(sc * sc))
            s_f = float(np.clip(np.sum((sc @ R_frame.T) * dc) / max(s_var, 1e-12), 0.78, 1.25))
            t_f = mu_d - s_f * (R_frame @ mu_s)
            return R_frame, t_f, s_f, len(src_list)

    return None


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
    src_lm: torch.Tensor | None = None,
    tgt_lm: torch.Tensor | None = None,
    lm_mask: torch.Tensor | None = None,
    lm_weight: float = 60.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched 6-DoF SVD-ICP bounded in tilt & yaw relative to `R_anchor` with optional landmark anchoring."""
    B = src.shape[0]
    device, dtype = src.device, src.dtype
    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
    R_ref = R_init if R_anchor is None else R_anchor
    has_lm = src_lm is not None and tgt_lm is not None and lm_mask is not None

    R_cum = R_init.clone()
    t_cum = t_init.clone()
    s_cum = s_init.clone()
    cur = s_cum[:, None, None] * torch.bmm(src, R_cum.transpose(1, 2)) + t_cum[:, None, :]

    for _ in range(iters):
        dists, nn_idx = torch.cdist(cur, tgt).min(dim=-1)
        matched = torch.gather(tgt, 1, nn_idx.unsqueeze(-1).expand(-1, -1, 3))

        w_surf = (dists < max_dist).to(dtype).unsqueeze(-1)
        surf_cnt = w_surf.sum(dim=1).squeeze(-1)

        if has_lm:
            cur_lm = s_cum[:, None, None] * torch.bmm(src_lm, R_cum.transpose(1, 2)) + t_cum[:, None, :]
            w_lm = (lm_mask * float(lm_weight)).to(dtype).unsqueeze(-1)
            all_cur = torch.cat([cur, cur_lm], dim=1)
            all_tgt = torch.cat([matched, tgt_lm], dim=1)
            all_w = torch.cat([w_surf, w_lm], dim=1)
            lm_cnt = lm_mask.sum(dim=1)
        else:
            all_cur, all_tgt, all_w = cur, matched, w_surf
            lm_cnt = torch.zeros(B, device=device, dtype=dtype)

        valid = (surf_cnt + lm_cnt) >= 12
        w_sum = all_w.sum(dim=1, keepdim=True).clamp(min=1.0)

        mu_s = (all_cur * all_w).sum(dim=1, keepdim=True) / w_sum
        mu_t = (all_tgt * all_w).sum(dim=1, keepdim=True) / w_sum
        sc = all_cur - mu_s
        tc = all_tgt - mu_t

        H = torch.bmm(tc.transpose(1, 2), all_w * sc)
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
            num = (all_w * sc_rot * tc).sum(dim=(1, 2))
            den = (all_w * sc * sc).sum(dim=(1, 2)).clamp(min=1e-12)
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


def _weld_vertices_preserve_faces(mesh: trimesh.Trimesh, decimals: int = 6) -> trimesh.Trimesh:
    """Weld coincident vertex positions without dropping or reordering any triangle faces."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return mesh.copy()
    scale = float(10 ** decimals)
    quant = np.round(verts * scale).astype(np.int64)
    _, first_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    # Keep deterministic original ordering of unique vertices
    order = np.argsort(first_idx)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order), dtype=np.int64)
    new_verts = verts[first_idx[order]]
    new_faces = rank[inv[faces]]
    return trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)


def _extract_boundary_loops(
    mesh: trimesh.Trimesh,
    env: dict[str, Any],
) -> list[np.ndarray]:
    """Extract ordered CCW closed boundary vertex-index loops sorted by 3D perimeter descending."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(faces) == 0 or len(verts) == 0:
        return []

    he = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    # Skip degenerate zero-length edges
    he = he[he[:, 0] != he[:, 1]]
    if len(he) == 0:
        return []

    undir = np.sort(he, axis=1)
    _, inv, counts = np.unique(undir, axis=0, return_inverse=True, return_counts=True)
    b_edges = he[counts[inv] == 1]
    if len(b_edges) < 3:
        return []

    out_adj: dict[int, list[int]] = {}
    for a, b in b_edges.tolist():
        out_adj.setdefault(a, []).append(b)

    # Precompute 2D projections for resolving rare bowtie degree-2+ vertices
    rel = verts - env["origin"]
    px = rel @ env["e1"]
    py = rel @ env["e2"]

    used: set[tuple[int, int]] = set()
    loops: list[tuple[float, np.ndarray]] = []

    for start_a, start_b in b_edges.tolist():
        if (start_a, start_b) in used:
            continue
        used.add((start_a, start_b))
        cycle = [start_a, start_b]
        prev_v = start_a
        curr_v = start_b
        max_steps = len(b_edges) + 2
        closed = False
        for _ in range(max_steps):
            cands = [nxt for nxt in out_adj.get(curr_v, ()) if (curr_v, nxt) not in used]
            if not cands:
                break
            if len(cands) == 1:
                nxt_v = cands[0]
            else:
                # Pick outgoing edge with most consistent forward direction in 2D
                in_dx = px[curr_v] - px[prev_v]
                in_dy = py[curr_v] - py[prev_v]
                in_n = max(float(np.hypot(in_dx, in_dy)), 1e-12)
                best_dot = -2.0
                nxt_v = cands[0]
                for c in cands:
                    odx = px[c] - px[curr_v]
                    ody = py[c] - py[curr_v]
                    on = max(float(np.hypot(odx, ody)), 1e-12)
                    dot = (in_dx * odx + in_dy * ody) / (in_n * on)
                    if dot > best_dot:
                        best_dot = dot
                        nxt_v = c
            used.add((curr_v, nxt_v))
            if nxt_v == start_a:
                closed = True
                break
            if nxt_v in cycle:
                # Pinch sub-loop: close from first occurrence
                cut_i = cycle.index(nxt_v)
                cycle = cycle[cut_i:]
                closed = True
                break
            cycle.append(nxt_v)
            prev_v, curr_v = curr_v, nxt_v

        if closed and len(cycle) >= 6:
            arr = np.asarray(cycle, dtype=np.int64)
            # Ensure CCW orientation around env["u"] via 2D signed shoelace area
            lx = px[arr]
            ly = py[arr]
            area2 = float(np.sum(lx * np.roll(ly, -1) - np.roll(lx, -1) * ly))
            if area2 < 0.0:
                arr = arr[::-1].copy()
            pts = verts[arr]
            perim = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
            loops.append((perim, arr))

    loops.sort(key=lambda item: item[0], reverse=True)
    return [arr for _, arr in loops]


def _build_periodic_contour_lut(
    pts: np.ndarray,
    env: dict[str, Any],
    n_lut: int = 128,
    smooth_passes: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth periodic `(x_lut, y_lut, z_lut)` functions of azimuth `theta in [-pi, pi)`."""
    rel = np.asarray(pts, dtype=np.float64) - env["origin"]
    x = rel @ env["e1"]
    y = rel @ env["e2"]
    z = rel @ env["u"]
    theta = np.arctan2(y, x)
    bins = np.floor(((theta + np.pi) / (2.0 * np.pi)) * n_lut).astype(np.int64) % n_lut

    xl = np.full(n_lut, np.nan, dtype=np.float64)
    yl = np.full(n_lut, np.nan, dtype=np.float64)
    zl = np.full(n_lut, np.nan, dtype=np.float64)
    for b in range(n_lut):
        m = bins == b
        if np.any(m):
            xl[b] = float(np.median(x[m]))
            yl[b] = float(np.median(y[m]))
            zl[b] = float(np.median(z[m]))

    def _fill_and_smooth(arr: np.ndarray, fallback: float) -> np.ndarray:
        valid = np.nonzero(~np.isnan(arr))[0]
        if len(valid) == 0:
            out = np.full(n_lut, fallback, dtype=np.float64)
        elif len(valid) == n_lut:
            out = arr.copy()
        else:
            xp = np.concatenate([valid - n_lut, valid, valid + n_lut]).astype(np.float64)
            fp = np.concatenate([arr[valid], arr[valid], arr[valid]])
            out = np.interp(np.arange(n_lut, dtype=np.float64), xp, fp)
        for _ in range(smooth_passes):
            out = 0.25 * np.roll(out, -1) + 0.50 * out + 0.25 * np.roll(out, 1)
        return out

    return (
        _fill_and_smooth(xl, float(np.mean(x))),
        _fill_and_smooth(yl, float(np.mean(y))),
        _fill_and_smooth(zl, float(np.mean(z))),
    )


def _eval_periodic_lut(lut: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Linearly interpolate a periodic 1D LUT at angles `theta` (radians)."""
    n = len(lut)
    pos = (((np.asarray(theta, dtype=np.float64) + np.pi) / (2.0 * np.pi)) * n) % n
    i0 = np.floor(pos).astype(np.int64) % n
    i1 = (i0 + 1) % n
    frac = pos - np.floor(pos)
    return lut[i0] * (1.0 - frac) + lut[i1] * frac


def _slice_mesh_below_contour(
    mesh: trimesh.Trimesh,
    env: dict[str, Any],
    z_crown_lut: np.ndarray,
    d_gap: float,
) -> trimesh.Trimesh | None:
    """Slice `mesh` exactly along `vz - (z_crown_lut(theta) - d_gap) == 0` with edge splitting."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return None

    vx, vy, vz, _, _ = _to_cylindrical(env, verts)
    theta = np.arctan2(vy, vx)
    h_cut = np.minimum(_eval_periodic_lut(z_crown_lut, theta), env["z_max"] - 0.0015) - float(d_gap)
    s = vz - h_cut
    s = np.where(np.abs(s) < 1e-9, -1e-9, s)
    below = s <= 0.0

    b_tri = below[faces]
    n_below = b_tri.sum(axis=1)
    keep_all = faces[n_below == 3]
    straddle_idx = np.nonzero((n_below == 1) | (n_below == 2))[0]

    new_verts_list: list[np.ndarray] = [verts]
    extra_verts: list[np.ndarray] = []
    edge_cache: dict[tuple[int, int], int] = {}
    next_vid = len(verts)

    def _edge_vertex(u: int, v: int) -> int:
        nonlocal next_vid
        key = (u, v) if u < v else (v, u)
        cached = edge_cache.get(key)
        if cached is not None:
            return cached
        su, sv = float(s[u]), float(s[v])
        denom = sv - su
        t = 0.5 if abs(denom) < 1e-12 else float(np.clip(-su / denom, 1e-4, 1.0 - 1e-4))
        pt = verts[u] + t * (verts[v] - verts[u])
        vid = next_vid
        next_vid += 1
        extra_verts.append(pt)
        edge_cache[key] = vid
        return vid

    split_faces: list[tuple[int, int, int]] = []
    for fi in straddle_idx:
        tri = faces[fi]
        bt = b_tri[fi]
        if int(bt.sum()) == 1:
            # Rotate so index 0 is the single kept vertex (preserves triangle winding)
            k0 = int(np.nonzero(bt)[0][0])
            a, b, c = int(tri[k0]), int(tri[(k0 + 1) % 3]), int(tri[(k0 + 2) % 3])
            p_ab = _edge_vertex(a, b)
            p_ac = _edge_vertex(a, c)
            split_faces.append((a, p_ab, p_ac))
        else:
            # Rotate so index 2 is the single dropped vertex (preserves triangle winding)
            k2 = int(np.nonzero(~bt)[0][0])
            a, b, c = int(tri[(k2 + 1) % 3]), int(tri[(k2 + 2) % 3]), int(tri[k2])
            p_ac = _edge_vertex(a, c)
            p_bc = _edge_vertex(b, c)
            split_faces.append((a, b, p_bc))
            split_faces.append((a, p_bc, p_ac))

    if extra_verts:
        all_verts = np.vstack([verts, np.asarray(extra_verts, dtype=np.float64)])
    else:
        all_verts = verts

    if split_faces:
        all_faces = (
            np.vstack([keep_all, np.asarray(split_faces, dtype=np.int64)])
            if len(keep_all) > 0
            else np.asarray(split_faces, dtype=np.int64)
        )
    else:
        all_faces = keep_all

    if len(all_faces) < 20:
        return None

    uniq, inv = np.unique(all_faces, return_inverse=True)
    out = trimesh.Trimesh(vertices=all_verts[uniq], faces=inv.reshape(-1, 3), process=False)
    out = _weld_vertices_preserve_faces(out, decimals=6)

    parts = out.split(only_watertight=False)
    if len(parts) > 1:
        kept = [p for p in parts if len(p.faces) >= 25]
        if not kept:
            return None
        kept.sort(key=lambda p: len(p.faces), reverse=True)
        out = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
        out = _weld_vertices_preserve_faces(out, decimals=6)
    return out


def _morph_root_neck_to_crown_rim(
    ext_root: trimesh.Trimesh,
    r_loop_idx: np.ndarray,
    env: dict[str, Any],
    x_crown_lut: np.ndarray,
    y_crown_lut: np.ndarray,
    z_crown_lut: np.ndarray,
    d_gap: float,
    alpha_neck: float = 0.92,
) -> trimesh.Trimesh:
    """Smoothly C1-morph the upper 4.5 mm root trunk in XY to match the patient crown rim contour."""
    out = ext_root.copy()
    verts = np.asarray(out.vertices, dtype=np.float64)
    vx, vy, vz, _, _ = _to_cylindrical(env, verts)
    theta = np.arctan2(vy, vx)

    xr_lut, yr_lut, _ = _build_periodic_contour_lut(verts[r_loop_idx], env, n_lut=len(x_crown_lut), smooth_passes=2)
    dx_lut = x_crown_lut - xr_lut
    dy_lut = y_crown_lut - yr_lut
    for _ in range(3):
        dx_lut = 0.25 * np.roll(dx_lut, -1) + 0.50 * dx_lut + 0.25 * np.roll(dx_lut, 1)
        dy_lut = 0.25 * np.roll(dy_lut, -1) + 0.50 * dy_lut + 0.25 * np.roll(dy_lut, 1)

    # Clamp displacement magnitude and radial expansion ratio to avoid self-intersection
    r_old = np.maximum(np.hypot(xr_lut, yr_lut), 1e-4)
    r_new = np.hypot(xr_lut + dx_lut, yr_lut + dy_lut)
    ratio = np.clip(r_new / r_old, 0.65, 1.45)
    scale_corr = np.where(r_new > 1e-6, (ratio * r_old) / r_new, 1.0)
    tx_lut = (xr_lut + dx_lut) * scale_corr - xr_lut
    ty_lut = (yr_lut + dy_lut) * scale_corr - yr_lut
    mag = np.hypot(tx_lut, ty_lut)
    cap = np.minimum(1.0, 0.0028 / np.maximum(mag, 1e-12))
    tx_lut *= cap
    ty_lut *= cap

    z_r_min = float(vz.min())
    z_r_top = float(vz[r_loop_idx].mean())
    L_blend = min(0.0045, max(0.0018, 0.45 * max(z_r_top - z_r_min, 0.001)))

    h_cut_v = np.minimum(_eval_periodic_lut(z_crown_lut, theta), env["z_max"] - 0.0015) - float(d_gap)
    depth = h_cut_v - vz
    t = np.clip(1.0 - depth / L_blend, 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)  # C1 cubic Hermite falloff

    dx_v = _eval_periodic_lut(tx_lut, theta)
    dy_v = _eval_periodic_lut(ty_lut, theta)
    vx_new = vx + (w * float(alpha_neck)) * dx_v
    vy_new = vy + (w * float(alpha_neck)) * dy_v

    out.vertices = (
        env["origin"][None, :]
        + vx_new[:, None] * env["e1"][None, :]
        + vy_new[:, None] * env["e2"][None, :]
        + vz[:, None] * env["u"][None, :]
    )
    return out


def _zip_two_loops(
    top_ids: np.ndarray,
    bot_ids: np.ndarray,
    all_verts: np.ndarray,
    env: dict[str, Any],
) -> np.ndarray:
    """Stitch two aligned CCW vertex loops into a closed outward-wound triangle strip."""
    n_t = len(top_ids)
    n_b = len(bot_ids)
    # Cyclically shift bot_ids so bot_ids[0] is closest to top_ids[0]
    d0 = np.linalg.norm(all_verts[bot_ids] - all_verts[top_ids[0]][None, :], axis=1)
    shift = int(np.argmin(d0))
    b_ids = np.roll(bot_ids, -shift)

    tris: list[tuple[int, int, int]] = []
    i = 0
    j = 0
    while i < n_t or j < n_b:
        ti = int(top_ids[i % n_t])
        ti1 = int(top_ids[(i + 1) % n_t])
        bj = int(b_ids[j % n_b])
        bj1 = int(b_ids[(j + 1) % n_b])
        if i == n_t:
            tris.append((ti, bj, bj1))
            j += 1
        elif j == n_b:
            tris.append((ti, bj, ti1))
            i += 1
        else:
            d_top = float(np.linalg.norm(all_verts[ti1] - all_verts[bj])) + 0.0025 * abs((i + 1) / n_t - j / n_b)
            d_bot = float(np.linalg.norm(all_verts[ti] - all_verts[bj1])) + 0.0025 * abs(i / n_t - (j + 1) / n_b)
            if d_top <= d_bot:
                tris.append((ti, bj, ti1))
                i += 1
            else:
                tris.append((ti, bj, bj1))
                j += 1

    f_arr = np.asarray(tris, dtype=np.int64)
    # Verify outward radial winding against env["origin"]
    v0 = all_verts[f_arr[:, 0]]
    v1 = all_verts[f_arr[:, 1]]
    v2 = all_verts[f_arr[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fc = (v0 + v1 + v2) / 3.0 - env["origin"]
    rad = fc - (fc @ env["u"])[:, None] * env["u"][None, :]
    if float(np.sum(np.sum(fn * rad, axis=1))) < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return f_arr


def _taubin_fair_collar(
    verts: np.ndarray,
    faces: np.ndarray,
    move_weights: np.ndarray,
    iters: int = 8,
    lam: float = 0.36,
    mu: float = -0.38,
) -> np.ndarray:
    """Zero-drift degree-normalized Taubin smoothing restricted to `move_weights > 0` vertices."""
    from scipy import sparse

    n_v = len(verts)
    if n_v == 0 or len(faces) == 0 or not np.any(move_weights > 0.0):
        return verts

    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    adj = sparse.coo_matrix(
        (np.ones(len(edges), dtype=np.float64), (edges[:, 0], edges[:, 1])),
        shape=(n_v, n_v),
    ).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / deg, 0.0)
    W = sparse.diags(inv_deg) @ adj

    v = verts.copy()
    mw = move_weights[:, None]
    for _ in range(iters):
        avg1 = W @ v
        v = v + (lam * mw) * (avg1 - v)
        avg2 = W @ v
        v = v + (mu * mw) * (avg2 - v)
    return v


def stitch_crown_and_root(
    ios_crown: trimesh.Trimesh,
    tpl_outer_aligned: trimesh.Trimesh,
    tooth_up: np.ndarray,
    env: dict[str, Any] | None = None,
    n_mid_rings: int = 2,
) -> tuple[trimesh.Trimesh, np.ndarray, bool]:
    """Seamlessly slice, morph, and stitch `tpl_outer_aligned` onto `ios_crown` as one manifold shell.

    Preserves 100% of `ios_crown`'s original faces (`[:len(ios_crown.faces)]`) and pinned rim
    vertices so mating with `gum_00` remains exact while eliminating internal overlap and steps.
    """
    if env is None:
        env = _build_crown_envelope(ios_crown, tooth_up)

    crown_work = _weld_vertices_preserve_faces(ios_crown, decimals=6)
    # Verify crown outward winding
    c_fn = _outward_face_normals(crown_work)
    c_raw_fn = np.cross(
        crown_work.vertices[crown_work.faces[:, 1]] - crown_work.vertices[crown_work.faces[:, 0]],
        crown_work.vertices[crown_work.faces[:, 2]] - crown_work.vertices[crown_work.faces[:, 0]],
    )
    if float(np.sum(np.sum(c_raw_fn * c_fn, axis=1))) < 0.0:
        crown_work.faces = crown_work.faces[:, [0, 2, 1]]

    c_loops = _extract_boundary_loops(crown_work, env)
    if not c_loops:
        # Closed synthetic mesh (e.g. box/sphere in unit tests): fallback to root_only
        ext_fb = build_lower_root_fast(tpl_outer_aligned, ios_crown, tooth_up, style="root_only", env=env)
        if ext_fb is None:
            return crown_work, _outward_face_normals(crown_work), False
        fused_fb = trimesh.util.concatenate([crown_work, ext_fb])
        fn_fb = np.vstack([_outward_face_normals(crown_work), _outward_face_normals(ext_fb)])
        return fused_fb, fn_fb, False

    c_loop_idx = c_loops[0]
    c_pts = np.asarray(crown_work.vertices[c_loop_idx], dtype=np.float64)
    xc_lut, yc_lut, zc_lut = _build_periodic_contour_lut(c_pts, env, n_lut=128, smooth_passes=3)

    # Auto-furcation guard: slice cleanly apical to C_loop with a single unified root trunk loop
    ext_root: trimesh.Trimesh | None = None
    r_loop_idx: np.ndarray | None = None
    chosen_gap = 0.0012
    for cand_gap in (0.0013, 0.0009, 0.0005, 0.0002, 0.0):
        sliced = _slice_mesh_below_contour(tpl_outer_aligned, env, zc_lut, d_gap=cand_gap)
        if sliced is None or len(sliced.faces) < 40:
            continue
        r_loops = _extract_boundary_loops(sliced, env)
        if not r_loops:
            continue
        # Count upper cervical trunk loops (ignoring any tiny apical pinhole)
        vz_s = (np.asarray(sliced.vertices, dtype=np.float64) - env["origin"]) @ env["u"]
        h_cut_min = float(np.min(zc_lut)) - cand_gap
        upper_loops = []
        for lp in r_loops:
            lp_pts = sliced.vertices[lp]
            lp_perim = float(np.linalg.norm(np.roll(lp_pts, -1, axis=0) - lp_pts, axis=1).sum())
            if float(vz_s[lp].mean()) >= (h_cut_min - 0.0025) and lp_perim >= 0.005:
                upper_loops.append(lp)
        if len(upper_loops) == 1:
            ext_root = sliced
            r_loop_idx = upper_loops[0]
            chosen_gap = cand_gap
            break
        if ext_root is None and upper_loops:
            ext_root = sliced
            r_loop_idx = upper_loops[0]
            chosen_gap = cand_gap

    if ext_root is None or r_loop_idx is None:
        ext_fb = build_lower_root_fast(tpl_outer_aligned, ios_crown, tooth_up, style="root_only", env=env)
        if ext_fb is None:
            return crown_work, _outward_face_normals(crown_work), False
        fused_fb = trimesh.util.concatenate([crown_work, ext_fb])
        fn_fb = np.vstack([_outward_face_normals(crown_work), _outward_face_normals(ext_fb)])
        return fused_fb, fn_fb, False

    # Verify root outward winding
    r_fn = _outward_face_normals(ext_root)
    r_raw_fn = np.cross(
        ext_root.vertices[ext_root.faces[:, 1]] - ext_root.vertices[ext_root.faces[:, 0]],
        ext_root.vertices[ext_root.faces[:, 2]] - ext_root.vertices[ext_root.faces[:, 0]],
    )
    if float(np.sum(np.sum(r_raw_fn * r_fn, axis=1))) < 0.0:
        ext_root.faces = ext_root.faces[:, [0, 2, 1]]

    # Smooth C1 radial/XY morphing of upper root trunk to match exact patient crown rim
    ext_root = _morph_root_neck_to_crown_rim(
        ext_root,
        r_loop_idx=r_loop_idx,
        env=env,
        x_crown_lut=xc_lut,
        y_crown_lut=yc_lut,
        z_crown_lut=zc_lut,
        d_gap=chosen_gap,
        alpha_neck=0.92,
    )

    # Build intermediate Hermite bridge rings between C_loop and morphed R_loop
    xr_m_lut, yr_m_lut, zr_m_lut = _build_periodic_contour_lut(
        ext_root.vertices[r_loop_idx], env, n_lut=128, smooth_passes=2
    )
    m_mid = int(np.clip(max(len(c_loop_idx), len(r_loop_idx)), 64, 128))
    rel0 = crown_work.vertices[c_loop_idx[0]] - env["origin"]
    th0 = float(np.arctan2(float(rel0 @ env["e2"]), float(rel0 @ env["e1"])))
    thetas_mid = th0 + np.linspace(0.0, 2.0 * np.pi, m_mid, endpoint=False)
    thetas_mid = ((thetas_mid + np.pi) % (2.0 * np.pi)) - np.pi

    p0_x = _eval_periodic_lut(xc_lut, thetas_mid)
    p0_y = _eval_periodic_lut(yc_lut, thetas_mid)
    p0_z = _eval_periodic_lut(zc_lut, thetas_mid)
    p1_x = _eval_periodic_lut(xr_m_lut, thetas_mid)
    p1_y = _eval_periodic_lut(yr_m_lut, thetas_mid)
    p1_z = _eval_periodic_lut(zr_m_lut, thetas_mid)

    dx_h = p1_x - p0_x
    dy_h = p1_y - p0_y
    dz_h = np.minimum(p1_z - p0_z, -0.0001)

    t0_x, t0_y, t0_z = 0.40 * dx_h, 0.40 * dy_h, dz_h
    t1_x, t1_y, t1_z = 0.90 * dx_h, 0.90 * dy_h, dz_h

    s_vals = np.linspace(0.0, 1.0, n_mid_rings + 2)[1:-1]
    mid_ring_verts: list[np.ndarray] = []
    for sv in s_vals:
        h00 = 2.0 * sv**3 - 3.0 * sv**2 + 1.0
        h10 = sv**3 - 2.0 * sv**2 + sv
        h01 = -2.0 * sv**3 + 3.0 * sv**2
        h11 = sv**3 - sv**2
        rx = h00 * p0_x + h10 * t0_x + h01 * p1_x + h11 * t1_x
        ry = h00 * p0_y + h10 * t0_y + h01 * p1_y + h11 * t1_y
        rz = h00 * p0_z + h10 * t0_z + h01 * p1_z + h11 * t1_z
        rz = np.minimum(rz, p0_z - 0.15 * sv * max(chosen_gap, 0.0002))
        ring_3d = (
            env["origin"][None, :]
            + rx[:, None] * env["e1"][None, :]
            + ry[:, None] * env["e2"][None, :]
            + rz[:, None] * env["u"][None, :]
        )
        mid_ring_verts.append(ring_3d)

    vc = len(crown_work.vertices)
    all_verts_parts = [np.asarray(crown_work.vertices, dtype=np.float64)] + mid_ring_verts + [
        np.asarray(ext_root.vertices, dtype=np.float64)
    ]
    all_verts = np.vstack(all_verts_parts)

    ring_id_lists: list[np.ndarray] = [c_loop_idx]
    off = vc
    for r_arr in mid_ring_verts:
        ring_id_lists.append(np.arange(off, off + len(r_arr), dtype=np.int64))
        off += len(r_arr)
    root_off = off
    ring_id_lists.append(r_loop_idx + root_off)

    bridge_strips: list[np.ndarray] = []
    for k in range(len(ring_id_lists) - 1):
        bridge_strips.append(_zip_two_loops(ring_id_lists[k], ring_id_lists[k + 1], all_verts, env))
    bridge_faces = np.vstack(bridge_strips)

    all_faces = np.vstack([
        np.asarray(crown_work.faces, dtype=np.int64),
        bridge_faces,
        np.asarray(ext_root.faces, dtype=np.int64) + root_off,
    ])

    # Local zero-drift Taubin fairing ONLY on bridge rings + top 2.5 mm of root (crown 100% frozen!)
    move_w = np.zeros(len(all_verts), dtype=np.float64)
    move_w[vc:root_off] = 1.0  # Intermediate bridge rings
    rvx, rvy, rvz, _, _ = _to_cylindrical(env, all_verts[root_off:])
    r_th = np.arctan2(rvy, rvx)
    r_hcut = np.minimum(_eval_periodic_lut(zc_lut, r_th), env["z_max"] - 0.0015) - float(chosen_gap)
    r_depth = np.maximum(r_hcut - rvz, 0.0)
    move_w[root_off:] = np.clip(1.0 - r_depth / 0.0025, 0.0, 1.0)
    move_w[r_loop_idx + root_off] = 1.0

    faired_verts = _taubin_fair_collar(all_verts, all_faces, move_w, iters=8, lam=0.36, mu=-0.38)

    # Guarantee zero upward protrusion above the IOS occlusal ceiling on movable bridge/root vertices
    mov_idx = np.nonzero(move_w > 0.0)[0]
    if len(mov_idx) > 0:
        mvx, mvy, mvz, _, _ = _to_cylindrical(env, faired_verts[mov_idx])
        z_top_m, in_m = _query_exact_ios_ceiling(env, mvx, mvy)
        over = in_m & (mvz > (z_top_m - 0.00015))
        if np.any(over):
            mvz[over] = z_top_m[over] - 0.00015
            faired_verts[mov_idx[over]] = (
                env["origin"][None, :]
                + mvx[over, None] * env["e1"][None, :]
                + mvy[over, None] * env["e2"][None, :]
                + mvz[over, None] * env["u"][None, :]
            )

    fused_outer = trimesh.Trimesh(vertices=faired_verts, faces=all_faces, process=False)
    shell_fn = _outward_face_normals(fused_outer)
    return fused_outer, shell_fn, True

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

        tooth_centers = [
            np.asarray(work_meshes[k].vertices.mean(axis=0), dtype=np.float64)
            for k in tooth_keys
            if len(work_meshes[k].vertices) > 0
        ]
        arch_center = np.mean(np.stack(tooth_centers, axis=0), axis=0) if tooth_centers else None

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
        u_tpl_list: list[np.ndarray] = []
        T_pre_list: list[np.ndarray] = []
        R_init_units: list[np.ndarray] = []
        init_scales: list[float] = []
        pivots: list[np.ndarray] = []
        src_fine_np: list[np.ndarray] = []
        tgt_fine_np: list[np.ndarray] = []
        align_methods: list[str] = []
        matched_lm_counts: list[int] = []
        src_lm_init_rows: list[np.ndarray] = []
        tgt_lm_rows: list[np.ndarray] = []
        lm_mask_rows: list[np.ndarray] = []
        raw_lm_pairs_list: list[tuple[np.ndarray, np.ndarray] | None] = []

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

            u_tpl_i, F_tpl_i, L_tpl_geom = _compute_template_anatomical_frame(
                tpl_outer,
                tooth_name=name,
                cbct_centroids_m=cbct_centroids_m,
                arch_crown_axis=tpl_up,
                crown_slice_ratio=self.crown_slice_ratio,
            )
            proj = tpl_outer.vertices @ u_tpl_i
            cutoff = float(proj.max() - self.crown_slice_ratio * (proj.max() - proj.min()))
            fc = tpl_outer.vertices[tpl_outer.faces].mean(axis=1)
            tpl_crown = fast_submesh(tpl_outer, (fc @ u_tpl_i) >= cutoff) or tpl_outer

            tmpl_lm_used = L_tpl_geom if L_tpl_geom is not None else tmpl_landmarks.get(name)
            R_upright_i = rotation_between_vectors(u_tpl_i, tpl_up)
            R_arch_i = (R_arch @ R_upright_i) if R_arch is not None else None
            R_up_i = rotation_between_vectors(u_tpl_i, ios_up)

            pat_lm_i = pat_lm_per_tooth_m.get(name)
            lm_res = None
            if tmpl_lm_used is not None and pat_lm_i is not None:
                det_tgt = float(np.linalg.det(F_tpl_i)) if F_tpl_i is not None else 1.0
                F_pat_i = _build_patient_landmark_frame(
                    pat_lm_i,
                    ios_mesh=ios_mesh,
                    ios_up=ios_up,
                    arch_center=arch_center,
                    det_target=det_tgt,
                )
                lm_res = compute_landmark_kabsch_transform(
                    tmpl_lm_used,
                    pat_lm_i,
                    tpl_up=u_tpl_i,
                    ios_up=ios_up,
                    R_arch=R_arch_i,
                    F_tpl=F_tpl_i,
                    F_pat=F_pat_i,
                )

            if lm_res is not None:
                R_init, t_lm, init_s, n_lm_pairs = lm_res
                T_pre = np.eye(4, dtype=np.float64)
                T_pre[:3, :3] = R_init * init_s
                T_pre[:3, 3] = t_lm
                align_method = "landmarks_6dof"
            else:
                n_lm_pairs = 0
                if R_arch_i is not None:
                    R_init = R_arch_i
                    align_method = "arch_kabsch_6dof"
                else:
                    R_init = R_up_i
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

            src_lm_row = np.zeros((6, 3), dtype=np.float64)
            tgt_lm_row = np.zeros((6, 3), dtype=np.float64)
            mask_lm_row = np.zeros(6, dtype=np.float64)
            raw_pairs: tuple[np.ndarray, np.ndarray] | None = None
            if tmpl_lm_used is not None and pat_lm_i is not None:
                raw_s: list[np.ndarray] = []
                raw_d: list[np.ndarray] = []
                slot = 0
                for cls_name in ("Mesial", "Distal", "FacialPoint", "OuterPoint", "InnerPoint"):
                    sv = tmpl_lm_used.get(cls_name)
                    dv = pat_lm_i.get(cls_name)
                    if sv is not None and dv is not None:
                        sv_a = np.asarray(sv, dtype=np.float64)
                        dv_a = np.asarray(dv, dtype=np.float64)
                        raw_s.append(sv_a)
                        raw_d.append(dv_a)
                        src_lm_row[slot] = (sv_a @ T_pre[:3, :3].T) + T_pre[:3, 3]
                        tgt_lm_row[slot] = dv_a
                        mask_lm_row[slot] = 1.0
                        slot += 1
                sc_l = tmpl_lm_used.get("Cusp")
                dc_l = pat_lm_i.get("Cusp")
                if isinstance(sc_l, list) and isinstance(dc_l, list) and len(sc_l) > 0 and len(dc_l) > 0:
                    sv_a = np.mean(np.asarray(sc_l, dtype=np.float64), axis=0)
                    dv_a = np.mean(np.asarray(dc_l, dtype=np.float64), axis=0)
                    raw_s.append(sv_a)
                    raw_d.append(dv_a)
                    src_lm_row[slot] = (sv_a @ T_pre[:3, :3].T) + T_pre[:3, 3]
                    tgt_lm_row[slot] = dv_a
                    mask_lm_row[slot] = 1.0
                if raw_s:
                    raw_pairs = (np.stack(raw_s, axis=0), np.stack(raw_d, axis=0))

            s_pts, _ = trimesh.sample.sample_surface(tpl_crown, self.n_fine)
            s_pts = (s_pts @ T_pre[:3, :3].T) + T_pre[:3, 3]
            t_pts, _ = trimesh.sample.sample_surface(ios_mesh, self.n_fine)

            names.append(name)
            ios_list.append(ios_mesh)
            tpl_outer_list.append(tpl_outer)
            tpl_dentin_list.append(tpl_dentin)
            tpl_pulp_list.append(tpl_pulp)
            u_tpl_list.append(u_tpl_i)
            T_pre_list.append(T_pre)
            R_init_units.append(R_init)
            init_scales.append(init_s)
            pivots.append(np.asarray(ios_mesh.centroid, dtype=np.float64))
            src_fine_np.append(s_pts)
            tgt_fine_np.append(t_pts)
            align_methods.append(align_method)
            matched_lm_counts.append(n_lm_pairs)
            src_lm_init_rows.append(src_lm_row)
            tgt_lm_rows.append(tgt_lm_row)
            lm_mask_rows.append(mask_lm_row)
            raw_lm_pairs_list.append(raw_pairs)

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
        src_lm_t = torch.tensor(np.stack(src_lm_init_rows), device=self.device, dtype=torch.float32)
        tgt_lm_t = torch.tensor(np.stack(tgt_lm_rows), device=self.device, dtype=torch.float32)
        lm_mask_t = torch.tensor(np.stack(lm_mask_rows), device=self.device, dtype=torch.float32)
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

        def _run_bounded_group(
            group_indices: list[int],
            max_tilt_deg: float,
            max_yaw_deg: float,
            use_lm_anchor: bool,
        ) -> None:
            if not group_indices:
                return
            idx_t = torch.tensor(group_indices, device=self.device, dtype=torch.long)
            Bg = len(group_indices)
            eye_g = torch.eye(3, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(Bg, 1, 1)
            zeros_g = torch.zeros((Bg, 3), device=self.device, dtype=torch.float32)
            ones_g = torch.ones(Bg, device=self.device, dtype=torch.float32)
            tooth_ups_np = np.stack([R_init_units[i] @ u_tpl_list[i] for i in group_indices], axis=0)
            tooth_ups_t = torch.tensor(tooth_ups_np, device=self.device, dtype=torch.float32)
            n_c = min(self.n_coarse, self.n_fine)
            kw = (
                {"src_lm": src_lm_t[idx_t], "tgt_lm": tgt_lm_t[idx_t], "lm_mask": lm_mask_t[idx_t], "lm_weight": 60.0}
                if use_lm_anchor
                else {}
            )
            R_cg, t_cg, s_cg, _, _ = batched_icp_6dof_bounded_gpu(
                src_fine[idx_t, :n_c, :],
                tgt_fine[idx_t, :n_c, :],
                eye_g,
                zeros_g,
                ones_g,
                tooth_ups_t,
                max_dist=0.0032,
                iters=20,
                with_scaling=False,
                max_tilt_rad=float(np.deg2rad(max_tilt_deg)),
                max_yaw_rad=float(np.deg2rad(max_yaw_deg)),
                R_anchor=eye_g,
                **kw,
            )
            R_rg, t_rg, s_rg, fit_rg, rmse_rg = batched_icp_6dof_bounded_gpu(
                src_fine[idx_t],
                tgt_fine[idx_t],
                R_cg,
                t_cg,
                s_cg,
                tooth_ups_t,
                max_dist=0.0020,
                iters=25,
                with_scaling=False,
                max_tilt_rad=float(np.deg2rad(max_tilt_deg)),
                max_yaw_rad=float(np.deg2rad(max_yaw_deg)),
                R_anchor=eye_g,
                **kw,
            )
            R_sg, t_sg, s_sg, fit_sg, rmse_sg = batched_icp_6dof_bounded_gpu(
                src_fine[idx_t],
                tgt_fine[idx_t],
                R_rg,
                t_rg,
                s_rg,
                tooth_ups_t,
                max_dist=0.0018,
                iters=25,
                with_scaling=True,
                max_tilt_rad=float(np.deg2rad(max_tilt_deg)),
                max_yaw_rad=float(np.deg2rad(max_yaw_deg)),
                R_anchor=eye_g,
                **kw,
            )
            R_rig_all[idx_t], t_rig_all[idx_t], s_rig_all[idx_t] = R_rg, t_rg, s_rg
            fit_rig_all[idx_t], rmse_rig_all[idx_t] = fit_rg, rmse_rg
            R_scl_all[idx_t], t_scl_all[idx_t], s_scl_all[idx_t] = R_sg, t_sg, s_sg
            fit_scl_all[idx_t], rmse_scl_all[idx_t] = fit_sg, rmse_sg

        # Group 1A: Landmark-guided 6-DoF alignment (tightly locked & landmark-anchored)
        idx_lm = [i for i, m in enumerate(align_methods) if m == "landmarks_6dof"]
        _run_bounded_group(idx_lm, max_tilt_deg=6.0, max_yaw_deg=8.0, use_lm_anchor=True)

        # Group 1B: Arch-Kabsch fallback teeth -> bounded 6-DoF ICP
        idx_arch = [i for i, m in enumerate(align_methods) if m == "arch_kabsch_6dof"]
        _run_bounded_group(idx_arch, max_tilt_deg=15.0, max_yaw_deg=25.0, use_lm_anchor=False)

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
                    "landmark_rmse_mm": None,
                    "tilt_deg": 0.0,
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

            tooth_up = T_total[:3, :3] @ u_tpl_list[idx]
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

            lm_rmse_mm: float | None = None
            raw_pairs = raw_lm_pairs_list[idx]
            if raw_pairs is not None:
                pred_lm = (raw_pairs[0] @ T_total[:3, :3].T) + T_total[:3, 3]
                lm_rmse_mm = round(float(np.sqrt(np.mean(np.sum((pred_lm - raw_pairs[1]) ** 2, axis=1))) * 1000.0), 3)

            env = _build_crown_envelope(ios_mesh, tooth_up)

            stitched = False
            if self.root_style == "replace_crown":
                fused_outer = tpl_outer
                shell_fn = _outward_face_normals(fused_outer)
            elif self.root_style == "root_only":
                fused_outer, shell_fn, stitched = stitch_crown_and_root(
                    ios_mesh, tpl_outer, tooth_up, env=env
                )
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
                "stitched": bool(stitched),
                "matched_landmarks": int(matched_lm_counts[idx]),
                "landmark_rmse_mm": lm_rmse_mm,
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

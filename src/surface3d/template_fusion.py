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


def _outward_face_normals(mesh: trimesh.Trimesh) -> np.ndarray:
    fn = np.asarray(mesh.face_normals, dtype=np.float64).copy()
    if len(fn) == 0:
        return fn
    check = float(np.mean(np.sum((mesh.triangles_center - mesh.centroid) * fn, axis=1)))
    if check < 0.0:
        fn = -fn
    return fn


def _nearest_surface_points(
    mesh: trimesh.Trimesh,
    pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find closest surface points & triangle IDs via rtree, with cKDTree fallback."""
    try:
        closest_pts, dists, tri_ids = mesh.nearest.on_surface(pts)
        return np.asarray(closest_pts, dtype=np.float64), np.asarray(dists, dtype=np.float64), np.asarray(tri_ids, dtype=np.int64)
    except Exception:
        from scipy.spatial import cKDTree

        centers = np.asarray(mesh.triangles_center, dtype=np.float64)
        tree = cKDTree(centers)
        dists, tri_ids = tree.query(pts)
        closest_pts = centers[tri_ids]
        return closest_pts, np.asarray(dists, dtype=np.float64), np.asarray(tri_ids, dtype=np.int64)


def detect_ios_occlusal_axis(scan_meshes: dict[str, trimesh.Trimesh]) -> np.ndarray:
    """Compute the occlusal axis normal to the dental arch plane, pointing toward crowns."""
    tooth_meshes = [m for k, m in scan_meshes.items() if k.startswith("tooth_") and len(m.vertices) > 0]
    if not tooth_meshes:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if len(tooth_meshes) >= 3:
        centroids = np.array([m.centroid for m in tooth_meshes], dtype=np.float64)
        teeth_mid = centroids.mean(axis=0)
        centered = centroids - teeth_mid
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        up = vh[-1]
        up = up / max(float(np.linalg.norm(up)), 1e-12)

        gum = scan_meshes.get("gum_00")
        if gum is not None and len(gum.vertices) > 0:
            if float(np.dot(up, teeth_mid - gum.centroid)) < 0.0:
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
) -> dict[str, Any]:
    """Build a tooth-local cylindrical envelope & 2D occlusal ceiling tree for `ios_crown`."""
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

    upper_mask = z >= h_rim[bins]
    if not np.any(upper_mask):
        upper_mask = np.ones(len(z), dtype=bool)
    xy_upper = np.column_stack([x[upper_mask], y[upper_mask]])
    z_upper = z[upper_mask]
    xy_tree = cKDTree(xy_upper)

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
        "r_rim": r_rim,
        "r_max": r_max,
        "xy_tree": xy_tree,
        "z_upper": z_upper,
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


def _query_occlusal_ceiling(env: dict[str, Any], pts_xy: np.ndarray) -> np.ndarray:
    k = min(8, len(env["z_upper"]))
    _, idxs = env["xy_tree"].query(pts_xy, k=k)
    if k == 1:
        return env["z_upper"][idxs]
    return np.percentile(env["z_upper"][idxs], 25, axis=1)


def _query_local_crown_radius(env: dict[str, Any], q_bins: np.ndarray, q_z: np.ndarray) -> np.ndarray:
    out = env["r_rim"][q_bins].copy()
    n_bins = env["n_bins"]
    for idx in range(len(q_bins)):
        b = int(q_bins[idx])
        zv = float(q_z[idx]) - 0.0015
        in_bin = (env["bins"] == b) & (env["z"] >= zv)
        if np.any(in_bin):
            out[idx] = float(np.max(env["r"][in_bin]))
        else:
            adj = (
                ((env["bins"] == b) | (env["bins"] == (b - 1) % n_bins) | (env["bins"] == (b + 1) % n_bins))
                & (env["z"] >= zv)
            )
            if np.any(adj):
                out[idx] = float(np.max(env["r"][adj]))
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
    inset: float = 0.0002,
) -> trimesh.Trimesh | None:
    """Extract aligned template roots strictly below the patient's local cervical rim."""
    env = _build_crown_envelope(ios_crown, ios_up)
    m = tpl_outer_aligned.copy()

    if style == "root_only":
        face_centers = m.vertices[m.faces].mean(axis=1)
        _, _, fc_z, _, fc_bins = _to_cylindrical(env, face_centers)
        keep_faces = fc_z <= (env["h_rim"][fc_bins] + 0.0004)
        sub = fast_submesh(m, keep_faces)
        if sub is None or len(sub.faces) < 20:
            return None
        m = sub

        vx, vy, vz, vr, vbins = _to_cylindrical(env, m.vertices)
        rim_z = env["h_rim"][vbins]
        rim_r = env["r_rim"][vbins]

        # Cap any top root-rim vertex strictly at h_rim + 0.4 mm (never poke above gumline)
        vz = np.minimum(vz, rim_z + 0.0004)

        # Tuck root collar inward inside the real IOS cervical rim
        w = np.clip((vz - (rim_z - 0.0020)) / 0.0020, 0.0, 1.0)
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


def clamp_dentin_inside_crown(
    dentin: trimesh.Trimesh,
    ios_crown: trimesh.Trimesh,
    ios_up: np.ndarray,
    enamel_margin: float = 0.0007,
) -> trimesh.Trimesh:
    """Clamp aligned dentin strictly inside the real IOS crown radially and below the occlusal ceiling."""
    m = dentin.copy()
    if len(m.vertices) == 0 or len(ios_crown.vertices) == 0:
        return m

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

        z_ceil = _query_occlusal_ceiling(env, np.column_stack([vx[above], vy[above]]))
        global_ceil = float(np.percentile(env["z"], 98)) - enamel_margin
        z_lim = np.minimum(z_ceil - enamel_margin, global_ceil)
        vz[above] = np.minimum(vz[above], z_lim)

    m.vertices = (
        env["origin"][None, :]
        + vx[:, None] * env["e1"][None, :]
        + vy[:, None] * env["e2"][None, :]
        + vz[:, None] * env["u"][None, :]
    )
    m.fix_normals()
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
) -> tuple[trimesh.Trimesh, float]:
    """Keep pulp chamber & canals safely inside both the IOS crown and dentin."""
    m = pulp.copy()
    if len(m.vertices) == 0 or len(ios_crown.vertices) == 0:
        return m, float("nan")

    env = _build_crown_envelope(ios_crown, ios_up)
    vx, vy, vz, vr, vbins = _to_cylindrical(env, m.vertices)
    rim_z = env["h_rim"][vbins]
    above = vz > (rim_z - 0.0010)
    if np.any(above):
        pulp_margin_r = max(min_margin + 0.0004, 0.0010)
        pulp_margin_z = max(min_margin + 0.0005, 0.0011)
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

        z_ceil = _query_occlusal_ceiling(env, np.column_stack([vx[above], vy[above]]))
        global_ceil = float(np.percentile(env["z"], 98)) - pulp_margin_z
        z_lim = np.minimum(z_ceil - pulp_margin_z, global_ceil)
        vz[above] = np.minimum(vz[above], z_lim)

        m.vertices = (
            env["origin"][None, :]
            + vx[:, None] * env["e1"][None, :]
            + vy[:, None] * env["e2"][None, :]
            + vz[:, None] * env["u"][None, :]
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
        c = m.centroid.copy()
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
            c = m.centroid.copy()
            m.vertices = (m.vertices - c) * 0.94 + c

    return m, min_d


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
        self.n_coarse = n_coarse
        self.n_fine = n_fine
        self.yaw_angles = yaw_angles

    def fuse_arch(
        self,
        scan_meshes: dict[str, trimesh.Trimesh],
        arch_type: str = "upper",
        input_in_meters: bool | None = None,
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

        ios_up = detect_ios_occlusal_axis(work_meshes)
        tpl_up = detect_template_crown_axis(self.template_dir, arch_type=arch_type)
        R_up = rotation_between_vectors(tpl_up, ios_up)

        names: list[str] = []
        ios_list: list[trimesh.Trimesh] = []
        tpl_outer_list: list[trimesh.Trimesh] = []
        tpl_dentin_list: list[trimesh.Trimesh | None] = []
        tpl_pulp_list: list[trimesh.Trimesh] = []
        T_pre_list: list[np.ndarray] = []
        init_scales: list[float] = []
        pivots: list[np.ndarray] = []
        src_fine_np: list[np.ndarray] = []
        tgt_fine_np: list[np.ndarray] = []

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

            tpl_outer = trimesh.load(str(op), force="mesh", process=False)
            tpl_dentin = trimesh.load(str(dp), force="mesh", process=False) if dp.exists() else None
            tpl_pulp = trimesh.load(str(pp), force="mesh", process=False)

            proj = tpl_outer.vertices @ tpl_up
            cutoff = float(proj.max() - self.crown_slice_ratio * (proj.max() - proj.min()))
            fc = tpl_outer.vertices[tpl_outer.faces].mean(axis=1)
            tpl_crown = fast_submesh(tpl_outer, (fc @ tpl_up) >= cutoff) or tpl_outer

            init_s = float(np.clip(
                np.linalg.norm(ios_mesh.extents) / max(float(np.linalg.norm(tpl_crown.extents)), 1e-8),
                0.80,
                1.25,
            ))
            pts_rot = (tpl_crown.vertices @ R_up.T) * init_s
            delta = ios_mesh.vertices.mean(axis=0) - pts_rot.mean(axis=0)
            delta_h = delta - np.dot(delta, ios_up) * ios_up
            t_pre = delta_h + (
                float(np.percentile(ios_mesh.vertices @ ios_up, 98))
                - float(np.percentile(pts_rot @ ios_up, 98))
            ) * ios_up

            T_pre = np.eye(4, dtype=np.float64)
            T_pre[:3, :3] = R_up * init_s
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
            init_scales.append(init_s)
            pivots.append(np.asarray(ios_mesh.centroid, dtype=np.float64))
            src_fine_np.append(s_pts)
            tgt_fine_np.append(t_pts)

        if not names:
            return dict(scan_meshes), {
                "applied": False,
                "reason": "no_matching_templates",
                "matched_teeth": [],
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "per_tooth": {},
            }

        T_count = len(names)
        K = self.yaw_angles
        src_fine = torch.tensor(np.stack(src_fine_np), device=self.device, dtype=torch.float32)
        tgt_fine = torch.tensor(np.stack(tgt_fine_np), device=self.device, dtype=torch.float32)
        pivots_t = torch.tensor(np.stack(pivots), device=self.device, dtype=torch.float32)
        ios_up_t = torch.tensor(ios_up, device=self.device, dtype=torch.float32)

        angles = torch.linspace(0, 2 * np.pi * (1 - 1 / K), K, device=self.device)
        ux, uy, uz = ios_up_t[0], ios_up_t[1], ios_up_t[2]
        K_skew = torch.tensor([[0, -uz, uy], [uz, 0, -ux], [-uy, ux, 0]], device=self.device, dtype=torch.float32)
        eye = torch.eye(3, device=self.device, dtype=torch.float32)
        R_yaws = (
            eye[None]
            + torch.sin(angles)[:, None, None] * K_skew[None]
            + (1 - torch.cos(angles))[:, None, None] * (K_skew @ K_skew)[None]
        )

        R_init_c = R_yaws.unsqueeze(0).expand(T_count, -1, -1, -1).reshape(T_count * K, 3, 3)
        piv_exp = pivots_t.unsqueeze(1).expand(-1, K, -1).reshape(T_count * K, 3)
        t_init_c = piv_exp - torch.bmm(R_init_c, piv_exp.unsqueeze(-1)).squeeze(-1)
        s_init_c = torch.ones(T_count * K, device=self.device, dtype=torch.float32)

        n_c = min(self.n_coarse, self.n_fine)
        src_c = src_fine[:, :n_c, :].unsqueeze(1).expand(-1, K, -1, -1).reshape(T_count * K, n_c, 3)
        tgt_c = tgt_fine[:, :n_c, :].unsqueeze(1).expand(-1, K, -1, -1).reshape(T_count * K, n_c, 3)

        R_c, t_c, s_c, fit_c, rmse_c = batched_icp_gpu(
            src_c, tgt_c, R_init_c, t_init_c, s_init_c, ios_up_t,
            max_dist=0.0032, iters=22, with_scaling=False,
        )
        score_c = fit_c - 180.0 * rmse_c
        best_k = score_c.view(T_count, K).argmax(dim=1)
        best_idx = torch.arange(T_count, device=self.device) * K + best_k

        R_rig, t_rig, s_rig, fit_rig, rmse_rig = batched_icp_gpu(
            src_fine, tgt_fine, R_c[best_idx], t_c[best_idx], s_c[best_idx], ios_up_t,
            max_dist=0.0020, iters=25, with_scaling=False,
        )
        R_scl, t_scl, s_scl, fit_scl, rmse_scl = batched_icp_gpu(
            src_fine, tgt_fine, R_rig, t_rig, s_rig, ios_up_t,
            max_dist=0.0018, iters=25, with_scaling=True,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        R_rig_np, t_rig_np = R_rig.cpu().numpy(), t_rig.cpu().numpy()
        R_scl_np, t_scl_np, s_scl_np = R_scl.cpu().numpy(), t_scl.cpu().numpy(), s_scl.cpu().numpy()
        fit_rig_np, rmse_rig_np = fit_rig.cpu().numpy(), rmse_rig.cpu().numpy()
        fit_scl_np, rmse_scl_np = fit_scl.cpu().numpy(), rmse_scl.cpu().numpy()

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

            tpl_outer.apply_transform(T_total)
            if tpl_dentin is not None:
                tpl_dentin.apply_transform(T_total)
                tpl_dentin = clamp_dentin_inside_crown(
                    tpl_dentin, ios_mesh, ios_up, enamel_margin=self.enamel_margin_m
                )

            tpl_pulp.apply_transform(T_total)
            tpl_pulp, min_d = enforce_pulp_clearance_gpu(
                tpl_pulp,
                ios_mesh,
                tgt_fine[idx],
                ios_up,
                min_margin=self.min_wall_margin_m,
                device=self.device,
                dentin=tpl_dentin,
            )

            if self.root_style == "replace_crown":
                fused_outer = tpl_outer
            elif self.root_style == "root_only":
                ext_root = build_lower_root_fast(tpl_outer, ios_mesh, ios_up, style="root_only")
                fused_outer = trimesh.util.concatenate([ios_mesh, ext_root]) if ext_root is not None else ios_mesh.copy()
            else:
                ext_root = build_lower_root_fast(tpl_outer, ios_mesh, ios_up, self.root_style)
                fc = ext_root.vertices[ext_root.faces].mean(axis=1)
                closest, d_to_ios, tri_ids = _nearest_surface_points(ios_mesh, fc)
                fn = _outward_face_normals(ios_mesh)
                ios_h = ios_mesh.vertices @ ios_up
                fc_h = fc @ ios_up
                gumline_h = float(np.percentile(ios_h, 8))
                crown_top_h = float(np.percentile(ios_h, 98)) - 0.0002
                signed_d = np.sum((fc - closest) * fn[tri_ids], axis=1)
                below_gum = fc_h < gumline_h
                inside_core = (signed_d < -0.0002) & (fc_h <= crown_top_h) & (d_to_ios > 0.0004)
                keep = below_gum | inside_core
                ext_only = fast_submesh(ext_root, keep) or ext_root
                fused_outer = trimesh.util.concatenate([ios_mesh, ext_only])

            output_meshes[name] = fused_outer
            if tpl_dentin is not None:
                output_meshes[f"{name}_dentin"] = tpl_dentin
            output_meshes[f"{name}_pulp"] = tpl_pulp

            per_tooth[name] = {
                "mode": mode_tag,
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
        summary = {
            "applied": bool(matched),
            "device": str(self.device),
            "template_dir": str(self.template_dir),
            "arch_type": arch_type,
            "matched_teeth": matched,
            "elapsed_seconds": round(elapsed_s, 3),
            "per_tooth": per_tooth,
        }
        return output_meshes, summary


def build_xray_plotly_figure(
    parts: list[dict[str, Any]],
    caries_teeth: set[int] | list[int] | None = None,
    title: str | None = None,
) -> Any:
    """Create an interactive translucent Plotly 3D figure showing gingiva, enamel+roots, dentin, and pulp."""
    import plotly.graph_objects as go

    caries_set = {int(x) for x in caries_teeth} if caries_teeth is not None else None
    traces: list[go.Mesh3d] = []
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

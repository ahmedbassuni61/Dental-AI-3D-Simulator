#!/usr/bin/env python3
"""Selective 3-Layer ToothFairy3 Template Extractor (Outer+Roots, Dentin, Pulp Cavity).

Downloads ONLY `dataset.json` and the minimal `labelsTr/ToothFairy3F_*.nii(.gz)`
segmentation masks needed to cover all 32 permanent FDI teeth (never `imagesTr/`
or the full dataset), extracts concentric 3-layer meshes in meters:
  - `tooth_{fdi}_outer.stl`  (enamel + root outer surface)
  - `tooth_{fdi}_dentin.stl` (anatomical inner dentin core)
  - `tooth_{fdi}_pulp.stl`   (pulp chamber + root canals)
along with `templates_meta.json` containing exact `upper_crown_axis` and
`lower_crown_axis` vectors for arch-aware runtime registration.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage

TARGET_FDI: list[int] = [q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)]
MIRROR_QUAD: dict[int, int] = {1: 2, 2: 1, 3: 4, 4: 3}
REPLACE_WITH: dict[str, str] = {
    "tooth_17": "tooth_16",
    "tooth_18": "tooth_16",
    "tooth_27": "tooth_26",
    "tooth_28": "tooth_26",
    "tooth_46": "tooth_47",  # ToothFairy3F_006 tooth_46 has a cavitated/missing crown splitting dentin into 2 roots
}
MIRROR_REPLACE: dict[str, str] = {
    "tooth_15": "tooth_25",  # ToothFairy3F_011 tooth_15 root is FOV-truncated (14.1mm vs 18.7mm on tooth_25)
    "tooth_36": "tooth_47",  # Contralateral clean intact mandibular molar (18.6mm outer, 10.1mm root canals)
}
DECIMATE_TARGETS: dict[str, int] = {
    "outer": 18000,
    "dentin": 12000,
    "pulp": 6000,
}


def pulp_bounds(fdi: int) -> tuple[int, int]:
    """Return (good_min, max_cap) pulp voxels by tooth type."""
    pos = fdi % 10
    if pos in (1, 2):
        return (200, 650)
    if pos in (3, 4, 5):
        return (350, 900)
    return (650, 1050)


def min_outer_voxels(fdi: int) -> int:
    """Return minimum outer tooth voxels to avoid truncated roots."""
    pos = fdi % 10
    if pos in (1, 2):
        return 6000
    if pos in (3, 4, 5):
        return 8000
    return 12000


def _load_nifti(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Load NIfTI volume, affine matrix (mm), and voxel spacing (mm)."""
    try:
        import nibabel as nib

        nii = nib.load(str(path))
        vol = np.asarray(nii.dataobj, dtype=np.int16)
        affine = np.asarray(nii.affine, dtype=np.float64)
        zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
        return vol, affine, zooms
    except ImportError:
        import SimpleITK as sitk

        img = sitk.ReadImage(str(path))
        vol_zyx = sitk.GetArrayFromImage(img).astype(np.int16)
        vol = np.transpose(vol_zyx, (2, 1, 0))
        spacing = np.asarray(img.GetSpacing(), dtype=np.float64)
        direction = np.asarray(img.GetDirection(), dtype=np.float64).reshape(3, 3)
        origin = np.asarray(img.GetOrigin(), dtype=np.float64)
        # Convert ITK LPS -> RAS affine
        lps_to_ras = np.diag([-1.0, -1.0, 1.0])
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = lps_to_ras @ (direction * spacing[None, :])
        affine[:3, 3] = lps_to_ras @ origin
        zooms = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
        return vol, affine, zooms


def _extract_isosurface(padded_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract surface vertices (in padded voxel coordinates) and faces.

    Uses `skimage.measure.marching_cubes` when installed, falling back to a
    vectorized pure-NumPy boundary-voxel surface extractor otherwise.
    """
    try:
        from skimage.measure import marching_cubes

        verts_local, faces, _, _ = marching_cubes(padded_mask.astype(np.float32), level=0.5)
        return np.asarray(verts_local, dtype=np.float64), np.asarray(faces, dtype=np.int64), False
    except ImportError:
        pass

    mask = np.asarray(padded_mask, dtype=bool)
    nx, ny, nz = mask.shape
    ny1, nz1 = ny + 1, nz + 1

    def _vid(cx: np.ndarray, cy: np.ndarray, cz: np.ndarray) -> np.ndarray:
        return (cx * ny1 + cy) * nz1 + cz

    tri_chunks: list[np.ndarray] = []
    # Exposed boundary faces between True voxels and False neighbors
    face_specs = [
        # (slice_cond, dx, dy, dz, corners offsets [(ox,oy,oz) x 4])
        (mask[:-1, :, :] & ~mask[1:, :, :], 0, 0, 0, ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        (mask[1:, :, :] & ~mask[:-1, :, :], 1, 0, 0, ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        (mask[:, :-1, :] & ~mask[:, 1:, :], 0, 0, 0, ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        (mask[:, 1:, :] & ~mask[:, :-1, :], 0, 1, 0, ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        (mask[:, :, :-1] & ~mask[:, :, 1:], 0, 0, 0, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
        (mask[:, :, 1:] & ~mask[:, :, :-1], 0, 0, 1, ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    ]

    for cond, sx, sy, sz, quad in face_specs:
        ix, iy, iz = np.nonzero(cond)
        if len(ix) == 0:
            continue
        vx, vy, vz = ix + sx, iy + sy, iz + sz
        c0 = _vid(vx + quad[0][0], vy + quad[0][1], vz + quad[0][2])
        c1 = _vid(vx + quad[1][0], vy + quad[1][1], vz + quad[1][2])
        c2 = _vid(vx + quad[2][0], vy + quad[2][1], vz + quad[2][2])
        c3 = _vid(vx + quad[3][0], vy + quad[3][1], vz + quad[3][2])
        tri_chunks.append(np.column_stack([c0, c1, c2]))
        tri_chunks.append(np.column_stack([c0, c2, c3]))

    if not tri_chunks:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), True

    all_tris = np.vstack(tri_chunks)
    uniq_ids, inv = np.unique(all_tris, return_inverse=True)
    faces = inv.reshape(-1, 3)

    cx = uniq_ids // (ny1 * nz1)
    rem = uniq_ids % (ny1 * nz1)
    cy = rem // nz1
    cz = rem % nz1
    verts_local = np.column_stack([cx, cy, cz]).astype(np.float64) - 0.5
    return verts_local, faces, True


def _taubin_smooth_safe(
    mesh: trimesh.Trimesh,
    lamb: float = 0.5,
    nu: float = 0.53,
    iterations: int = 12,
) -> None:
    """Zero-drift Taubin smoothing using exact degree-normalized adjacency and centered vertices."""
    n_verts = len(mesh.vertices)
    if n_verts < 4 or len(mesh.faces) == 0 or iterations <= 0:
        return

    from scipy import sparse

    faces = np.asarray(mesh.faces, dtype=np.int64)
    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
        faces[:, [1, 0]],
        faces[:, [2, 1]],
        faces[:, [0, 2]],
    ])
    edges = edges[edges[:, 0] != edges[:, 1]]
    if len(edges) == 0:
        return

    # Deduplicate directed edges so non-manifold/duplicate triangles never skew weights
    edge_keys = edges[:, 0] * n_verts + edges[:, 1]
    _, uniq_idx = np.unique(edge_keys, return_index=True)
    edges = edges[uniq_idx]

    row_idx = edges[:, 0]
    col_idx = edges[:, 1]
    deg = np.bincount(row_idx, minlength=n_verts).astype(np.float64)

    # Isolated vertices stay fixed via self-loop weight 1.0
    isolated = np.nonzero(deg == 0)[0]
    if len(isolated) > 0:
        row_idx = np.concatenate([row_idx, isolated])
        col_idx = np.concatenate([col_idx, isolated])
        deg[isolated] = 1.0

    weights = 1.0 / deg[row_idx]
    A = sparse.coo_matrix((weights, (row_idx, col_idx)), shape=(n_verts, n_verts)).tocsr()

    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    center = verts.mean(axis=0)
    verts -= center
    for idx in range(iterations):
        dot = A.dot(verts) - verts
        if idx % 2 == 0:
            verts += lamb * dot
        else:
            verts -= nu * dot
    verts += center
    mesh.vertices = verts


def _smooth_voxel_surface_sdf(
    verts_local: np.ndarray,
    padded_mask: np.ndarray,
    sigma: float = 0.65,
    steps: int = 5,
    max_disp: float = 0.55,
) -> np.ndarray:
    """Project stepped voxel-cube vertices onto the smooth Gaussian-filtered SDF zero-isosurface."""
    if len(verts_local) == 0 or sigma <= 0.0 or steps <= 0:
        return verts_local

    dist_in = ndimage.distance_transform_edt(padded_mask).astype(np.float32)
    dist_out = ndimage.distance_transform_edt(~padded_mask).astype(np.float32)
    sdf = dist_in - dist_out
    sdf = ndimage.gaussian_filter(sdf, sigma=float(sigma))
    gx, gy, gz = np.gradient(sdf)

    v = np.asarray(verts_local, dtype=np.float64).copy()
    for _ in range(steps):
        coords = v.T
        val = ndimage.map_coordinates(sdf, coords, order=1, mode="nearest")
        grad = np.column_stack([
            ndimage.map_coordinates(gx, coords, order=1, mode="nearest"),
            ndimage.map_coordinates(gy, coords, order=1, mode="nearest"),
            ndimage.map_coordinates(gz, coords, order=1, mode="nearest"),
        ])
        g2 = np.sum(grad * grad, axis=1) + 1e-6
        step = np.clip(val / g2, -0.35, 0.35)
        v = v - 0.7 * step[:, None] * grad

        delta = v - verts_local
        norms = np.linalg.norm(delta, axis=1)
        over = norms > max_disp
        if np.any(over):
            v[over] = verts_local[over] + delta[over] * (max_disp / norms[over])[:, None]

    return v


def _mask_to_mesh_meters(
    sub_mask: np.ndarray,
    lo_offset: np.ndarray,
    affine_mm: np.ndarray,
    smooth_iters: int = 28,
    keep_largest_only: bool = True,
    sdf_sigma: float = 0.65,
) -> trimesh.Trimesh | None:
    """Extract a smoothed trimesh in meters from a cropped binary mask."""
    if int(sub_mask.sum()) < 25:
        return None
    pad_w = 2
    padded = np.pad(sub_mask.astype(bool), pad_width=pad_w, mode="constant")
    verts_local, faces, used_voxel_surface = _extract_isosurface(padded)
    if len(faces) == 0:
        return None
    if used_voxel_surface:
        verts_local = _smooth_voxel_surface_sdf(
            verts_local,
            padded,
            sigma=sdf_sigma,
            steps=5,
            max_disp=0.55,
        )
    verts_vox = verts_local - float(pad_w) + lo_offset[None, :]
    verts_h = np.hstack([verts_vox, np.ones((len(verts_vox), 1), dtype=np.float64)])
    verts_m = (verts_h @ affine_mm.T)[:, :3] * 0.001

    mesh = trimesh.Trimesh(vertices=verts_m, faces=faces, process=True)
    if np.linalg.det(affine_mm[:3, :3]) < 0:
        mesh.invert()

    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        if keep_largest_only:
            mesh = max(parts, key=lambda m: len(m.faces))
        else:
            kept = [p for p in parts if len(p.faces) >= 25]
            if len(kept) == 1:
                mesh = kept[0]
            elif len(kept) > 1:
                mesh = trimesh.util.concatenate(kept)
            else:
                mesh = max(parts, key=lambda m: len(m.faces))

    effective_smooth = max(smooth_iters, 32) if (used_voxel_surface and smooth_iters > 0) else smooth_iters
    if effective_smooth > 0 and len(mesh.vertices) > 10:
        _taubin_smooth_safe(mesh, lamb=0.5, nu=0.53, iterations=effective_smooth)
    mesh.fix_normals()
    return mesh


def _extract_dentin_mask(
    sub_outer: np.ndarray,
    sub_pulp: np.ndarray,
    affine_mm: np.ndarray,
    zooms_mm: tuple[float, float, float],
    arch_crown_axis: np.ndarray,
) -> np.ndarray:
    """Compute anatomical dentin mask via 3D Euclidean distance transform from outer surface."""
    d_mm = ndimage.distance_transform_edt(sub_outer, sampling=zooms_mm)

    coords = np.argwhere(sub_outer)
    phys_dirs = (coords @ affine_mm[:3, :3].T) @ arch_crown_axis
    p_min = float(phys_dirs.min())
    p_span = max(float(phys_dirs.max() - p_min), 1e-6)
    h_vals = (phys_dirs - p_min) / p_span

    # Root cementum (<=0.55): 0.35 mm -> cervical ramp -> crown enamel (>=0.72): 1.10..1.35 mm
    t_vals = np.empty_like(h_vals, dtype=np.float32)
    root_mask = h_vals <= 0.55
    ramp_mask = (h_vals > 0.55) & (h_vals < 0.72)
    crown_mask = h_vals >= 0.72

    t_vals[root_mask] = 0.35
    t_vals[ramp_mask] = 0.35 + ((h_vals[ramp_mask] - 0.55) / 0.17) * (1.10 - 0.35)
    t_vals[crown_mask] = 1.10 + 0.25 * ((h_vals[crown_mask] - 0.72) / 0.28)

    t_grid = np.zeros(sub_outer.shape, dtype=np.float32)
    t_grid[coords[:, 0], coords[:, 1], coords[:, 2]] = t_vals

    pulp_guard = ndimage.binary_dilation(sub_pulp, iterations=1) & sub_outer & (d_mm >= 0.30)
    dentin_mask = (sub_outer & (d_mm >= t_grid)) | pulp_guard | sub_pulp
    return dentin_mask.astype(bool)


def _decimate_mesh(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Quadric-decimate mesh via Open3D (with pyfqmr fallback)."""
    if len(mesh.faces) <= target_faces:
        return mesh
    try:
        import open3d as o3d

        o3d_m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(mesh.vertices),
            o3d.utility.Vector3iVector(mesh.faces),
        )
        o3d_m.remove_duplicated_vertices()
        o3d_m.remove_duplicated_triangles()
        o3d_m = o3d_m.simplify_quadric_decimation(target_number_of_triangles=target_faces)
        out = trimesh.Trimesh(
            vertices=np.asarray(o3d_m.vertices, dtype=np.float64),
            faces=np.asarray(o3d_m.triangles, dtype=np.int64),
            process=True,
        )
        out.fix_normals()
        if len(out.faces) > 0:
            return out
    except Exception:
        pass

    try:
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(mesh.vertices, mesh.faces)
        simplifier.simplify_mesh(target_count=target_faces, aggressiveness=7, preserve_border=True)
        v_dec, f_dec, _ = simplifier.getMesh()
        out = trimesh.Trimesh(
            vertices=np.asarray(v_dec, dtype=np.float64),
            faces=np.asarray(f_dec, dtype=np.int64),
            process=True,
        )
        out.fix_normals()
        if len(out.faces) > 0:
            return out
    except Exception:
        pass

    return mesh


def _compute_arch_axis_vote(
    vol: np.ndarray,
    affine_mm: np.ndarray,
    jaw_label: int,
    fdi_lo: int,
    fdi_hi: int,
) -> np.ndarray | None:
    """Compute pure vertical crown-pointing unit vector from anterior teeth or jaw-to-teeth Z sign."""
    # Prefer direct anterior crown-vs-root span along the vertical axis (no sagittal +Y bias)
    anteriors = [fdi_lo, fdi_lo + 1, fdi_lo + 2, fdi_lo + 10, fdi_lo + 11, fdi_lo + 12]
    hi_spans, lo_spans, ext_votes = [], [], []
    for fdi in anteriors:
        pts = np.argwhere(vol == fdi)
        if len(pts) < 100:
            continue
        mm = (np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)]) @ affine_mm.T)[:, :3]
        ext = np.ptp(mm, axis=0)
        ext_votes.append(ext)
        ax = int(np.argmax(ext))
        other = [a for a in range(3) if a != ax]
        h = mm[:, ax]
        h_min, span = float(h.min()), max(float(h.max() - h.min()), 1e-6)
        hi = mm[(h >= h_min + 0.65 * span) & (h <= h_min + 0.90 * span)][:, other]
        lo = mm[(h >= h_min + 0.10 * span) & (h <= h_min + 0.35 * span)][:, other]
        if len(hi) > 10 and len(lo) > 10:
            hi_spans.append(float(np.linalg.norm(np.ptp(hi, axis=0))))
            lo_spans.append(float(np.linalg.norm(np.ptp(lo, axis=0))))

    if ext_votes and hi_spans and lo_spans:
        ax = int(np.argmax(np.mean(ext_votes, axis=0)))
        vec = np.zeros(3, dtype=np.float64)
        vec[ax] = 1.0 if np.mean(hi_spans) >= np.mean(lo_spans) else -1.0
        return vec

    jaw_coords = np.argwhere(vol == jaw_label)
    teeth_coords = np.argwhere((vol >= fdi_lo) & (vol <= fdi_hi))
    if len(jaw_coords) == 0 or len(teeth_coords) == 0:
        return None
    jaw_m = (np.append(jaw_coords.mean(axis=0), 1.0) @ affine_mm.T)[:3]
    teeth_m = (np.append(teeth_coords.mean(axis=0), 1.0) @ affine_mm.T)[:3]
    vec = np.zeros(3, dtype=np.float64)
    vec[2] = 1.0 if (teeth_m[2] - jaw_m[2]) >= 0.0 else -1.0
    return vec


def _detect_arch_axis_from_stls(template_dir: Path, fdis: tuple[int, ...], default_sign: float) -> np.ndarray:
    """Compute pure axis-aligned crown-pointing unit vector from extracted anterior STLs."""
    anteriors = [
        trimesh.load(str(template_dir / f"tooth_{fdi}_outer.stl"), force="mesh", process=False)
        for fdi in fdis
        if (template_dir / f"tooth_{fdi}_outer.stl").exists()
    ]
    if not anteriors:
        return np.array([0.0, 0.0, default_sign], dtype=np.float64)

    axis = int(np.argmax(np.mean([m.extents for m in anteriors], axis=0)))
    other = [a for a in range(3) if a != axis]
    hi_s, lo_s = [], []
    for m in anteriors:
        h = m.vertices[:, axis]
        h_min, span = float(h.min()), max(float(h.max() - h.min()), 1e-8)
        hi = m.vertices[(h >= h_min + 0.65 * span) & (h <= h_min + 0.90 * span)][:, other]
        lo = m.vertices[(h >= h_min + 0.10 * span) & (h <= h_min + 0.35 * span)][:, other]
        if len(hi) > 10 and len(lo) > 10:
            hi_s.append(float(np.linalg.norm(np.ptp(hi, axis=0))))
            lo_s.append(float(np.linalg.norm(np.ptp(lo, axis=0))))

    sign = default_sign if not hi_s else (1.0 if np.mean(hi_s) >= np.mean(lo_s) else -1.0)
    up = np.zeros(3, dtype=np.float64)
    up[axis] = sign
    return up


def _download_selective_file(dataset: str, rel_path: str, cache_dir: Path) -> str:
    """Selectively fetch a single dataset file via kagglehub or Kaggle public REST API."""
    try:
        import kagglehub

        return kagglehub.dataset_download(dataset, path=rel_path)
    except ImportError:
        pass

    import requests

    target_path = cache_dir / rel_path
    if target_path.exists() and target_path.stat().st_size > 0:
        return str(target_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    encoded_rel = urllib.parse.quote(rel_path, safe="")
    url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset}/{encoded_rel}"
    part_path = target_path.with_suffix(target_path.suffix + ".part")

    with requests.get(url, stream=True, timeout=180, allow_redirects=True) as resp:
        if resp.status_code == 404:
            raise FileNotFoundError(f"Remote dataset file not found (404): {rel_path}")
        resp.raise_for_status()
        with open(part_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    with open(part_path, "rb") as f:
        magic = f.read(2)

    if magic == b"PK":
        with zipfile.ZipFile(part_path, "r") as zf:
            members = zf.namelist()
            match = next((m for m in members if m == rel_path or m.endswith("/" + rel_path)), members[0])
            with zf.open(match) as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        part_path.unlink(missing_ok=True)
    else:
        part_path.replace(target_path)

    return str(target_path)


def build_templates(
    output_dir: Path,
    cache_dir: Path,
    dataset: str = "sadhvikbathini/toothfairy3-small",
    max_cases: int = 15,
    cleanup_cache: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Selectively fetch ToothFairy3 label masks and build 96 3-layer STL templates."""
    meta_path = output_dir / "templates_meta.json"
    if not force and meta_path.exists():
        existing_stls = [
            output_dir / f"tooth_{fdi}_{suffix}.stl"
            for fdi in TARGET_FDI
            for suffix in ("outer", "dentin", "pulp")
        ]
        if all(p.exists() and p.stat().st_size > 0 for p in existing_stls):
            print(f"[TF3 Prep] All 96 templates + metadata already present in {output_dir}. Skipping.")
            return json.loads(meta_path.read_text(encoding="utf-8"))

    # CRITICAL: set KAGGLEHUB_CACHE before importing kagglehub so $HOME/.cache is never used
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(cache_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TF3 Prep] Fetching dataset.json from {dataset} into cache {cache_dir}...")
    json_path = _download_selective_file(dataset, "dataset.json", cache_dir)
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    print(f"[TF3 Prep] Loaded dataset.json ({len(meta.get('labels', {}))} labels).")

    best_found: dict[int, tuple[int, int, str]] = {}
    upper_votes: list[np.ndarray] = []
    lower_votes: list[np.ndarray] = []
    # Arch-centered CBCT centroids in meters collected per case for arch layout & fallback alignment
    arch_centroid_samples: dict[int, list[np.ndarray]] = {fdi: [] for fdi in TARGET_FDI}

    for idx in range(1, max_cases + 1):
        if all(
            fdi in best_found
            and best_found[fdi][0] >= pulp_bounds(fdi)[0]
            and best_found[fdi][1] >= min_outer_voxels(fdi)
            for fdi in TARGET_FDI
        ):
            print(f"[TF3 Prep] All {len(TARGET_FDI)} teeth met quality bounds; stopping early at case {idx - 1}.")
            break

        case_id = f"ToothFairy3F_{idx:03d}"
        lp: str | None = None
        for ext in (".nii", ".nii.gz"):
            try:
                lp = _download_selective_file(dataset, f"labelsTr/{case_id}{ext}", cache_dir)
                break
            except Exception:
                lp = None
        if lp is None:
            print(f"[TF3 Prep] {case_id}: label file unavailable, skipping.")
            continue

        vol, affine, zooms = _load_nifti(Path(lp))
        present = set(np.unique(vol).tolist())

        if len(upper_votes) < 5:
            uv = _compute_arch_axis_vote(vol, affine, jaw_label=2, fdi_lo=11, fdi_hi=28)
            if uv is not None:
                upper_votes.append(uv)
        if len(lower_votes) < 5:
            lv = _compute_arch_axis_vote(vol, affine, jaw_label=1, fdi_lo=31, fdi_hi=48)
            if lv is not None:
                lower_votes.append(lv)

        case_upper_axis = (
            (np.mean(upper_votes, axis=0) / max(float(np.linalg.norm(np.mean(upper_votes, axis=0))), 1e-8))
            if upper_votes
            else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        case_lower_axis = (
            (np.mean(lower_votes, axis=0) / max(float(np.linalg.norm(np.mean(lower_votes, axis=0))), 1e-8))
            if lower_votes
            else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        )

        # Record arch-centered CBCT centroids (in meters) for present upper/lower teeth
        for arch_lo, arch_hi in ((11, 28), (31, 48)):
            case_c: dict[int, np.ndarray] = {}
            for fdi in range(arch_lo, arch_hi + 1):
                if (fdi % 10) == 0 or (fdi % 10) > 8:
                    continue
                t_vox = np.argwhere((vol == fdi) | (vol == (100 + fdi)))
                if len(t_vox) < 200:
                    continue
                vox_h = np.hstack([t_vox, np.ones((len(t_vox), 1), dtype=np.float64)])
                pts_m = (vox_h @ affine.T)[:, :3] * 0.001
                case_c[fdi] = pts_m.mean(axis=0)
            if len(case_c) >= 4:
                arch_center = np.mean(np.stack(list(case_c.values()), axis=0), axis=0)
                for fdi, c_val in case_c.items():
                    if fdi in arch_centroid_samples:
                        arch_centroid_samples[fdi].append(c_val - arch_center)

        updated: list[str] = []
        for fdi in TARGET_FDI:
            tid = fdi
            pid = 100 + fdi
            if tid not in present or pid not in present:
                continue

            _, hi_pulp = pulp_bounds(fdi)
            pulp_mask = vol == pid
            pulp_vox = int(pulp_mask.sum())
            if pulp_vox < 50 or pulp_vox > hi_pulp:
                continue

            outer_mask = (vol == tid) | pulp_mask
            outer_vox = int(outer_mask.sum())
            if outer_vox < min_outer_voxels(fdi):
                continue

            prev = best_found.get(fdi)
            if prev is not None and pulp_vox <= prev[0]:
                continue

            coords = np.argwhere(outer_mask)
            # Skip teeth clipped by the top/bottom CBCT FOV boundary (truncated root apex)
            if int(coords[:, 2].min()) <= 0 or int(coords[:, 2].max()) >= (outer_mask.shape[2] - 1):
                continue
            lo = np.maximum(coords.min(axis=0) - 2, 0)
            hi = np.minimum(coords.max(axis=0) + 3, outer_mask.shape)

            sub_outer = outer_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            sub_pulp = pulp_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            arch_axis = case_upper_axis if (fdi // 10) in (1, 2) else case_lower_axis
            sub_dentin = _extract_dentin_mask(sub_outer, sub_pulp, affine, zooms, arch_axis)

            outer_mesh = _mask_to_mesh_meters(sub_outer, lo, affine, smooth_iters=40, keep_largest_only=True, sdf_sigma=0.75)
            dentin_mesh = _mask_to_mesh_meters(sub_dentin, lo, affine, smooth_iters=36, keep_largest_only=True, sdf_sigma=0.65)
            pulp_mesh = _mask_to_mesh_meters(sub_pulp, lo, affine, smooth_iters=24, keep_largest_only=True, sdf_sigma=0.35)

            if outer_mesh is None or dentin_mesh is None or pulp_mesh is None:
                continue

            # Center all three concentric layers by the EXACT same outer centroid
            shift = outer_mesh.centroid.copy()
            outer_mesh.apply_translation(-shift)
            dentin_mesh.apply_translation(-shift)
            pulp_mesh.apply_translation(-shift)

            outer_mesh.export(str(raw_dir / f"tooth_{fdi}_outer.stl"))
            dentin_mesh.export(str(raw_dir / f"tooth_{fdi}_dentin.stl"))
            pulp_mesh.export(str(raw_dir / f"tooth_{fdi}_pulp.stl"))

            best_found[fdi] = (pulp_vox, outer_vox, case_id)
            updated.append(f"{fdi}({pulp_vox}v)")

        print(f"[TF3 Prep] {case_id}: updated {len(updated):2d} teeth -> {', '.join(updated) if updated else '-'}")
        del vol
        gc.collect()

    # Contralateral mirroring for any missing teeth (1x <-> 2x, 3x <-> 4x)
    for fdi in TARGET_FDI:
        if fdi in best_found:
            continue
        twin = MIRROR_QUAD[fdi // 10] * 10 + (fdi % 10)
        if twin not in best_found:
            continue
        for suffix in ("outer", "dentin", "pulp"):
            m = trimesh.load(str(raw_dir / f"tooth_{twin}_{suffix}.stl"), force="mesh", process=False)
            m.vertices[:, 0] *= -1.0
            m.invert()
            m.fix_normals()
            m.export(str(raw_dir / f"tooth_{fdi}_{suffix}.stl"))
        best_found[fdi] = (best_found[twin][0], best_found[twin][1], f"mirrored_{twin}")
        print(f"[TF3 Prep] Mirrored missing tooth_{fdi} from tooth_{twin} (outer, dentin, pulp)")

    missing = [fdi for fdi in TARGET_FDI if fdi not in best_found]
    if missing:
        raise RuntimeError(f"Failed to extract/mirror all 32 FDI teeth; missing: {missing}")

    # Decimate into final output_dir with clean molar & mirrored-root replacements
    face_counts: dict[str, int] = {}
    tooth_sources: dict[str, str] = {}
    for fdi in TARGET_FDI:
        stem = f"tooth_{fdi}"
        mirror_src = MIRROR_REPLACE.get(stem)
        src_stem = mirror_src if mirror_src is not None else REPLACE_WITH.get(stem, stem)
        src_tag = best_found[fdi][2]
        if mirror_src is not None:
            src_tag = f"mirrored_{mirror_src.split('_')[1]}({best_found[int(mirror_src.split('_')[1])][2]})"
        elif src_stem != stem:
            src_tag = f"{src_stem}({best_found[int(src_stem.split('_')[1])][2]})"
        tooth_sources[stem] = src_tag

        for suffix, target_faces in DECIMATE_TARGETS.items():
            src_path = raw_dir / f"{src_stem}_{suffix}.stl"
            dst_path = output_dir / f"{stem}_{suffix}.stl"
            mesh = trimesh.load(str(src_path), force="mesh", process=True)
            if mirror_src is not None:
                mesh.vertices[:, 0] *= -1.0
                mesh.invert()
                mesh.fix_normals()
            dec = _decimate_mesh(mesh, target_faces)
            if len(dec.vertices) > 10:
                _taubin_smooth_safe(dec, lamb=0.5, nu=0.53, iterations=12 if suffix != "pulp" else 6)
                dec.fix_normals()
            dec.export(str(dst_path))
            face_counts[f"{stem}_{suffix}.stl"] = int(len(dec.faces))

    upper_axis = _detect_arch_axis_from_stls(output_dir, (11, 12, 13, 21, 22, 23), default_sign=1.0)
    lower_axis = _detect_arch_axis_from_stls(output_dir, (31, 32, 33, 41, 42, 43), default_sign=-1.0)
    if float(np.dot(upper_axis, lower_axis)) > -0.9:
        lower_axis = -upper_axis

    cbct_centroids_m: dict[str, list[float]] = {}
    for fdi in TARGET_FDI:
        samples = arch_centroid_samples.get(fdi, [])
        if samples:
            med_c = np.median(np.stack(samples, axis=0), axis=0)
            cbct_centroids_m[f"tooth_{fdi}"] = [round(float(v), 6) for v in med_c]
    # Fill missing centroids by mirroring contralateral quadrant in X or shifting 3rd molar
    for fdi in TARGET_FDI:
        key = f"tooth_{fdi}"
        if key in cbct_centroids_m:
            continue
        twin = MIRROR_QUAD[fdi // 10] * 10 + (fdi % 10)
        twin_key = f"tooth_{twin}"
        if twin_key in cbct_centroids_m:
            c = cbct_centroids_m[twin_key]
            cbct_centroids_m[key] = [round(-c[0], 6), round(c[1], 6), round(c[2], 6)]
        elif (fdi % 10) == 8 and f"tooth_{fdi - 1}" in cbct_centroids_m:
            prev_c = np.asarray(cbct_centroids_m[f"tooth_{fdi - 1}"], dtype=np.float64)
            shift_y = -0.009 if prev_c[1] < 0 else 0.009
            cbct_centroids_m[key] = [round(float(prev_c[0]), 6), round(float(prev_c[1] + shift_y), 6), round(float(prev_c[2]), 6)]

    out_meta = {
        "dataset": dataset,
        "layers": ["outer", "dentin", "pulp"],
        "units": "meters",
        "upper_crown_axis": [float(x) for x in upper_axis],
        "lower_crown_axis": [float(x) for x in lower_axis],
        "cbct_centroids_m": cbct_centroids_m,
        "tooth_sources": tooth_sources,
        "face_counts": face_counts,
    }
    meta_path.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")

    # Verify all 96 STLs exist and are non-empty before removing cache
    expected_files = [
        output_dir / f"tooth_{fdi}_{suffix}.stl"
        for fdi in TARGET_FDI
        for suffix in ("outer", "dentin", "pulp")
    ]
    missing_out = [p.name for p in expected_files if not p.exists() or p.stat().st_size == 0]
    if missing_out:
        raise RuntimeError(f"Output verification failed; missing/empty STLs: {missing_out}")

    if cleanup_cache:
        if raw_dir.exists():
            shutil.rmtree(raw_dir, ignore_errors=True)
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"[TF3 Prep] Cleaned temporary raw staging & cache dir: {cache_dir}")

    print(f"[TF3 Prep] Successfully generated 96 3-layer STLs + templates_meta.json in {output_dir}")
    return out_meta


def _synthetic_arch_centroids_m(arch_type: str) -> dict[str, list[float]]:
    """Fallback horseshoe arch layout in meters if CBCT centroids were not recorded."""
    quads = (1, 2) if arch_type == "upper" else (4, 3)
    out: dict[str, list[float]] = {}
    for q_idx, q in enumerate(quads):
        side = -1.0 if q_idx == 0 else 1.0
        for t in range(1, 9):
            angle = (t - 0.5) / 8.0 * (np.pi * 0.52)
            x = side * 0.026 * np.sin(angle)
            y = -0.032 * np.cos(angle)
            out[f"tooth_{q}{t}"] = [float(x), float(y), 0.0]
    return out


def annotate_template_landmarks(
    output_dir: Path,
    landmarks_ckpt: str | Path | None = None,
    device: str = "cuda:0",
    crown_slice_ratio: float = 0.48,
) -> dict[str, Any]:
    """Assemble crown-only upper/lower ToothFairy3 arches and predict 3DTeethLand template landmarks."""
    import sys

    repo_root = Path(__file__).resolve().parent.parent.parent
    src_dir = repo_root / "src"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from dinodental.surface3d.landmarks import ToothLandmarkDetector

    meta_path = output_dir / "templates_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    cbct_centroids = meta.get("cbct_centroids_m", {})

    detector = ToothLandmarkDetector(ckpt_path=landmarks_ckpt, device=device)
    template_landmarks: dict[str, dict[str, Any]] = {}

    for arch_type, quads, axis_key, default_axis in (
        ("upper", (1, 2), "upper_crown_axis", [0.0, 0.0, 1.0]),
        ("lower", (3, 4), "lower_crown_axis", [0.0, 0.0, -1.0]),
    ):
        crown_axis = np.asarray(meta.get(axis_key, default_axis), dtype=np.float64)
        crown_axis = crown_axis / max(float(np.linalg.norm(crown_axis)), 1e-12)
        arch_centroids = dict(cbct_centroids)
        if not any(f"tooth_{q}1" in arch_centroids for q in quads):
            arch_centroids.update(_synthetic_arch_centroids_m(arch_type))

        crown_meshes: list[trimesh.Trimesh] = []
        vertex_labels: list[np.ndarray] = []
        used_offsets: dict[str, np.ndarray] = {}

        for q in quads:
            for t in range(1, 9):
                fdi = q * 10 + t
                key = f"tooth_{fdi}"
                stl_path = output_dir / f"{key}_outer.stl"
                if not stl_path.exists():
                    continue
                m = trimesh.load(str(stl_path), force="mesh", process=True)
                if len(m.vertices) == 0 or len(m.faces) == 0:
                    continue

                # Keep occlusal crown only so full-height roots do not skew 3DTeethLand proposals
                proj = np.asarray(m.vertices, dtype=np.float64) @ crown_axis
                cutoff = float(proj.max() - crown_slice_ratio * (proj.max() - proj.min()))
                fc = np.asarray(m.vertices[m.faces], dtype=np.float64).mean(axis=1)
                keep_f = (fc @ crown_axis) >= cutoff
                faces_kept = m.faces[keep_f]
                if len(faces_kept) < 30:
                    crown_m = m.copy()
                else:
                    uniq, inv = np.unique(faces_kept, return_inverse=True)
                    crown_m = trimesh.Trimesh(
                        vertices=m.vertices[uniq],
                        faces=inv.reshape(-1, 3),
                        process=False,
                    )

                offset = np.asarray(arch_centroids.get(key, [0.0, 0.0, 0.0]), dtype=np.float64)
                crown_m.apply_translation(offset)
                used_offsets[key] = offset
                crown_meshes.append(crown_m)
                vertex_labels.append(np.full(len(crown_m.vertices), fdi, dtype=np.int64))

        if not crown_meshes:
            continue

        arch_mesh = trimesh.util.concatenate(crown_meshes)
        all_labels = np.concatenate(vertex_labels, axis=0)
        pred = detector.predict(arch_mesh, all_labels, arch_type=arch_type, input_in_meters=True)
        if pred is None:
            print(f"[TF3 Prep] WARNING: landmark prediction unavailable for {arch_type} templates.")
            continue

        for key, t_data in pred.get("per_tooth", {}).items():
            offset = used_offsets.get(key)
            if offset is None:
                continue
            local_entry: dict[str, Any] = {"fdi": int(t_data["fdi"])}
            for cls_name, val in t_data.items():
                if cls_name == "fdi":
                    continue
                if cls_name == "Cusp":
                    local_entry["Cusp"] = [
                        [round(float(c[i] - offset[i]), 6) for i in range(3)]
                        for c in val
                    ]
                else:
                    local_entry[cls_name] = [
                        round(float(val[i] - offset[i]), 6) for i in range(3)
                    ]
            template_landmarks[key] = local_entry

        prefixes = ("tooth_1", "tooth_2") if arch_type == "upper" else ("tooth_3", "tooth_4")
        n_ann = sum(1 for k in template_landmarks if k.startswith(prefixes))
        print(f"[TF3 Prep] Annotated {arch_type} template landmarks for {n_ann} teeth.")

    if template_landmarks:
        meta["template_landmarks"] = template_landmarks
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[TF3 Prep] Saved template_landmarks ({len(template_landmarks)} teeth) to {meta_path}")
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build selective 3-layer ToothFairy3 templates.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/scratch/alexgp008/toothfairy3_templates"),
        help="Destination directory for decimated 3-layer STL templates.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/scratch/alexgp008/.tf3_cache"),
        help="Temporary kagglehub cache directory inside /scratch.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sadhvikbathini/toothfairy3-small",
        help="KaggleHub dataset slug.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=15,
        help="Maximum ToothFairy3F_XXX label cases to scan.",
    )
    parser.add_argument(
        "--cleanup-cache",
        action="store_true",
        help="Delete temporary .nii cache and raw un-decimated meshes after verification.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild templates even if all 96 STLs already exist.",
    )
    parser.add_argument(
        "--compute-landmarks",
        action="store_true",
        help="Run 3DTeethLand landmarks.ckpt on assembled crown arches and save into templates_meta.json.",
    )
    parser.add_argument(
        "--landmarks-ckpt",
        type=str,
        default=None,
        help="Optional explicit path to 3DTeethLand landmarks.ckpt.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device for template landmark annotation (default: cuda:0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_templates(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        dataset=args.dataset,
        max_cases=args.max_cases,
        cleanup_cache=args.cleanup_cache,
        force=args.force,
    )
    if args.compute_landmarks:
        annotate_template_landmarks(
            output_dir=args.output_dir,
            landmarks_ckpt=args.landmarks_ckpt,
            device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

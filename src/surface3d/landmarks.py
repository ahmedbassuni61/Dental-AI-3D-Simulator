"""3DTeethLand Landmark Detection Runtime (Landmark-Only, 3DTeethSAM-Guided).

Predicts 6-class anatomical landmarks (Mesial, Distal, FacialPoint, OuterPoint,
InnerPoint, Cusp) directly on 3DTeethSAM-segmented dental meshes using the
pretrained 3DTeethLand `landmarks.ckpt` StratifiedTransformer model without
running 3DTeethLand instance segmentation.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import trimesh

logger = logging.getLogger("dinodental.surface3d.landmarks")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

LANDMARK_CLASSES: tuple[str, ...] = (
    "Mesial",
    "Distal",
    "FacialPoint",
    "OuterPoint",
    "InnerPoint",
    "Cusp",
)

SINGLE_POINT_LANDMARKS: tuple[str, ...] = (
    "Mesial",
    "Distal",
    "FacialPoint",
    "OuterPoint",
    "InnerPoint",
)

LANDMARK_COLORS_HEX: dict[str, str] = {
    "Mesial": "#00FFAA",
    "Distal": "#FF9500",
    "FacialPoint": "#38BDF8",
    "OuterPoint": "#F472B6",
    "InnerPoint": "#A78BFA",
    "Cusp": "#FACC15",
}

TEETHLAND_STD_MM: float = 17.3281
TEETHLAND_LANDMARK_VOXEL_SIZE: float = 0.01
TEETHLAND_PROPOSAL_POINTS: int = 10000
TEETHLAND_MAX_BATCH_TEETH: int = 16
TEETHLAND_OFFSET_DIST_MAX: float = 0.15
TEETHLAND_DBSCAN_CFG: dict[str, Any] = {
    "max_neighbor_dist": 0.03,
    "min_points": 40,
    "weighted": True,
}

# Exact hyperparameters matching 3DTeethLand final2/model/c/a.yml -> model.landmarks
_LANDMARKS_MODEL_CFG: dict[str, Any] = {
    "in_channels": 9,
    "out_channels": [1, 4, 4, 4, 4, 4],
    "channels_list": [48, 96, 192, 256],
    "depths": [3, 9, 3],
    "heads_list": [6, 12, 24],
    "window_sizes": [0.2, 0.4, 0.8],
    "point_embedding": {
        "use": True,
        "kpconv_point_influence": 0.02,
        "kpconv_ball_radius": 0.05,
    },
    "stratified_union": False,
    "downsample_ratio": 0.26,
    "max_drop_path_prob": 0.3,
    "stratified_downsample_ratio": 0.26,
    "crpe_bins": 80,
    "transformer_lr_ratio": 0.1,
}

_DETECTOR_CACHE: dict[tuple[str, str], "ToothLandmarkDetector"] = {}


def resolve_landmarks_checkpoint(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve `landmarks.ckpt` path across explicit arg, env var, local, and HPC paths."""
    if explicit_path is not None and str(explicit_path).strip():
        explicit = Path(explicit_path)
        if not explicit.exists():
            raise FileNotFoundError(f"Requested landmarks checkpoint does not exist: {explicit}")
        return explicit

    env_ckpt = os.environ.get("DINODENTAL_LANDMARKS_CKPT", "").strip()
    candidates: list[Path] = []
    if env_ckpt:
        candidates.append(Path(env_ckpt))
    candidates.extend([
        REPO_ROOT / "weights" / "teethland" / "landmarks.ckpt",
        REPO_ROOT / "models" / "3dteethland" / "landmarks.ckpt",
        REPO_ROOT / "weights" / "landmarks.ckpt",
        Path("/nfs/slurm/alexgp008/bitemark/models/final2/w/landmarks.ckpt"),
    ])
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    try:
        from huggingface_hub import hf_hub_download

        repo_id = os.environ.get("DINODENTAL_HF_REPO", "ahmedbassuni61/Dental-AI-3D-Simulator")
        return Path(hf_hub_download(repo_id=repo_id, filename="teethland/landmarks.ckpt"))
    except Exception:
        return None


def _compute_vertex_normals_mm(vertices_mm: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute unit vertex normals on the millimeter mesh cleanly via Open3D or trimesh."""
    if len(vertices_mm) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(faces) == 0:
        out = np.zeros_like(vertices_mm, dtype=np.float64)
        out[:, 2] = 1.0
        return out

    try:
        import open3d as o3d

        o3d_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(vertices_mm, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32)),
        )
        o3d_mesh.compute_vertex_normals()
        nrm = np.asarray(o3d_mesh.vertex_normals, dtype=np.float64)
    except Exception:
        tm = trimesh.Trimesh(vertices=vertices_mm, faces=faces, process=False)
        nrm = np.asarray(tm.vertex_normals, dtype=np.float64)

    norms = np.linalg.norm(nrm, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, nrm / np.maximum(norms, 1e-12), 0.0)
    zero_mask = (norms[:, 0] <= 1e-12)
    if np.any(zero_mask):
        safe[zero_mask, 2] = 1.0
    return safe


def zscore_pose_normalize(
    pts_mm: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply TeethSegDataset ZScoreNormalize + PoseNormalize tracking exact 4x4 affine."""
    from sklearn.decomposition import PCA

    mean = np.asarray(pts_mm, dtype=np.float64).mean(axis=0)
    scale = 1.0 / TEETHLAND_STD_MM
    pts_z = (pts_mm - mean) * scale

    T_z = np.eye(4, dtype=np.float64)
    T_z[:3, :3] *= scale
    T_z[:3, 3] = -mean * scale

    pca = PCA(n_components=3)
    pca.fit(pts_z)
    R = np.asarray(pca.components_, dtype=np.float64)

    if np.linalg.det(R) < 0:
        R = np.diag([-1.0, 1.0, 1.0]) @ R

    if float(((normals @ R.T)[:, 2]).mean()) < 0.0:
        R = np.diag([-1.0, 1.0, -1.0]) @ R

    pts_rot = pts_z @ R.T
    pos_x = pts_rot[:, 0] > 1.0
    if np.any(pos_x) and float(pts_rot[pos_x].mean(axis=0)[1]) < 0.0:
        R = np.diag([-1.0, -1.0, 1.0]) @ R
        pts_rot = pts_z @ R.T

    nrm_rot = normals @ R.T
    T_pose = np.eye(4, dtype=np.float64)
    T_pose[:3, :3] = R

    return pts_rot, nrm_rot, (T_pose @ T_z)


def canonical_arch_rotation(
    centroids: np.ndarray,
    unique_fdi: np.ndarray,
) -> np.ndarray:
    """Compute canonical XY rotation (ellipse fit with PCA fallback) + anterior=-Y check."""
    xy = np.asarray(centroids, dtype=np.float64)[:, :2]
    angle = 0.0

    used_ellipse = False
    if len(xy) >= 5:
        try:
            _, _, degrees = cv2.fitEllipse(xy.astype(np.float32))
            if degrees > 90.0:
                degrees -= 180.0
            angle = -np.deg2rad(degrees)
            used_ellipse = True
        except cv2.error:
            used_ellipse = False

    if not used_ellipse:
        if len(xy) >= 2 and not np.allclose(xy, xy[0]):
            cov = np.cov(xy - xy.mean(axis=0), rowvar=False)
            evals, evecs = np.linalg.eigh(cov)
            direction = evecs[:, int(np.argmax(evals))]
            degrees = float(np.degrees(np.arctan2(direction[1], direction[0])))
            while degrees > 90.0:
                degrees -= 180.0
            while degrees <= -90.0:
                degrees += 180.0
            angle = -np.deg2rad(degrees)

    c, s = float(np.cos(angle)), float(np.sin(angle))
    R = np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    rot_centroids = centroids @ R[:3, :3].T
    tooth_nums = np.asarray(unique_fdi, dtype=np.int64) % 10
    ant_mask = np.isin(tooth_nums, [1, 2])
    post_mask = np.isin(tooth_nums, [5, 6, 7, 8])
    if not np.any(ant_mask):
        ant_mask = np.isin(tooth_nums, [1, 2, 3])
    if not np.any(post_mask):
        post_mask = np.isin(tooth_nums, [4, 5, 6, 7, 8])

    if np.any(ant_mask) and np.any(post_mask):
        ant_y = float(rot_centroids[ant_mask, 1].mean())
        post_y = float(rot_centroids[post_mask, 1].mean())
        if ant_y > post_y:
            flip_z = np.diag([-1.0, -1.0, 1.0, 1.0])
            R = flip_z @ R

    return R


def uniform_density_downsample(
    points: np.ndarray,
    voxel_size: float = TEETHLAND_LANDMARK_VOXEL_SIZE,
) -> np.ndarray:
    """Return representative point index closest to each voxel center."""
    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    pos_points = points - points.min(axis=0)
    discrete_coords = (pos_points / voxel_size).astype(np.int64)
    voxel_centers = voxel_size * (discrete_coords.astype(np.float64) + 0.5)
    sq_dists = np.sum((pos_points - voxel_centers) ** 2, axis=-1)

    factors = discrete_coords.max(axis=0) + 1
    strides = np.array([factors[1] * factors[2], factors[2], 1], dtype=np.int64)
    voxel_ids = np.sum(discrete_coords * strides, axis=-1)

    order = np.argsort(sq_dists, kind="stable")
    _, first_pos = np.unique(voxel_ids[order], return_index=True)
    return np.sort(order[first_pos]).astype(np.int64)


def split_mesial_distal(
    coords_rot: np.ndarray,
    scores: np.ndarray,
    fdi: int,
    centroid_rot: np.ndarray,
    quad_midline_dir_x: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Separate head-0 Mesial/Distal candidates using FDI tooth position in canonical arch frame.

    Args:
        coords_rot: `(K, 3)` candidate points in canonical rotated normalized space
            (anterior `-Y`, posterior `+Y`, occlusal `+Z`).
        scores: `(K,)` confidence weights.
        fdi: Two-digit FDI tooth code.
        centroid_rot: `(3,)` tooth centroid in the same canonical space.
        quad_midline_dir_x: `+1.0` if the midline lies toward `+X` from this quadrant,
            `-1.0` if midline lies toward `-X`.
    """
    if len(coords_rot) == 0:
        return None, None

    tnum = int(fdi) % 10
    rel_xy = coords_rot[:, :2] - centroid_rot[:2]

    if tnum in (1, 2):
        # Mesial aspect faces the midline along X
        is_mesial = (rel_xy[:, 0] * quad_midline_dir_x) >= 0.0
    elif tnum == 3:
        # Canine sits on arch corner: mesial faces midline & anterior (-Y)
        mesial_dir = np.array([quad_midline_dir_x, -1.0], dtype=np.float64)
        is_mesial = (rel_xy @ mesial_dir) >= 0.0
    else:
        # Premolars & molars: mesial faces anterior (-Y), distal faces posterior (+Y)
        is_mesial = rel_xy[:, 1] <= 0.0

    mesial_idx = np.nonzero(is_mesial)[0]
    distal_idx = np.nonzero(~is_mesial)[0]

    mesial_pt = None
    distal_pt = None
    if len(mesial_idx) > 0:
        best_m = mesial_idx[int(np.argmax(scores[mesial_idx]))]
        mesial_pt = coords_rot[best_m]
    if len(distal_idx) > 0:
        best_d = distal_idx[int(np.argmax(scores[distal_idx]))]
        distal_pt = coords_rot[best_d]

    return mesial_pt, distal_pt


def _quadrant_midline_directions(
    centroids_rot: np.ndarray,
    unique_fdi: np.ndarray,
) -> dict[int, float]:
    """Determine +1/-1 X direction toward anterior midline for each quadrant in canonical space."""
    ant_mask = np.isin(unique_fdi % 10, [1, 2])
    if np.any(ant_mask):
        midline_x = float(centroids_rot[ant_mask, 0].mean())
    else:
        midline_x = float(centroids_rot[:, 0].mean())

    quad_xs: dict[int, list[float]] = {}
    for c, fdi in zip(centroids_rot, unique_fdi):
        quad_xs.setdefault(int(fdi) // 10, []).append(float(c[0]))

    quad_means = {q: float(np.mean(xs)) for q, xs in quad_xs.items()}
    dirs: dict[int, float] = {}
    for q, qx in quad_means.items():
        if abs(midline_x - qx) > 1e-4:
            dirs[q] = 1.0 if midline_x > qx else -1.0
        else:
            # Fallback to canonical TeethLand convention: Q2/Q4 reside on negative X
            dirs[q] = 1.0 if q in (2, 4, 6, 8) else -1.0
    return dirs


def save_landmarks_json(landmarks_data: dict[str, Any], output_path: str | Path) -> Path:
    """Persist predicted tooth landmarks to a formatted JSON file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(landmarks_data, indent=2), encoding="utf-8")
    return out_path


def _make_safe_pickle_module() -> types.ModuleType:
    """Create a pickle-compatible module remapping legacy `teethland.*` metadata in checkpoints."""
    class _RemappingUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "teethland" or module.startswith("teethland."):
                remapped = f"dinodental.surface3d.{module}"
                try:
                    return super().find_class(remapped, name)
                except Exception:
                    # Metadata / hyperparameter helper classes only; state_dict tensors still load verbatim.
                    class _LegacyTeethlandStub:
                        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
                            return super().__new__(cls)

                        def __init__(self, *args: Any, **kwargs: Any) -> None:
                            pass

                        def __setstate__(self, state: Any) -> None:
                            pass

                    _LegacyTeethlandStub.__name__ = name
                    return _LegacyTeethlandStub
            return super().find_class(module, name)

    mod = types.ModuleType("_dinodental_safe_pickle")
    mod.Unpickler = _RemappingUnpickler
    mod.load = pickle.load
    mod.loads = pickle.loads
    mod.UnpicklingError = pickle.UnpicklingError
    return mod


class ToothLandmarkDetector:
    """Standalone 3DTeethLand `landmarks.ckpt` predictor for segmented intraoral scans."""

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.ckpt_path = resolve_landmarks_checkpoint(ckpt_path)
        req_dev = str(device)
        self.device = torch.device(req_dev if torch.cuda.is_available() and "cuda" in req_dev else "cpu")
        self._model: torch.nn.Module | None = None
        self._unavailable_reason: str | None = None

    def _ensure_model_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._unavailable_reason is not None:
            return False

        if self.device.type != "cuda":
            self._unavailable_reason = "CUDA GPU not available for 3DTeethLand pointops kernels"
            logger.warning(f"[Landmarks] {self._unavailable_reason}; skipping landmark prediction.")
            return False

        if self.ckpt_path is None:
            self._unavailable_reason = "landmarks.ckpt not found"
            logger.warning("[Landmarks] landmarks.ckpt not found; skipping landmark prediction.")
            return False

        try:
            import torch_scatter  # noqa: F401
            from dinodental.surface3d.teethland._pointops_loader import has_teethland_pointops

            if not has_teethland_pointops():
                raise ImportError("3DTeethLand CUDA pointops extension (ballQuery) not found")
        except ImportError as exc:
            self._unavailable_reason = f"missing CUDA extension dependency ({exc})"
            logger.warning(f"[Landmarks] {self._unavailable_reason}; skipping landmark prediction.")
            return False

        from dinodental.surface3d.teethland.nn.modules.stratified_transformer import (
            StratifiedTransformer,
        )

        model = StratifiedTransformer(**_LANDMARKS_MODEL_CFG)
        safe_pickle = _make_safe_pickle_module()
        try:
            raw_ckpt = torch.load(
                str(self.ckpt_path),
                map_location="cpu",
                weights_only=False,
                pickle_module=safe_pickle,
            )
        except TypeError:
            raw_ckpt = torch.load(
                str(self.ckpt_path),
                map_location="cpu",
                pickle_module=safe_pickle,
            )
        raw_sd = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt
        target_keys = set(model.state_dict().keys())

        cleaned_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            cand = k
            for prefix in ("landmarks_model.", "model.", "module."):
                if cand.startswith(prefix):
                    cand = cand[len(prefix):]
                    break
            if cand not in target_keys and "." in k:
                alt = k.split(".", 1)[1]
                if alt in target_keys:
                    cand = alt
            if cand in target_keys:
                cleaned_sd[cand] = v

        missing = sorted(target_keys - set(cleaned_sd.keys()))
        if missing:
            raise RuntimeError(
                f"landmarks.ckpt missing {len(missing)} expected StratifiedTransformer keys "
                f"(first 5: {missing[:5]})"
            )

        model.load_state_dict(cleaned_sd, strict=True)
        model.requires_grad_(False)
        model.eval()
        model.to(self.device)
        self._model = model
        logger.info(f"[Landmarks] Loaded 3DTeethLand checkpoint on {self.device}: {self.ckpt_path}")
        return True

    @torch.no_grad()
    def predict(
        self,
        mesh: trimesh.Trimesh,
        vertex_fdi_labels: np.ndarray,
        arch_type: str = "upper",
        input_in_meters: bool | None = None,
    ) -> dict[str, Any] | None:
        """Predict 6-class 3D tooth landmarks on a segmented dental mesh.

        Args:
            mesh: Segmented intraoral arch `trimesh.Trimesh` (in mm or meters).
            vertex_fdi_labels: Per-vertex integer FDI labels (`0` for gingiva, `11..48` for teeth).
            arch_type: `'upper'` or `'lower'`.
            input_in_meters: Whether `mesh.vertices` are in meters (auto-detected if `None`).

        Returns:
            Dictionary of predicted per-tooth landmarks in the input mesh's coordinate units,
            or `None` if CUDA/`pointops`/checkpoint is unavailable or no valid teeth exist.
        """
        if not self._ensure_model_loaded():
            return None

        verts_in = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        labels_arr = np.asarray(vertex_fdi_labels, dtype=np.int64)
        if len(verts_in) == 0 or len(labels_arr) != len(verts_in):
            return None

        if input_in_meters is None:
            in_meters = float(np.ptp(verts_in, axis=0).max()) <= 0.5
        else:
            in_meters = bool(input_in_meters)

        mm_per_unit = 1000.0 if in_meters else 1.0
        pts_mm = verts_in * mm_per_unit
        normals_unit = _compute_vertex_normals_mm(pts_mm, faces)

        pts_pose, nrm_pose, T_pose_z = zscore_pose_normalize(pts_mm, normals_unit)

        valid_fdi_list: list[int] = []
        inst_centroids_pose: list[np.ndarray] = []
        for fdi_raw in np.unique(labels_arr):
            fdi = int(fdi_raw)
            if fdi <= 0:
                continue
            mask = labels_arr == fdi
            if int(mask.sum()) < 20:
                continue
            valid_fdi_list.append(fdi)
            inst_centroids_pose.append(pts_pose[mask].mean(axis=0))

        if not valid_fdi_list:
            logger.warning("[Landmarks] No valid segmented tooth vertices found; skipping landmarks.")
            return None

        unique_fdi = np.asarray(valid_fdi_list, dtype=np.int64)
        centroids_pose_np = np.stack(inst_centroids_pose, axis=0)
        R_arch = canonical_arch_rotation(centroids_pose_np, unique_fdi)
        T_total = R_arch @ T_pose_z
        T_inv = np.linalg.inv(T_total)

        pts_rot = pts_pose @ R_arch[:3, :3].T
        nrm_rot = nrm_pose @ R_arch[:3, :3].T
        centroids_rot = centroids_pose_np @ R_arch[:3, :3].T

        if len(pts_rot) > 12000:
            ds_idxs = uniform_density_downsample(pts_pose, voxel_size=TEETHLAND_LANDMARK_VOXEL_SIZE)
            if len(ds_idxs) < min(4096, len(pts_rot)):
                ds_idxs = np.arange(len(pts_rot), dtype=np.int64)
        else:
            ds_idxs = np.arange(len(pts_rot), dtype=np.int64)

        ds_pts = pts_rot[ds_idxs]
        ds_nrm = nrm_rot[ds_idxs]
        k_prop = min(TEETHLAND_PROPOSAL_POINTS, len(ds_pts))
        if k_prop < 256:
            logger.warning(f"[Landmarks] Too few points ({k_prop}) for landmark transformer.")
            return None

        from dinodental.surface3d.teethland import PointTensor
        from dinodental.surface3d.template_fusion import _nearest_surface_points, fast_submesh

        # Build surface lookup per tooth in input mesh mm space so snapped points stay on that tooth
        tooth_meshes_mm: dict[int, trimesh.Trimesh] = {}
        if len(faces) > 0:
            face_fdi = labels_arr[faces]
            for fdi in valid_fdi_list:
                f_mask = np.sum(face_fdi == fdi, axis=1) >= 2
                sub = fast_submesh(trimesh.Trimesh(vertices=pts_mm, faces=faces, process=False), f_mask)
                if sub is not None and len(sub.faces) > 0:
                    tooth_meshes_mm[fdi] = sub
        whole_mesh_mm = trimesh.Trimesh(vertices=pts_mm, faces=faces, process=False)

        quad_dirs = _quadrant_midline_directions(centroids_rot, unique_fdi)
        per_tooth_out: dict[str, dict[str, Any]] = {}
        objects_out: list[dict[str, Any]] = []

        # Run in chunks of TEETHLAND_MAX_BATCH_TEETH to stay comfortably within VRAM
        n_teeth = len(valid_fdi_list)
        head_to_class = ("MesialDistal", "FacialPoint", "OuterPoint", "InnerPoint", "Cusp")

        for start in range(0, n_teeth, TEETHLAND_MAX_BATCH_TEETH):
            end = min(start + TEETHLAND_MAX_BATCH_TEETH, n_teeth)
            chunk_fdis = valid_fdi_list[start:end]
            chunk_centroids = centroids_rot[start:end]
            B = len(chunk_fdis)

            prop_pts_list: list[np.ndarray] = []
            prop_feats_list: list[np.ndarray] = []
            for b_idx in range(B):
                ctr = chunk_centroids[b_idx]
                d_to_ctr = np.linalg.norm(ds_pts - ctr[None, :], axis=1)
                nn_order = np.argsort(d_to_ctr)[:k_prop]
                p_b = ds_pts[nn_order]
                n_b = ds_nrm[nn_order]
                f_b = np.column_stack((p_b, n_b, p_b - ctr[None, :]))
                prop_pts_list.append(p_b)
                prop_feats_list.append(f_b)

            coords_t = torch.from_numpy(np.concatenate(prop_pts_list, axis=0)).to(
                device=self.device, dtype=torch.float32
            )
            feats_t = torch.from_numpy(np.concatenate(prop_feats_list, axis=0)).to(
                device=self.device, dtype=torch.float32
            )
            counts_t = torch.full((B,), k_prop, device=self.device, dtype=torch.int64)
            proposals = PointTensor(coordinates=coords_t, features=feats_t, batch_counts=counts_t)

            with torch.amp.autocast("cuda", enabled=False):
                _, preds = self._model(proposals)

            points_offsets = preds[1:]  # 5 heads: MD, Facial, Outer, Inner, Cusp

            # Collect clustered predictions per tooth in canonical space
            chunk_preds: list[dict[str, Any]] = [{} for _ in range(B)]
            for head_idx, offsets in enumerate(points_offsets):
                kpt_mask = offsets.F[:, 0] < TEETHLAND_OFFSET_DIST_MAX
                if not torch.any(kpt_mask):
                    continue
                pred_coords = proposals.C + offsets.F[:, 1:]
                dists = torch.clamp(offsets.F[:, 0], 0.0, TEETHLAND_OFFSET_DIST_MAX)
                weights = (TEETHLAND_OFFSET_DIST_MAX - dists) / TEETHLAND_OFFSET_DIST_MAX

                lm_pt = PointTensor(
                    coordinates=pred_coords[kpt_mask],
                    features=weights[kpt_mask],
                    batch_counts=torch.bincount(
                        input=proposals.batch_indices[kpt_mask],
                        minlength=B,
                    ),
                )
                clustered = lm_pt.cluster(**TEETHLAND_DBSCAN_CFG)
                if clustered.num_points == 0:
                    continue

                c_np = clustered.C.detach().cpu().numpy().astype(np.float64)
                s_np = clustered.F.detach().cpu().numpy().astype(np.float64)
                b_np = clustered.batch_indices.detach().cpu().numpy()

                for b_idx in range(B):
                    sel = b_np == b_idx
                    if not np.any(sel):
                        continue
                    pts_b = c_np[sel]
                    scr_b = s_np[sel]
                    fdi = chunk_fdis[b_idx]

                    if head_idx == 0:
                        m_pt, d_pt = split_mesial_distal(
                            pts_b,
                            scr_b,
                            fdi=fdi,
                            centroid_rot=chunk_centroids[b_idx],
                            quad_midline_dir_x=quad_dirs.get(fdi // 10, 1.0),
                        )
                        if m_pt is not None:
                            chunk_preds[b_idx]["Mesial"] = m_pt
                        if d_pt is not None:
                            chunk_preds[b_idx]["Distal"] = d_pt
                    elif head_idx in (1, 2, 3):
                        best = int(np.argmax(scr_b))
                        chunk_preds[b_idx][head_to_class[head_idx]] = pts_b[best]
                    else:
                        order = np.argsort(-scr_b)
                        chunk_preds[b_idx]["Cusp"] = [pts_b[i] for i in order[:5]]

            # Transform back to input mesh frame & project cleanly to each tooth surface
            unit_scale = 0.001 if in_meters else 1.0
            for b_idx, fdi in enumerate(chunk_fdis):
                tooth_key = f"tooth_{fdi}"
                raw_dict = chunk_preds[b_idx]
                if not raw_dict:
                    continue

                flat_pts: list[np.ndarray] = []
                flat_meta: list[tuple[str, bool]] = []
                for cls_name in SINGLE_POINT_LANDMARKS:
                    if cls_name in raw_dict:
                        flat_pts.append(raw_dict[cls_name])
                        flat_meta.append((cls_name, False))
                for cusp_pt in raw_dict.get("Cusp", []):
                    flat_pts.append(cusp_pt)
                    flat_meta.append(("Cusp", True))

                if not flat_pts:
                    continue

                arr_rot = np.stack(flat_pts, axis=0)
                arr_hom = np.column_stack((arr_rot, np.ones(len(arr_rot), dtype=np.float64)))
                arr_mm = (arr_hom @ T_inv.T)[:, :3]

                target_mesh = tooth_meshes_mm.get(fdi, whole_mesh_mm)
                if len(target_mesh.faces) > 0:
                    snapped_mm, _, _ = _nearest_surface_points(target_mesh, arr_mm)
                    arr_mm = snapped_mm
                arr_out = arr_mm * unit_scale

                t_entry: dict[str, Any] = {"fdi": int(fdi)}
                cusp_list: list[list[float]] = []
                for idx_pt, (cls_name, is_cusp) in enumerate(flat_meta):
                    coord_list = [round(float(v), 6) for v in arr_out[idx_pt]]
                    if is_cusp:
                        cusp_list.append(coord_list)
                    else:
                        t_entry[cls_name] = coord_list
                    objects_out.append({
                        "tooth": tooth_key,
                        "fdi": int(fdi),
                        "class": cls_name,
                        "coord": coord_list,
                    })
                if cusp_list:
                    t_entry["Cusp"] = cusp_list
                per_tooth_out[tooth_key] = t_entry

        if not per_tooth_out:
            return None

        return {
            "units": "meters" if in_meters else "mm",
            "arch_type": arch_type,
            "checkpoint": str(self.ckpt_path),
            "total_landmarks": int(len(objects_out)),
            "per_tooth": per_tooth_out,
            "objects": objects_out,
        }


def get_cached_landmark_detector(
    ckpt_path: str | Path | None = None,
    device: str | torch.device = "cuda:0",
) -> ToothLandmarkDetector:
    """Return a cached ToothLandmarkDetector instance to avoid repeated checkpoint loads."""
    resolved = resolve_landmarks_checkpoint(ckpt_path)
    key = (str(resolved) if resolved is not None else "", str(device))
    det = _DETECTOR_CACHE.get(key)
    if det is None:
        det = ToothLandmarkDetector(ckpt_path=resolved, device=device)
        _DETECTOR_CACHE[key] = det
    return det

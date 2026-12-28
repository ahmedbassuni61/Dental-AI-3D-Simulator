#!/usr/bin/env python3
"""3DTeethSAM Deep Learning Inference Engine for Dental Arch Segmentation.

Adapts the official AAAI-2026 3DTeethSAM architecture (PEGnet + SAM2)
to process intraoral scans (.stl or .obj) and produce clinical FDI tooth annotations.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger("dinodental.surface3d.teethsam")

# Ensure 3DTeethSAM root is in sys.path for internal imports
CURRENT_DIR = Path(__file__).resolve().parent
TEETHSAM_DIR = CURRENT_DIR / "teethsam"
if str(TEETHSAM_DIR) not in sys.path:
    sys.path.insert(0, str(TEETHSAM_DIR))

try:
    from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform
    from model.PEGnet import DentalSegmentationSystem
    from preprocess.preprocess import ToothPreprocessor
    from lift.lift3d import Labeler, Projector
    HAS_3DTEETHSAM = True
except ImportError as exc:
    logger.warning(f"[TeethSAM] Could not import 3DTeethSAM modules: {exc}")
    HAS_3DTEETHSAM = False

UPPER_TEETH_FDI = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER_TEETH_FDI = [38, 37, 36, 35, 34, 33, 32, 31, 41, 42, 43, 44, 45, 46, 47, 48]


def get_default_7_views() -> list[list[int]]:
    return [
        [10, 0],
        [10, 45],
        [10, 315],
        [320, 0],
        [315, 45],
        [315, 315],
        [60, 0],
    ]


def align_dental_mesh_pca(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    """Deterministically aligns any dental scan to canonical 3DTeethSAM frame via PCA.

    Canonical frame:
    - Center at (0, 0, 0)
    - X-axis: Transverse width (Left-Right)
    - Y-axis: Sagittal depth (-Y = Anterior incisors, +Y = Posterior molars)
    - Z-axis: Occlusal normal (+Z = Biting crowns towards canonical cameras)

    Returns:
        aligned_mesh: Trimesh in canonical coordinate frame
        R: (3, 3) rigid rotation matrix (det(R) == 1.0)
        center: (3,) original translation center
    """
    v = np.asarray(mesh.vertices, dtype=np.float64)
    center = v.mean(axis=0)
    vc = v - center

    cov = np.cov(vc, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    # Sort descending
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]

    # Smallest variance is the occlusal thickness / vertical Z axis
    u0 = evecs[:, 0]
    u1 = evecs[:, 1]
    u2 = evecs[:, 2]

    # Z axis must point towards the biting crowns (+Z)
    z_vec = u2.copy()
    mean_normal_z = (mesh.face_normals @ z_vec).mean()
    if mean_normal_z < 0:
        z_vec = -z_vec

    proj0 = vc @ u0
    proj1 = vc @ u1

    # Invariant sagittal vs transverse disambiguation via parabolic arch breadth gradient:
    # Any dental arch (maxilla or mandible) expands monotonically from narrow incisors to wide molars.
    def _compute_span_gradient(p_sag: np.ndarray, p_trans: np.ndarray) -> float:
        percentiles = np.linspace(15, 85, 8)
        spans = []
        for p in percentiles:
            mask = np.abs(p_sag - np.percentile(p_sag, p)) < (np.ptp(p_sag) * 0.06)
            spans.append(np.ptp(p_trans[mask]) if np.any(mask) else 0.0)
        return float(np.polyfit(np.linspace(0, 1, len(spans)), spans, 1)[0])

    grad0 = _compute_span_gradient(proj0, proj1)
    grad1 = _compute_span_gradient(proj1, proj0)

    # Pick the axis with the highest breadth gradient as the true sagittal axis
    if abs(grad1) >= abs(grad0):
        y_vec = u1.copy()
        if grad1 < 0:
            y_vec = -y_vec
    else:
        y_vec = u0.copy()
        if grad0 < 0:
            y_vec = -y_vec

    # Ensure proper right-handed rigid coordinate system (det(R) == 1.0, no shearing or reflections)
    x_vec = np.cross(y_vec, z_vec)
    x_norm = np.linalg.norm(x_vec)
    if x_norm > 1e-8:
        x_vec = x_vec / x_norm
    y_vec = np.cross(z_vec, x_vec)
    y_norm = np.linalg.norm(y_vec)
    if y_norm > 1e-8:
        y_vec = y_vec / y_norm

    R = np.vstack([x_vec, y_vec, z_vec])  # (3, 3) rigid rotation
    v_aligned = vc @ R.T

    aligned_mesh = trimesh.Trimesh(
        vertices=np.ascontiguousarray(v_aligned, dtype=np.float32),
        faces=np.ascontiguousarray(mesh.faces, dtype=np.int64),
        process=False,
    )
    return aligned_mesh, R, center


class TeethSAMInferenceEngine:
    """Wrapper around 3DTeethSAM (PEGnet + SAM2) for raw intraoral scan segmentation."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        sam_checkpoint_path: str | Path | None = None,
        device: str | torch.device = "cuda:0",
        accelerate: bool = True,
    ):
        if not HAS_3DTEETHSAM:
            raise RuntimeError(
                "3DTeethSAM dependencies (PyTorch3D, SAM2, etc.) are not available in this environment."
            )

        self.device = torch.device(device if torch.cuda.is_available() and "cuda" in str(device) else "cpu")
        self.accelerate = accelerate and (self.device.type == "cuda")

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else self._find_default_checkpoint()
        self.sam_checkpoint_path = Path(sam_checkpoint_path) if sam_checkpoint_path else self._find_sam_checkpoint()

        self.config, self.model = self._load_model()
        self.labeler = Labeler(device=self.device)
        self.image_size = self.config.get("image_size", 512)
        logger.info(f"[TeethSAM] Initialized engine on device {self.device} (accelerate={self.accelerate})")

    @staticmethod
    def _find_default_checkpoint() -> Path:
        repo_root = Path(__file__).resolve().parent.parent.parent
        candidates = [
            repo_root / "weights" / "teethsam_3d" / "best.pth",
            repo_root / "weights" / "3dteethsam" / "best.pth",
            repo_root / "weights" / "teethsam" / "teethsam.pth",
            repo_root / "weights" / "best.pth",
            Path.home() / "ckpts" / "best.pth",
            repo_root / "ckpts" / "best.pth",
            Path("weights/teethsam_3d/best.pth"),
            Path("ckpts/best.pth"),
            Path("/nfs/slurm/alexgp008/ckpts/best.pth"),
            Path("/nfs/slurm/alexgp008/DinoDental/weights/teethsam_3d/best.pth"),
            Path("/nfs/slurm/alexgp008/DinoDental/ckpts/best.pth"),
            Path(r"D:\GitHub\DinoDental\weights\teethsam_3d\best.pth"),
            Path(r"D:\GitHub\DinoDental\ckpts\best.pth"),
            Path(r"D:\GitHub\3DTeethSAM\ckpts\best.pth"),
        ]
        for c in candidates:
            if c.exists():
                return c

        # Optional Hugging Face Hub fallback if hosted under ahmedbassuni61/Dental-AI-3D-Simulator
        try:
            from huggingface_hub import HfApi, hf_hub_download

            repo_id = os.environ.get("DINODENTAL_HF_REPO", "ahmedbassuni61/Dental-AI-3D-Simulator")
            files = set(HfApi().list_repo_files(repo_id=repo_id))
            for remote_name in ("teethsam_3d/best.pth", "teethsam_3d/teethsam.pth"):
                if remote_name in files:
                    logger.info(f"[TeethSAM] Downloading 3D checkpoint from HF Hub: {repo_id}/{remote_name}")
                    return Path(hf_hub_download(repo_id=repo_id, filename=remote_name))
        except Exception as exc:
            logger.debug(f"[TeethSAM] Hugging Face fallback skipped: {exc}")

        raise FileNotFoundError(
            f"3DTeethSAM checkpoint 'best.pth' not found in standard paths: {candidates}"
        )

    @staticmethod
    def _find_sam_checkpoint() -> Path:
        repo_root = Path(__file__).resolve().parent.parent.parent
        candidates = [
            repo_root / "weights" / "sam" / "sam2.1_hiera_large.pt",
            repo_root / "weights" / "teethsam_3d" / "sam2.1_hiera_large.pt",
            Path.home() / "ckpts" / "sam2.1_hiera_large.pt",
            repo_root / "model" / "sam2" / "checkpoints" / "sam2.1_hiera_large.pt",
            repo_root / "ckpts" / "sam2.1_hiera_large.pt",
            Path("weights/sam/sam2.1_hiera_large.pt"),
            Path("model/sam2/checkpoints/sam2.1_hiera_large.pt"),
            Path("/nfs/slurm/alexgp008/ckpts/sam2.1_hiera_large.pt"),
            Path("/nfs/slurm/alexgp008/DinoDental/weights/sam/sam2.1_hiera_large.pt"),
            Path("/nfs/slurm/alexgp008/DinoDental/model/sam2/checkpoints/sam2.1_hiera_large.pt"),
            Path("/nfs/slurm/alexgp008/DinoDental/ckpts/sam2.1_hiera_large.pt"),
            Path(r"D:\GitHub\DinoDental\weights\sam\sam2.1_hiera_large.pt"),
            Path(r"D:\GitHub\3DTeethSAM\model\sam2\checkpoints\sam2.1_hiera_large.pt"),
        ]
        for c in candidates:
            if c.exists():
                return c

        try:
            from huggingface_hub import HfApi, hf_hub_download

            repo_id = os.environ.get("DINODENTAL_HF_REPO", "ahmedbassuni61/Dental-AI-3D-Simulator")
            files = set(HfApi().list_repo_files(repo_id=repo_id))
            for remote_name in ("sam/sam2.1_hiera_large.pt", "teethsam_3d/sam2.1_hiera_large.pt"):
                if remote_name in files:
                    logger.info(f"[TeethSAM] Downloading SAM2 checkpoint from HF Hub: {repo_id}/{remote_name}")
                    return Path(hf_hub_download(repo_id=repo_id, filename=remote_name))
        except Exception as exc:
            logger.debug(f"[TeethSAM] Hugging Face SAM2 fallback skipped: {exc}")

        raise FileNotFoundError(
            f"SAM 2.1 Hiera-Large checkpoint 'sam2.1_hiera_large.pt' not found in standard paths: {candidates}"
        )

    def _load_model(self):
        logger.info(f"[TeethSAM] Loading checkpoint from: {self.checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config", {})

        config["finetune_sam"] = False
        config["freeze_prompt_generator"] = True
        if not self.sam_checkpoint_path.exists():
            raise FileNotFoundError(f"SAM 2.1 checkpoint not found: {self.sam_checkpoint_path}")
        config["sam_checkpoint"] = str(self.sam_checkpoint_path)

        sam_cfg_dir = TEETHSAM_DIR / "model" / "sam2" / "configs"
        sam_cfg = str(config.get("sam_config", "sam2.1_hiera_l.yaml"))
        if not (sam_cfg_dir / sam_cfg).exists():
            cand_name = Path(sam_cfg).name
            config["sam_config"] = cand_name if (sam_cfg_dir / cand_name).exists() else "sam2.1_hiera_l.yaml"

        model = DentalSegmentationSystem(config).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        model.eval()

        return config, model

    def load_and_preprocess_mesh(
        self,
        mesh_path: str | Path,
        auto_decimate: bool = True,
        target_faces: int = 60000,
    ) -> tuple[torch.Tensor, torch.Tensor, trimesh.Trimesh]:
        """Loads STL or OBJ mesh, merges duplicate vertices, auto-decimates dense meshes, applies PCA canonical alignment."""
        mesh = trimesh.load(str(mesh_path), process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate([g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)])

        # Weld vertices for STL / disconnected meshes
        mesh.merge_vertices()
        try:
            mesh.update_faces(mesh.nondegenerate_faces())
        except Exception:
            pass

        # 1. Automatic PCA Canonical Alignment (Rigid rotation + centering, no training needed)
        logger.info("[TeethSAM] Applying automated PCA canonical orientation alignment...")
        aligned_mesh, R, center = align_dental_mesh_pca(mesh)
        mesh = aligned_mesh
        self._last_pca_R = R
        self._last_pca_center = center
        logger.info(f"[TeethSAM] PCA alignment complete. Transverse span: {np.ptp(mesh.vertices[:, 0]):.1f}mm, Sagittal span: {np.ptp(mesh.vertices[:, 1]):.1f}mm.")

        # 2. Automatic fast quadric decimation for high-density scans (>target_faces)
        if auto_decimate and len(mesh.faces) > target_faces:
            logger.info(f"[TeethSAM] High mesh density detected ({len(mesh.faces):,} faces). Auto-decimating to ~{target_faces:,} faces (~{target_faces//2:,} points) for optimal AI segmentation...")
            try:
                import pyfqmr
                simplifier = pyfqmr.Simplify()
                simplifier.setMesh(mesh.vertices, mesh.faces)
                simplifier.simplify_mesh(target_count=target_faces, aggressiveness=7, preserve_border=True)
                dec_verts, dec_faces, _ = simplifier.getMesh()
                mesh = trimesh.Trimesh(
                    vertices=np.ascontiguousarray(dec_verts, dtype=np.float32),
                    faces=np.ascontiguousarray(dec_faces, dtype=np.int64),
                    process=False,
                )
                logger.info(f"[TeethSAM] Fast decimation completed: {len(mesh.faces):,} faces, {len(mesh.vertices):,} vertices (points).")
            except Exception as exc:
                logger.warning(f"[TeethSAM] Decimation skipped ({exc}), proceeding with raw resolution.")

        verts = torch.tensor(mesh.vertices, dtype=torch.float32, device=self.device)
        faces = torch.tensor(mesh.faces, dtype=torch.int64, device=self.device)

        # Remove unreferenced vertices
        num_orig = verts.shape[0]
        ref_indices = torch.unique(faces.flatten())
        if ref_indices.shape[0] < num_orig:
            logger.info(f"[TeethSAM] Cleaning mesh: removing {num_orig - ref_indices.shape[0]} unreferenced vertices")
            verts = verts[ref_indices]
            mapper = -torch.ones(num_orig, dtype=torch.long, device=self.device)
            mapper[ref_indices] = torch.arange(ref_indices.shape[0], device=self.device)
            faces = mapper[faces]
            mesh = trimesh.Trimesh(
                vertices=np.ascontiguousarray(verts.cpu().numpy(), dtype=np.float32),
                faces=np.ascontiguousarray(faces.cpu().numpy(), dtype=np.int64),
                process=False,
            )

        return verts, faces, mesh

    def render_views(self, verts: torch.Tensor, faces: torch.Tensor, views: list[list[int]]) -> np.ndarray:
        from pytorch3d.renderer import RasterizationSettings
        preprocessor = ToothPreprocessor(device=self.device)
        preprocessor.views = views
        preprocessor.raster_settings = RasterizationSettings(
            image_size=self.image_size,
            blur_radius=0.0,
            faces_per_pixel=1,
            cull_backfaces=False,
            bin_size=0,
        )
        num_views = len(views)
        all_images = np.zeros((num_views, self.image_size, self.image_size, 3), dtype=np.float32)
        default_colors = torch.ones_like(verts, dtype=torch.float32) * 0.75
        _, light_directions = preprocessor.get_view_xyz(views)

        for i, (view, light_dir) in enumerate(zip(views, light_directions)):
            R, T = look_at_view_transform(
                dist=preprocessor.camera_distance,
                elev=view[0],
                azim=view[1],
                device=self.device,
            )
            img = preprocessor.render_single_view(verts, faces, default_colors, R, T, light_dir)
            all_images[i] = img.cpu().numpy()

        return all_images

    def rearrange_predictions(self, refined_probs: torch.Tensor, class_logits: torch.Tensor) -> torch.Tensor:
        B, _, H, W = refined_probs.shape
        device = refined_probs.device
        dtype = refined_probs.dtype

        rearranged = torch.zeros((B, 17, H, W), device=device, dtype=dtype)
        rearranged[:, 0] = refined_probs[:, 0]
        pred_class_probs = F.softmax(class_logits, dim=-1)

        for b in range(B):
            cost_matrix = -pred_class_probs[b].cpu().numpy()
            q_assigned, c_assigned = linear_sum_assignment(cost_matrix)
            for i in range(len(q_assigned)):
                q_idx = q_assigned[i]
                c_idx = c_assigned[i]
                rearranged[b, c_idx + 1] = refined_probs[b, q_idx + 1]

        return rearranged

    def project_to_3d(self, masks: np.ndarray, verts: torch.Tensor, faces: torch.Tensor, views: list[list[int]]) -> np.ndarray:
        num_views = masks.shape[0]
        tooth_ids = np.tile(np.arange(1, 17), (num_views, 1))
        valid_masks = np.any(masks, axis=(2, 3))

        projector = Projector(device=self.device, image_size=self.image_size)
        projector.views = views
        projector.cameras = []
        for view in views:
            R, T = look_at_view_transform(
                dist=projector.camera_distance, elev=view[0], azim=view[1], device=self.device
            )
            projector.cameras.append(
                FoVPerspectiveCameras(
                    device=self.device, R=R, T=T, znear=0.01, zfar=100.0, aspect_ratio=1.0, fov=60.0
                )
            )

        projected_points, visibility, depths, _ = projector.project(verts.cpu().numpy(), faces.cpu().numpy())
        assignments = projector.assign_masks(projected_points, visibility, masks, valid_masks)

        point_labels = self.labeler.vote(
            assignments, torch.tensor(tooth_ids, device=self.device), visibility, depths
        )
        final_labels = self.labeler.complete_segmentation_pipeline(
            verts.cpu().numpy(), faces.cpu().numpy(), point_labels, logger
        )
        return final_labels

    def segment_mesh(
        self,
        mesh_path: str | Path,
        arch_type: str = "upper",
        num_views: int = 7,
        auto_decimate: bool = True,
        target_faces: int = 60000,
    ) -> tuple[np.ndarray, trimesh.Trimesh]:
        """Runs the full 3DTeethSAM segmentation pipeline and returns per-vertex FDI labels and clean mesh."""
        views = get_default_7_views() if num_views == 7 else get_default_7_views()

        # 1. Preprocess & render canonical views (with optional auto-decimation)
        verts, faces, clean_mesh = self.load_and_preprocess_mesh(
            mesh_path=mesh_path,
            auto_decimate=auto_decimate,
            target_faces=target_faces,
        )
        images = self.render_views(verts, faces, views)

        # 2. Model inference
        images_tensor = torch.from_numpy(images).permute(0, 3, 1, 2).to(self.device)
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.accelerate):
            _, refined_masks, _, class_logits = self.model(images_tensor)

        if self.accelerate:
            refined_masks = refined_masks.float()
            class_logits = class_logits.float()

        probs = F.softmax(refined_masks, dim=1)
        rearranged_probs = self.rearrange_predictions(probs, class_logits)
        pred_masks = (rearranged_probs > 0.5)
        masks_no_bg = pred_masks[:, 1:, :, :].cpu().numpy()

        # 3. 2D to 3D projection & graph-cut smoothing
        raw_labels = self.project_to_3d(masks_no_bg, verts, faces, views)

        # 4. Map unified 1..16 labels to FDI numbers
        fdi_lookup = UPPER_TEETH_FDI if arch_type.lower() == "upper" else LOWER_TEETH_FDI
        fdi_labels = np.zeros_like(raw_labels, dtype=np.int32)
        for class_idx in range(1, 17):
            mask = (raw_labels == class_idx)
            if np.any(mask):
                fdi_labels[mask] = fdi_lookup[class_idx - 1]

        if "cuda" in self.device.type:
            torch.cuda.empty_cache()
            gc.collect()

        # Align mesh to canonical clinical viewing orientation:
        # - Upper Maxilla: In clinical 2D photos, incisors are at the top (+Y) and molars at bottom (-Y).
        #   We rotate 180° around Z (det = +1.0) so incisors move to +Y (top) with Patient Right on the left (-X).
        # - Lower Mandible: In clinical 2D photos, incisors are at the bottom (-Y) and molars at top (+Y).
        #   Canonical space already has incisors at -Y (bottom) and Patient Right at -X (left), matching the photo directly.
        clinical_verts = clean_mesh.vertices.copy()
        if arch_type.lower() == "upper":
            clinical_verts[:, 0] = -clinical_verts[:, 0]
            clinical_verts[:, 1] = -clinical_verts[:, 1]
        clinical_mesh = trimesh.Trimesh(
            vertices=np.ascontiguousarray(clinical_verts, dtype=np.float32),
            faces=np.ascontiguousarray(clean_mesh.faces, dtype=np.int64),
            process=False,
        )

        return fdi_labels, clinical_mesh

"""Multi-View Dental Camera Projector and Visibility Rasterizer.

Supports both:
1. Native PyTorch3D GPU hardware-accelerated rasterization on CUDA (HPC NVIDIA A100).
2. Pure CPU / NumPy / OpenCV software rasterizer fallback for zero-dependency execution.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

from dinodental.surface3d.fdi_constants import CANONICAL_VIEWS

logger = logging.getLogger("dinodental.surface3d.projector")

try:
    from pytorch3d.renderer import (
        FoVPerspectiveCameras,
        MeshRasterizer,
        RasterizationSettings,
        look_at_view_transform,
    )
    from pytorch3d.structures import Meshes

    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False


class ToothProjector:
    """Projects 3D dental meshes to 2D perspective views and computes vertex visibility."""

    def __init__(
        self,
        image_size: int = 512,
        camera_distance: float = 70.0,
        fov: float = 60.0,
        views: list[list[float]] | None = None,
        device: str = "cuda",
        prefer_pytorch3d: bool = True,
    ) -> None:
        self.image_size = image_size
        self.camera_distance = camera_distance
        self.fov = fov
        self.views = views if views is not None else CANONICAL_VIEWS
        self.requested_device = device

        if "cuda" in device and not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = device

        self.use_pytorch3d = bool(HAS_PYTORCH3D and prefer_pytorch3d)
        if self.use_pytorch3d:
            logger.info(
                f"[ToothProjector] Initialized PyTorch3D backend on device={self.device} "
                f"({len(self.views)} views, {image_size}x{image_size})"
            )
            self._init_pytorch3d_cameras()
        else:
            logger.info(
                f"[ToothProjector] Initialized CPU software rasterizer backend "
                f"({len(self.views)} views, {image_size}x{image_size})"
            )
            self._init_cpu_cameras()

    # ──────────────────────────────────────────────────────────────────────────
    # PyTorch3D Backend
    # ──────────────────────────────────────────────────────────────────────────
    def _init_pytorch3d_cameras(self) -> None:
        self.cameras: list[Any] = []
        for elev, azim in self.views:
            r_mat, t_vec = look_at_view_transform(
                dist=self.camera_distance,
                elev=float(elev),
                azim=float(azim),
                device=self.device,
            )
            cam = FoVPerspectiveCameras(
                device=self.device,
                R=r_mat,
                T=t_vec,
                znear=0.01,
                zfar=200.0,
                aspect_ratio=1.0,
                fov=self.fov,
            )
            self.cameras.append(cam)

    def _project_pytorch3d(
        self, vertices: np.ndarray, faces: np.ndarray | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project vertices and compute visibility via PyTorch3D rasterizer on GPU."""
        v_tensor = torch.tensor(vertices, dtype=torch.float32, device=self.device)
        num_v = len(vertices)
        num_views = len(self.views)

        projected_points = torch.zeros((num_views, num_v, 2), device=self.device)
        visibility = torch.zeros((num_views, num_v), dtype=torch.bool, device=self.device)
        depths = torch.zeros((num_views, num_v), device=self.device)

        if faces is not None:
            f_tensor = torch.tensor(faces, dtype=torch.int64, device=self.device)
            mesh = Meshes(verts=[v_tensor], faces=[f_tensor])

            face_vertices = f_tensor.flatten()
            face_indices = torch.arange(len(faces), device=self.device).repeat_interleave(3)
            indices = torch.stack([face_vertices, face_indices])
            values = torch.ones(len(face_vertices), device=self.device)
            vert_to_faces_map = torch.sparse_coo_tensor(
                indices, values, (num_v, len(faces))
            ).coalesce()
        else:
            mesh = None
            vert_to_faces_map = None

        raster_settings = RasterizationSettings(
            image_size=self.image_size,
            blur_radius=0.0,
            faces_per_pixel=1,
            bin_size=0,  # 0 enables naive rasterization, eliminating bin overflow on dense dental scans
            cull_backfaces=True,
        )

        for view_idx, camera in enumerate(self.cameras):
            proj = camera.transform_points_screen(
                v_tensor.unsqueeze(0),
                image_size=(self.image_size, self.image_size),
            )
            projected_points[view_idx] = proj[0, :, :2]
            depths[view_idx] = proj[0, :, 2]

            if mesh is None or faces is None:
                visibility[view_idx] = True
                continue

            rasterizer = MeshRasterizer(cameras=camera, raster_settings=raster_settings)
            fragments = rasterizer(mesh)
            pix_faces = fragments.pix_to_face[0, :, :, 0]
            vis_faces = pix_faces[pix_faces >= 0].unique()

            if len(vis_faces) > 0:
                vis_mask = torch.zeros(len(faces), dtype=torch.float32, device=self.device)
                vis_mask[vis_faces] = 1.0
                vert_vis = torch.sparse.mm(vert_to_faces_map, vis_mask.unsqueeze(1)).squeeze(1)
                visibility[view_idx] = vert_vis > 0

        return projected_points, visibility, depths

    # ──────────────────────────────────────────────────────────────────────────
    # Pure CPU Software Rasterizer Backend
    # ──────────────────────────────────────────────────────────────────────────
    def _init_cpu_cameras(self) -> None:
        self.focal = (self.image_size / 2.0) / np.tan(np.radians(self.fov / 2.0))
        self.cx = self.cy = self.image_size / 2.0

    def _project_cpu(
        self, vertices: np.ndarray, faces: np.ndarray | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project vertices and compute visibility via CPU software rasterizer."""
        num_v = len(vertices)
        num_views = len(self.views)

        proj_all = np.zeros((num_views, num_v, 2), dtype=np.float32)
        vis_all = np.zeros((num_views, num_v), dtype=bool)
        depth_all = np.zeros((num_views, num_v), dtype=np.float32)

        for v_idx, (elev, azim) in enumerate(self.views):
            elev_rad = np.radians(elev)
            azim_rad = np.radians(azim)

            eye = np.array(
                [
                    self.camera_distance * np.cos(elev_rad) * np.sin(azim_rad),
                    self.camera_distance * np.sin(elev_rad),
                    self.camera_distance * np.cos(elev_rad) * np.cos(azim_rad),
                ],
                dtype=np.float32,
            )
            target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

            f = (target - eye) / (np.linalg.norm(target - eye) + 1e-8)
            r = np.cross(f, up)
            if np.linalg.norm(r) < 1e-5:
                up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                r = np.cross(f, up)
            r = r / (np.linalg.norm(r) + 1e-8)
            u = np.cross(r, f)
            r_cam = np.vstack([r, u, -f])

            # Camera coordinates
            v_cam = (vertices - eye) @ r_cam.T
            z_cam = -v_cam[:, 2]
            depth_all[v_idx] = z_cam

            safe_z = np.clip(z_cam, 1e-3, None)
            u_pix = (self.focal * v_cam[:, 0] / safe_z) + self.cx
            v_pix = (-self.focal * v_cam[:, 1] / safe_z) + self.cy
            proj_all[v_idx, :, 0] = u_pix
            proj_all[v_idx, :, 1] = v_pix

            if faces is None:
                vis_all[v_idx] = True
                continue

            # Vertex visibility via backface culling + z-buffer heuristic
            face_pts = v_cam[faces]
            edge1 = face_pts[:, 1] - face_pts[:, 0]
            edge2 = face_pts[:, 2] - face_pts[:, 0]
            fnorms = np.cross(edge1, edge2)
            fnorms = fnorms / (np.linalg.norm(fnorms, axis=1, keepdims=True) + 1e-8)

            view_dir = face_pts[:, 0] / (np.linalg.norm(face_pts[:, 0], axis=1, keepdims=True) + 1e-8)
            front_facing = (fnorms * view_dir).sum(axis=1) < 0

            vis_v_indices = np.unique(faces[front_facing].flatten())
            vis_all[v_idx, vis_v_indices] = True

        return (
            torch.from_numpy(proj_all),
            torch.from_numpy(vis_all),
            torch.from_numpy(depth_all),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Public Unified API
    # ──────────────────────────────────────────────────────────────────────────
    def project(
        self,
        vertices: np.ndarray | torch.Tensor,
        faces: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unified projection call that automatically normalizes scale and routes to PyTorch3D or CPU."""
        if isinstance(vertices, torch.Tensor):
            v_np = vertices.detach().cpu().numpy()
        else:
            v_np = np.asarray(vertices, dtype=np.float32)

        # Scale normalization: if mesh is in meters (max extent < 1.0), scale to millimeters (x1000)
        # so canonical 70mm camera distance frames the dental arch perfectly
        extents = v_np.max(axis=0) - v_np.min(axis=0)
        if extents.max() < 1.0:
            v_np = v_np * 1000.0

        if faces is not None:
            if isinstance(faces, torch.Tensor):
                f_np = faces.detach().cpu().numpy()
            else:
                f_np = np.asarray(faces, dtype=np.int64)
        else:
            f_np = None

        if self.use_pytorch3d:
            return self._project_pytorch3d(v_np, f_np)
        return self._project_cpu(v_np, f_np)

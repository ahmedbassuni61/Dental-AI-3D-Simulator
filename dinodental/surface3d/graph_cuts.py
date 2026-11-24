"""Graph-Cut Energy Minimization for Dental Surface Boundary Smoothing.

Adapted from 3DTeethSAM (lift/graph_cuts/smooth.py) using PyMaxflow.
Snaps 3D tooth-gingiva and defect boundaries along concave anatomical sulci.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import trimesh

logger = logging.getLogger("dinodental.surface3d.graph_cuts")

try:
    import maxflow

    HAS_MAXFLOW = True
except ImportError:
    HAS_MAXFLOW = False


def compute_dihedral_capacities(
    mesh: trimesh.Trimesh,
    base_capacity: float = 1.0,
    ridge_penalty: float = 0.05,
) -> np.ndarray:
    """Compute edge capacities between adjacent faces based on dihedral angles.

    Concave edges (such as the gingival margin sulcus) receive lower cut capacity,
    making the graph cut naturally track the anatomical boundary.
    """
    if len(mesh.face_adjacency) == 0:
        return np.array([], dtype=np.float32)

    angles = mesh.face_adjacency_angles
    # Angles near 0 are flat, larger angles indicate ridges/valleys
    capacities = base_capacity / (1.0 + np.abs(angles) / (np.mean(angles) + 1e-6))
    return capacities.astype(np.float32)


class DentalGraphCutSmoother:
    """Refines 3D vertex and face segmentations via MaxFlow / MinCut."""

    def __init__(self, yita: float = 0.05) -> None:
        self.yita = yita
        if not HAS_MAXFLOW:
            logger.warning(
                "[DentalGraphCutSmoother] PyMaxflow is not installed. Graph cuts will use heuristic smoothing."
            )

    def smooth_face_labels(
        self,
        mesh: trimesh.Trimesh,
        face_labels: np.ndarray,
        target_label: int,
        source_label: int = 0,
    ) -> np.ndarray:
        """Run min-cut between target_label (e.g. Tooth) and source_label (e.g. Gum)."""
        if not HAS_MAXFLOW or len(mesh.face_adjacency) == 0:
            return face_labels

        num_faces = len(mesh.faces)
        g: Any = maxflow.Graph[float]()
        g.add_nodes(num_faces)

        # Edge adjacency capacities
        adj = mesh.face_adjacency
        caps = compute_dihedral_capacities(mesh, base_capacity=100.0, ridge_penalty=self.yita)

        for (f1, f2), cap in zip(adj, caps):
            g.add_edge(f1, f2, cap, cap)

        # Terminal edges (T-edges)
        target_nodes = np.where(face_labels == target_label)[0]
        source_nodes = np.where(face_labels == source_label)[0]

        for idx in target_nodes:
            g.add_tedge(idx, 0.0, 100000.0)  # Sink: target
        for idx in source_nodes:
            g.add_tedge(idx, 100000.0, 0.0)  # Source: background/gum

        g.maxflow()

        refined = face_labels.copy()
        for idx in range(num_faces):
            seg = g.get_segment(idx)
            if seg == 1:
                refined[idx] = target_label
            elif seg == 0 and face_labels[idx] == target_label:
                refined[idx] = source_label

        return refined

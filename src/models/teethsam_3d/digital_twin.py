"""Multimodal 3D Digital Twin export utility for Unity, Three.js, and WebGL visualization."""

from dinodental.surface3d.fault_lifter import FaultLifter, SurfaceDefectResult
from dinodental.surface3d.unity_exporter import (
    close_tooth_bottom,
    export_unity_fbx,
    export_unity_grouped_obj,
)

__all__ = [
    "FaultLifter",
    "SurfaceDefectResult",
    "close_tooth_bottom",
    "export_unity_fbx",
    "export_unity_grouped_obj",
]

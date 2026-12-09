"""DinoDental 3D Surface & Mesh Processing Module.

Provides:
- ToothProjector: Multi-view perspective projection and visibility rasterization.
- FaultLifter: Relates 2D tooth FDI detections to 3D surface vertices with FDI gating.
- DentalGraphCutSmoother: Graph-cut boundary refinement via PyMaxflow.
- FDI dental notation constants and color maps.
"""

from dinodental.surface3d.fdi_constants import (
    ALL_TEETH_FDI,
    CANONICAL_VIEWS,
    CARIES_FAULT_COLOR_RGB255,
    DENTIN_COLOR_RGB255,
    FDI_COLORS_RGB255,
    FDI_NAMES,
    FDI_TO_LABEL,
    GINGIVA_COLOR_RGB255,
    LABEL_TO_FDI,
    LOWER_TEETH_FDI,
    PULP_COLOR_RGB255,
    UPPER_TEETH_FDI,
    VIEW_NAME_TO_CANONICAL_INDEX,
)
from dinodental.surface3d.fault_lifter import FaultLifter, SurfaceDefectResult
from dinodental.surface3d.graph_cuts import DentalGraphCutSmoother
from dinodental.surface3d.landmarks import (
    LANDMARK_CLASSES,
    ToothLandmarkDetector,
    resolve_landmarks_checkpoint,
)
from dinodental.surface3d.projector import ToothProjector
from dinodental.surface3d.segmenter import MeshSegmenter3D
from dinodental.surface3d.teethsam_engine import TeethSAMInferenceEngine
from dinodental.surface3d.template_fusion import (
    ToothTemplateFuser,
    build_xray_plotly_figure,
)
from dinodental.surface3d.unity_exporter import (
    export_unity_fbx,
    export_unity_grouped_obj,
)

__all__ = [
    "ToothProjector",
    "FaultLifter",
    "SurfaceDefectResult",
    "DentalGraphCutSmoother",
    "LANDMARK_CLASSES",
    "ToothLandmarkDetector",
    "resolve_landmarks_checkpoint",
    "MeshSegmenter3D",
    "TeethSAMInferenceEngine",
    "ToothTemplateFuser",
    "build_xray_plotly_figure",
    "export_unity_fbx",
    "export_unity_grouped_obj",
    "UPPER_TEETH_FDI",
    "LOWER_TEETH_FDI",
    "ALL_TEETH_FDI",
    "FDI_TO_LABEL",
    "LABEL_TO_FDI",
    "CANONICAL_VIEWS",
    "FDI_NAMES",
    "FDI_COLORS_RGB255",
    "GINGIVA_COLOR_RGB255",
    "CARIES_FAULT_COLOR_RGB255",
    "DENTIN_COLOR_RGB255",
    "PULP_COLOR_RGB255",
    "VIEW_NAME_TO_CANONICAL_INDEX",
]

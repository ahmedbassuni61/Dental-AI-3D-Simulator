# 3D TeethSAM Subsystem (`dinodental.models.teethsam_3d`)

Autonomous multimodal 3D intraoral surface segmentation, dental arch alignment, and digital twin reconstruction based on the AAAI-2026 3DTeethSAM architecture (PEGNet + SAM2).

## Architecture Pipeline

```
3D Mesh (.obj / .stl)
   │
   ▼
1. Canonical PCA Arch Alignment & Occlusal Plane Normalization
   │
   ▼
2. Multi-Perspective Neural Ray-Casting (5 Canonical Views via PyTorch3D / trimesh)
   │
   ▼
3. Zero-Shot SAM 2 FDI View Prompting & Boundary Generation
   │
   ▼
4. 3D Surface Back-Projection & Dual-Energy Graph-Cut Smoothing (PyMaxflow)
   │
   ▼
5. Multimodal Digital Twin (.obj / .mtl) with FDI Vertex Grouping & Pathologies
```

## Key Modules

- **`engine.py`**: `TeethSAMInferenceEngine` — Core deep learning segmentation engine.
- **`segmenter.py`**: `MeshSegmenter3D` — High-level clinical orchestrator.
- **`projector.py`**: `ToothProjector` — Multi-view ray-tracing and visibility rasterization.
- **`digital_twin.py`**: `export_unity_grouped_obj`, `FaultLifter` — Lifts 2D YOLO detections and caries onto 3D tooth vertices and exports anatomical Wavefront OBJ structures for Unity/WebGL rendering.

## Quick Python Usage

```python
from dinodental.models.teethsam_3d import MeshSegmenter3D, export_unity_grouped_obj

# Segment 3D intraoral scan
segmenter = MeshSegmenter3D()
result = segmenter.segment_mesh("patient_scan.obj")

# Export grouped 3D digital twin
export_unity_grouped_obj(
    mesh_path="patient_scan.obj",
    labels=result.vertex_labels,
    output_path="digital_twin.obj",
)
```

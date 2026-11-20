# 15. 3D Intraoral Surface Segmentation & Multimodal Digital Twin

**Date:** November 17, 2026  
**Environment:** MOHESR-HPC (`gpu3` — NVIDIA A100-SXM4-80GB MIG `1g.20gb`, 20 GB VRAM)  
**Deep Learning Backbones:** 3DTeethSAM (AAAI 2026 PEGnet + SAM 2) + Ultralytics SAM 2.1 Tiny (`sam2.1_t.pt`) + DINOv3-Base Faster R-CNN (`dinov3b_caries/best.pt`)  
**Components:** `src/dinodental/surface3d/` (`teethsam_engine.py`, `segmenter.py`, `fdi_constants.py`, `unity_exporter.py`)  
**Deployment:** Interactive Gradio Web App (`app_gradio.py`) on Slurm Compute Node `gpu3`

---

## 15.1 Executive Summary & Clinical Motivation

Modern dental practice relies heavily on two complementary imaging modalities:
1. **2D Clinical Radiography / Intraoral Photography (IOP):** Provides high-resolution visual evidence of active caries lesions, demineralization, and color shifts.
2. **3D Intraoral Surface Scanning (IOS):** Captures high-fidelity geometric dental arches (.stl / .obj) for orthodontic planning, prosthodontics, and digital twin simulation.

Historically, these two modalities operated in complete isolation. Practitioners were forced to manually correlate 2D caries findings with 3D tooth anatomy. **DinoDental Multimodal 3D** introduces an end-to-end automated system that bridges 2D visual diagnosis and 3D geometric surface segmentation:
- **Pure 3D Deep Learning Segmentation:** Incorporates official AAAI-2026 **3DTeethSAM** (Point-Enhanced Graph Network + SAM 2 multi-view projection) to label each tooth with its international FDI number (`18..28` for upper, `48..38` for lower) and segment gingival tissue (`gum_00`).
- **Closed-Form PCA Canonical Orientation:** Eliminates manual coordinate alignment using mathematical covariance analysis and parabolic arch breadth gradients—zero training required.
- **Multimodal Pathology Synchronization:** Caries localized on 2D images by DINOv3-Base immediately colorize the corresponding 3D teeth in high-visibility **🔴 Diagnostic Red** (`#E74C3C`), healthy sound teeth in **🟢 Clinical Green** (`#2ECC71`), and gingival tissue in **🌸 Natural Pink** (`#DC96AF`).
- **Unity-Ready Digital Twin Export:** Exports grouped multi-object OBJ meshes (`o tooth_XX`, `o gum_00`) and colorized GLB models directly into dental AR/VR workflows.

---

## 15.2 3D Architecture & Multi-View Projection (3DTeethSAM)

![3DTeethSAM Visual Benchmark Comparison on 3D Dental Surface Segmentation](assets/papers/3dteethsam_fig4_visual_comparison.png)

Rather than processing irregular 3D point clouds directly with heavy 3D voxel convolutions, DinoDental leverages 3DTeethSAM's multi-view projective framework:

```mermaid
flowchart TD
    Scan["Raw Intraoral Scan (.stl / .obj)"] --> Norm["Automated PCA Canonical Alignment<br/>(Monotonic Arch Breadth Gradient)"]
    Norm --> Decim["Fast Quadric Decimation<br/>(Target: ~30,000 Vertices / 60,000 Faces)"]
    Decim --> Cameras["7 Canonical Virtual Cameras<br/>(Buccal, Lingual, Palatal, Occlusal)"]
    
    subgraph DL ["3DTeethSAM Multi-View Deep Learning"]
        Cameras --> MultiRender["PyTorch3D Neural Rasterization (512x512)"]
        MultiRender --> PEGnet["PEGnet (DGAP Backbone + Hieradet)"]
        PEGnet --> SAM2["SAM 2 Prompt Refiner & Mask Decoder"]
        SAM2 --> ViewMasks["2D Multi-View Tooth Probability Masks"]
    end
    
    ViewMasks --> Raycast["Ray-Casting & Multi-View Visibility Projection"]
    Raycast --> GraphCut["Graph-Cut Global Energy Minimization"]
    GraphCut --> FDILabel["Per-Vertex FDI Tooth Labels"]
    
    FDILabel --> Sync["Multimodal Pathology Synchronization<br/>(2D DINOv3 Caries ➔ 3D Red/Green Coloring)"]
    Sync --> Viewer["Single-Page Interactive 3D Viewer (height=650)"]
    Sync --> Export["Unity Grouped OBJ & Colorized GLB Assets"]
```

### 15.2.1 3D Intraoral Mesh Benchmarks (Teeth3DS)

![Teeth3DS 3D Intraoral Mesh Annotation & Preprocessing Workflow](assets/papers/teeth3ds_fig1_annotation_workflow.png)

![Teeth3DS Benchmark Comparison of 3D Mesh Segmentation Methods](assets/papers/teeth3ds_fig4_segmentation_comparison.png)

### Canonical 7-View Configuration
The mesh is rendered from 7 pre-computed canonical camera viewpoints (Elevation, Azimuth in degrees):
- **View 0:** `[10°, 0°]` — Frontal buccal view
- **View 1:** `[10°, 45°]` — Right buccal view (Quadrant 1 / Quadrant 4)
- **View 2:** `[10°, 315°]` — Left buccal view (Quadrant 2 / Quadrant 3)
- **View 3:** `[320°, 0°]` — Lingual / palatal view
- **View 4:** `[315°, 45°]` — Lingual right view
- **View 5:** `[315°, 315°]` — Lingual left view
- **View 6:** `[60°, 0°]` — Occlusal biting surface view

---

## 15.3 Invariant Automated Canonical Orientation via PCA

Intraoral scans from clinical scanners (e.g., 3Shape, Medit, iTero) arrive in arbitrary coordinate systems. To enable zero-shot deep learning inference without geometric fallbacks, DinoDental implements a closed-form canonical orientation algorithm:

### 1. Principal Component Analysis (Covariance Decomposition)
Given centered vertex matrix $\mathbf{V}_c = \mathbf{V} - \boldsymbol{\mu}$, we compute the $3 \times 3$ covariance matrix:
$$\mathbf{\Sigma} = \frac{1}{N} \mathbf{V}_c^T \mathbf{V}_c = \mathbf{U} \mathbf{\Lambda} \mathbf{U}^T$$
Sorting eigenvalues in descending order $\lambda_0 \ge \lambda_1 \ge \lambda_2$:
- $\mathbf{u}_2$ corresponds to the **smallest variance** $\lambda_2$ (the occlusal thickness perpendicular to the arch plane).
- $\mathbf{u}_0, \mathbf{u}_1$ span the in-plane arch geometry (transverse width and sagittal depth).

### 2. Occlusal Normal (+Z) Crown Verification
The chewing surfaces of dental crowns face outwards into the oral cavity. We align the $Z$-axis with outward surface normals:
$$\bar{n}_z = \frac{1}{|F|} \sum_{f \in F} \mathbf{n}_f \cdot \mathbf{u}_2$$
If $\bar{n}_z < 0$, we invert $\mathbf{z} = -\mathbf{u}_2$. Thus, biting crowns always face $+Z$ directly toward canonical cameras.

### 3. Monotonic Arch Breadth Gradient (Sagittal vs. Transverse)
Human dental arches follow an expanding parabolic curve: the anterior incisor span is narrow ($\approx 30\text{--}35\text{ mm}$), while posterior molars expand to $\approx 55\text{--}70\text{ mm}$. We slice the mesh along candidate axes and evaluate the transverse span gradient:
$$\frac{d(\text{arch width})}{dy} > 0$$
- The axis exhibiting the highest monotonic breadth gradient is designated as the true sagittal axis $\mathbf{y}$.
- If the gradient is negative, $\mathbf{y} = -\mathbf{y}$, ensuring anterior incisors sit at $-Y$ (minimum $Y$) and posterior molars sit at $+Y$ (maximum $Y$).

### 4. Right-Handed Orthogonal System
We construct the transverse axis via vector cross product:
$$\mathbf{x} = \frac{\mathbf{y} \times \mathbf{z}}{\|\mathbf{y} \times \mathbf{z}\|}, \quad \mathbf{y} = \frac{\mathbf{z} \times \mathbf{x}}{\|\mathbf{z} \times \mathbf{x}\|}$$
This guarantees a strictly rigid rotation matrix $\mathbf{R} = [\mathbf{x}; \mathbf{y}; \mathbf{z}]$ with $\det(\mathbf{R}) = +1.0$ (no mirroring, reflections, or shearing).

---

## 15.4 Upper Maxilla vs. Lower Mandible Clinical Orientation

Clinical intraoral photographs adhere to distinct photographic conventions:

| Anatomical Arch | 2D Photographic Convention | 3D Clinical Transformation |
| :--- | :--- | :--- |
| **Upper Maxilla** | Incisors at **TOP** ($+Y$), Molars at **BOTTOM** ($-Y$), Patient Right on Left ($-X$), Crowns facing viewer ($+Z$) | Rotate $180^\circ$ around $Z$: $(x, y, z) \to (-x, -y, z)$ |
| **Lower Mandible** | Incisors at **BOTTOM** ($-Y$), Molars at **TOP** ($+Y$), Patient Right on Left ($-X$), Crowns facing viewer ($+Z$) | **Identity (no rotation)**: Canonical space already matches the 2D view |

By treating maxillary and mandibular geometry with perspective-specific clinical logic, the 3D model orientation in the viewer and exported files matches the 2D photographic panel directly above it.

---

## 15.5 Multimodal Pathology Synchronization

When a 2D intraoral photograph and a 3D mesh are submitted together in **Unified Mode**:
1. **2D Pipeline:** Detects FDI tooth boxes (YOLO26m), segments tooth masks (SAM 2.1 Tiny), and locates active caries lesions (DINOv3-Base).
2. **Spatial Binding:** Matches caries lesions to specific FDI tooth instances, yielding the set of carious FDI teeth:
   $$\mathcal{T}_{\text{caries}} = \{ \text{FDI}_i \mid \text{tooth}_i \text{ has active caries} \}$$
3. **3D Surface Coloring:**
   - Vertices belonging to tooth $\text{FDI}_k \in \mathcal{T}_{\text{caries}}$ are colored **🔴 Diagnostic Red** (`#E74C3C` / `[231, 76, 60]`).
   - Vertices belonging to sound teeth $\text{FDI}_k \notin \mathcal{T}_{\text{caries}}$ are colored **🟢 Healthy Green** (`#2ECC71` / `[46, 204, 113]`).
   - Vertices assigned to gingiva (`gum_00`) are colored **🌸 Natural Pink** (`#DC96AF` / `[220, 150, 175]`).

---

## 15.6 Single-Page Clinical Dashboard UI

The user interface in `app_gradio.py` was refactored from tabbed sub-pages to a unified, stacked clinical layout:
- **Top Panel:** Full-width 2D diagnostics with **SAM 2.1 Status (Sound vs Caries)** set as the default active tab.
- **Bottom Panel:** Dedicated 650px interactive 3D Model3D viewer (`display_mode="solid"`), positioned directly underneath the 2D results.
- **Export Section:** One-click downloads for:
  - `Unity Grouped OBJ (.obj)`: Multi-object mesh with tagged objects (`o tooth_11`, `o gum_00`) and `.mtl` material definitions.
  - `Colorized Model (.glb)`: Self-contained binary GLTF with vertex colors for web rendering and 3D viewers.

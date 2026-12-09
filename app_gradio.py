#!/usr/bin/env python3
"""Gradio Web UI for the Integrated DinoDental Diagnostic Pipeline.

Combines:
1. Unified 32-Class YOLO26m MoLoRA tooth detector (Stage 2 Champion, 94.62% DSC)
   directly processing any intraoral perspective (front, upper, lower, lateral)
   with validated `post_0.15_0.15_iou_off` post-processing
2. Sub-millimeter MobileSAM (`mobile_sam.pt`) tooth instance segmentation
3. DINOv3-Base Faster R-CNN unified caries detector (`dinov3b_caries/best.pt`)
4. Spatial containment + IoU + SAM-mask caries-to-tooth binding & clinical report
5. 3D Intraoral Digital Twin with synchronized pathology color mapping
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
for p in (REPO_ROOT / "src", REPO_ROOT / "src" / "detection", REPO_ROOT / "detection", REPO_ROOT):
    if str(p) not in sys.path and p.exists():
        sys.path.insert(0, str(p))

from dinodental.pipeline import DentalCaseOutput, DinoDentalPipeline

_PIPELINE_LOCK = threading.Lock()
_CACHED_PIPELINE: DinoDentalPipeline | None = None
_CACHED_DEVICE: str | None = None


def resolve_device(requested: str | None = None) -> str:
    """Resolve compute device cleanly, falling back to CPU if CUDA is unavailable."""
    if requested:
        req = requested.strip()
        if ("cuda" in req.lower() or req.isdigit()) and not torch.cuda.is_available():
            return "cpu"
        return req
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def get_pipeline(
    device: str = "cuda:0",
    yolo_conf: float = 0.15,
    caries_thr: float = 0.25,
    molora_weights: str | Path | None = None,
    sam_weights: str | Path = "mobile_sam.pt",
    caries_checkpoint: str | Path = "dinov3b_caries/best.pt",
) -> DinoDentalPipeline:
    """Thread-safe singleton loader for Unified 32-Class MoLoRA + MobileSAM + DINOv3 Caries."""
    global _CACHED_PIPELINE, _CACHED_DEVICE
    target_device = resolve_device(device)
    with _PIPELINE_LOCK:
        if _CACHED_PIPELINE is not None and _CACHED_DEVICE == target_device:
            return _CACHED_PIPELINE

        resolved_molora = molora_weights or os.environ.get("DINO_MOLORA_WEIGHTS", None)
        print(
            f"[DinoDental UI] Loading champion unified models on {target_device}: "
            f"MoLoRA 32-class (conf={yolo_conf}), SAM={sam_weights}, Caries={caries_checkpoint}"
        )
        pipe = DinoDentalPipeline.build_unified_molora(
            molora_weights=resolved_molora,
            sam_weights=sam_weights,
            device=target_device,
            yolo_conf=yolo_conf,
            yolo_imgsz=1024,
            use_dinov3_caries=True,
            caries_checkpoint=caries_checkpoint,
            caries_score_thr=caries_thr,
        )
        # Warm DINOv3 Caries detector in-process at startup
        if pipe.caries_detector is not None:
            pipe.caries_detector._ensure_model()

        _CACHED_PIPELINE = pipe
        _CACHED_DEVICE = target_device
        return pipe


def _draw_tag(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    scale: float = 0.55,
    thickness: int = 2,
) -> None:
    """Draw a legible filled text badge above a bounding box or centroid."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x1 = max(0, min(w - tw - 8, x))
    y1 = max(0, y - th - baseline - 6)
    y2 = min(h, y1 + th + baseline + 6)
    cv2.rectangle(canvas, (x1, y1), (min(w, x1 + tw + 8), y2), bg_color, -1)
    cv2.putText(
        canvas,
        text,
        (x1 + 4, max(th + 2, y2 - baseline - 2)),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def render_diagnostic_panels(
    image_bgr: np.ndarray,
    output: DentalCaseOutput,
    view_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build RGB visual panels matching the 4-panel clinical diagnostic layout."""
    h, w = image_bgr.shape[:2]
    scale = max(0.45, min(1.1, w / 1600.0))
    thick = 2 if w >= 900 else 1

    pred = output.view_predictions.get(view_key)
    tooth_instances = pred.instances if pred is not None else []
    caries_detections = output.fault_detections_by_view.get(view_key, [])
    carious_fdis = {
        t.fdi for t in output.teeth
        if any("caries" in f.fault_name.lower() or f.fault_name.lower() in ("d", "decay", "cavity") for f in t.faults)
    }

    # Panel 2: YOLO26m FDI Tooth Detections
    vis_yolo = image_bgr.copy()
    for inst in tooth_instances:
        x1, y1, x2, y2 = [int(round(v)) for v in inst.bbox]
        cv2.rectangle(vis_yolo, (x1, y1), (x2, y2), (0, 210, 90), thick)
        lbl = f"#{inst.fdi} {inst.score:.2f}" if inst.fdi is not None else f"{inst.score:.2f}"
        _draw_tag(vis_yolo, lbl, x1, y1, (0, 150, 60), scale=scale, thickness=thick)

    # Panel 3: DINOv3 Caries Detections
    vis_caries = image_bgr.copy()
    for det in caries_detections:
        bbox = det.get("bbox", [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        score = float(det.get("score", det.get("confidence", 0.0)))
        cname = str(det.get("class_name", "Caries"))
        cv2.rectangle(vis_caries, (x1, y1), (x2, y2), (40, 30, 230), thick + 1)
        _draw_tag(vis_caries, f"{cname} {score:.2f}", x1, y1, (30, 20, 190), scale=scale, thickness=thick)

    # Panel 4: Untrained SAM 2.1 Tiny Tooth Masks (Green = Sound, Red = Carious) + Caries Boxes
    vis_sam = image_bgr.copy()
    overlay = image_bgr.copy()
    n_sound = 0
    n_carious = 0
    for inst in tooth_instances:
        mask = inst.mask
        if mask is None or not mask.any():
            continue
        is_carious = inst.fdi in carious_fdis
        if is_carious:
            n_carious += 1
            fill_bgr, edge_bgr = (30, 30, 235), (0, 0, 255)
        else:
            n_sound += 1
            fill_bgr, edge_bgr = (30, 200, 70), (0, 255, 100)

        overlay[mask] = fill_bgr
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_sam, contours, -1, edge_bgr, thick)

        if inst.fdi is not None:
            ys, xs = np.where(mask)
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            cv2.putText(
                vis_sam,
                f"#{inst.fdi}",
                (max(0, cx - 18), max(16, cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale + 0.1,
                (255, 255, 255),
                thick,
                cv2.LINE_AA,
            )

    vis_sam = cv2.addWeighted(overlay, 0.38, vis_sam, 0.62, 0)
    for det in caries_detections:
        bbox = det.get("bbox", [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            score = float(det.get("score", det.get("confidence", 0.0)))
            cv2.rectangle(vis_sam, (x1, y1), (x2, y2), (0, 220, 255), thick)
            _draw_tag(vis_sam, f"Caries {score:.2f}", x1, y1, (20, 20, 200), scale=scale, thickness=thick)

    orig_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    yolo_rgb = cv2.cvtColor(vis_yolo, cv2.COLOR_BGR2RGB)
    caries_rgb = cv2.cvtColor(vis_caries, cv2.COLOR_BGR2RGB)
    sam_rgb = cv2.cvtColor(vis_sam, cv2.COLOR_BGR2RGB)

    grid_rgb = _compose_2x2_grid(
        [
            ("1. Original Image", orig_rgb),
            (f"2. YOLO26m [{view_key.upper()}] ({len(tooth_instances)} Teeth)", yolo_rgb),
            (f"3. DINOv3 Caries ({len(caries_detections)} Detected)", caries_rgb),
            (f"4. SAM 2.1 Tiny Status ({n_sound} Sound | {n_carious} Caries)", sam_rgb),
        ]
    )
    return sam_rgb, yolo_rgb, caries_rgb, grid_rgb


def _compose_2x2_grid(
    titled_panels: list[tuple[str, np.ndarray]],
    tile_max_width: int = 960,
    banner_h: int = 44,
) -> np.ndarray:
    """Assemble four RGB images into a crisp 2x2 titled grid without matplotlib overhead."""
    rendered: list[np.ndarray] = []
    target_w = min(tile_max_width, max(p.shape[1] for _, p in titled_panels))
    base_h, base_w = titled_panels[0][1].shape[:2]
    target_h = max(64, int(round(base_h * (target_w / max(1, base_w)))))

    for title, img in titled_panels:
        resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        banner = np.full((banner_h, target_w, 3), (24, 28, 36), dtype=np.uint8)
        cv2.putText(
            banner,
            title,
            (14, banner_h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (240, 244, 248),
            2,
            cv2.LINE_AA,
        )
        rendered.append(np.vstack([banner, resized]))

    pad_v = np.full((rendered[0].shape[0], 8, 3), (12, 14, 18), dtype=np.uint8)
    top = np.hstack([rendered[0], pad_v, rendered[1]])
    bot = np.hstack([rendered[2], pad_v, rendered[3]])
    pad_h = np.full((8, top.shape[1], 3), (12, 14, 18), dtype=np.uint8)
    return np.vstack([top, pad_h, bot])


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert dict keys to str and numpy types to JSON-native primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def run_diagnosis(
    image_rgb: np.ndarray | None,
    caries_thr: float,
    yolo_conf: float,
    case_id: str,
    device: str = "cuda:0",
    view_label: str = "unified",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, str, dict[str, Any], set[int]]:
    """Gradio callback running Unified 32-Class MoLoRA + MobileSAM + DINOv3 Caries end-to-end."""
    if image_rgb is None:
        raise gr.Error("Please upload an intraoral dental image first.")

    t0 = time.perf_counter()
    pipe = get_pipeline(device=device, yolo_conf=yolo_conf, caries_thr=caries_thr)

    # Apply interactive threshold updates per request
    pipe.tooth_pipeline.detector.conf = float(yolo_conf)
    if pipe.caries_detector is not None:
        pipe.caries_detector.score_thr = float(caries_thr)

    if image_rgb.ndim == 2:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    elif image_rgb.shape[2] == 4:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2RGB)

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    clean_view = (view_label or "unified").strip().lower()
    cid = (case_id or "PATIENT-EXAM-01").strip() or "PATIENT-EXAM-01"

    output = pipe.run_image(
        image=image_bgr,
        view_label=clean_view,
        case_id=cid,
        caries_score_thr=float(caries_thr),
    )
    elapsed_s = time.perf_counter() - t0

    sam_rgb, yolo_rgb, caries_rgb, grid_rgb = render_diagnostic_panels(image_bgr, output, clean_view)
    caries_list = output.fault_detections_by_view.get(clean_view) or next(iter(output.fault_detections_by_view.values()), [])

    carious_fdis = {
        t.fdi for t in output.teeth
        if any("caries" in f.fault_name.lower() or f.fault_name.lower() in ("d", "decay", "cavity") for f in t.faults)
    }

    report_md = (
        f"*⚡ **Unified 32-Class MoLoRA Detector** (Stage 2 Champion, 94.62% DSC) "
        f"| Inference: `{elapsed_s:.2f}s` on `{resolve_device(device)}` "
        f"| YOLO conf: `{yolo_conf:.2f}` (`post_0.15_0.15_iou_off`) "
        f"| Caries thr: `{caries_thr:.2f}`*\n\n"
        + output.report.full_text
    )

    payload = output.to_dict()
    payload["inference_seconds"] = round(elapsed_s, 3)
    payload["caries_detections"] = caries_list
    payload["caries_teeth_fdi"] = sorted(list(carious_fdis))
    return grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, _to_json_safe(payload), carious_fdis


def create_demo(device: str = "cuda:0", default_yolo_conf: float = 0.15, default_caries_thr: float = 0.25) -> gr.Blocks:
    """Build the Gradio Blocks application with unified 2D diagnostics and 3D surface segmentation."""
    with gr.Blocks(title="DinoDental Clinical AI Diagnostics") as demo:
        gr.Markdown(
            """
            # 🦷 DinoDental: Multimodal 2D + 3D Clinical Diagnostics & Unity Digital Twin
            **Unified Diagnostic Architecture:**
            - **2D Tooth Identification & Segmentation:** Unified 32-Class **YOLO26m MoLoRA** (Stage 2 Champion, 94.62% DSC) + **MobileSAM** (`mobile_sam.pt`)
              *Directly processes Frontal, Upper Occlusal, Lower Occlusal, and Lateral captures with Zero View Classification Error.*
            - **2D Deep Caries Localization:** **DINOv3-Base Faster R-CNN** (`dinov3b_caries/best.pt`)
            - **3D Surface Segmentation & Pathology Synchronization:** Multi-View Camera Projection, FDI surface binding, and **Unity Multi-Object OBJ/GLB Exporter**
            - **Synchronized Pathology Coloring:** 🔴 **Red** for teeth with detected caries | 🟢 **Green** for healthy/sound teeth | 🌸 **Soft Pink** for gingival tissue (`gum_00`)
            """
        )

        # ==============================================================
        # UNIFIED INPUT PANEL (2D & 3D on the Same Page)
        # ==============================================================
        with gr.Row():
            # Column 1: 2D Clinical Radiography / Photography Inputs
            with gr.Column(scale=1):
                gr.Markdown("### 🩺 1. 2D Intraoral Image Diagnostics")
                in_img = gr.Image(type="numpy", label="Upload Intraoral Photo / Radiograph")
                with gr.Row():
                    in_caries_thr = gr.Slider(
                        minimum=0.05,
                        maximum=0.85,
                        step=0.05,
                        value=default_caries_thr,
                        label="DINOv3 Caries Threshold",
                    )
                    in_yolo_conf = gr.Slider(
                        minimum=0.05,
                        maximum=0.60,
                        step=0.05,
                        value=default_yolo_conf,
                        label="MoLoRA Tooth Confidence (Best: 0.15)",
                    )
                in_case = gr.Textbox(value="PATIENT-EXAM-01", label="Case / Patient ID")

            # Column 2: 3D Intraoral Scan Inputs (Direct STL/OBJ Upload)
            with gr.Column(scale=1):
                gr.Markdown("### 🦷 2. 3D Intraoral Surface Mesh")
                in_3d_file = gr.File(
                    label="Upload 3D Mesh (.stl, .obj)",
                    file_types=[".stl", ".obj"],
                )
                in_arch_type = gr.Radio(
                    choices=[("Upper Maxilla", "upper"), ("Lower Mandible", "lower")],
                    value="upper",
                    label="Dental Arch Type",
                )
                in_auto_decimate = gr.Checkbox(
                    value=True,
                    label="⚡ Auto-Decimate Dense Meshes (Recommended for STLs)",
                    info="Downsamples scans to AI canonical resolution for 3x faster processing and crisp tooth margins. Uncheck to keep raw vertex count.",
                )
                in_target_points = gr.Slider(
                    minimum=15000,
                    maximum=60000,
                    value=30000,
                    step=5000,
                    label="Target Resolution (Points / Vertices)",
                    info="Default: 30,000 points (~60,000 faces). Optimal for 3DTeethSAM accuracy and real-time Unity rendering.",
                )
                in_scale_unity = gr.Checkbox(
                    value=True,
                    label="Scale Coordinates to Unity Meters (0.001x)",
                )
                in_fuse_templates = gr.Checkbox(
                    value=True,
                    label="🦷 Fuse ToothFairy3 Anatomy (Roots + Dentin + Pulp Cavity)",
                    info="Fuses 3DTeethSAM crowns with aligned ToothFairy3 roots, inner dentin, and pulp cavity/canals.",
                )
                in_predict_landmarks = gr.Checkbox(
                    value=True,
                    label="📍 Predict 3D Landmarks (3DTeethLand)",
                    info="Detects 6-class anatomical landmarks on every new patient scan & guides 6-DoF alignment.",
                )
                in_template_detail = gr.Slider(
                    minimum=10,
                    maximum=100,
                    value=100,
                    step=5,
                    label="Template Mesh Detail (% Retained — Higher = Less Decimation)",
                    info="Controls decimation of added CBCT roots, dentin & pulp. 100% = full high-res templates; lower values simplify templates for smaller Unity exports.",
                )

        # Quick-Load Clinical Examples (paired 2D occlusal photo + 3D STL + Arch Type)
        examples_dir = REPO_ROOT / "examples" / "gradio"
        example_rows: list[list[Any]] = []
        upper_stl = examples_dir / "ios_upper.stl"
        lower_stl = examples_dir / "ios_lower.stl"
        upper_img = examples_dir / "occlusal_upper.jpg"
        lower_img = examples_dir / "occlusal_lower.jpg"
        if upper_stl.exists():
            example_rows.append([
                str(upper_img) if upper_img.exists() else None,
                str(upper_stl),
                "upper",
                "EXAMPLE-UPPER-01",
            ])
        if lower_stl.exists():
            example_rows.append([
                str(lower_img) if lower_img.exists() else None,
                str(lower_stl),
                "lower",
                "EXAMPLE-LOWER-01",
            ])
        if example_rows:
            gr.Examples(
                examples=example_rows,
                inputs=[in_img, in_3d_file, in_arch_type, in_case],
                label="⚡ Quick-Load Clinical Examples (Click a row to load 2D Photo + 3D STL + Arch Type)",
                cache_examples=False,
            )

        # Action Buttons
        with gr.Row():
            btn_unified = gr.Button("🚀 Run Unified 2D + 3D Diagnostics (Sync Caries ➔ 3D Red/Green)", variant="primary", size="lg")
            btn_run_2d = gr.Button("🩺 Run 2D Diagnosis Only", variant="secondary")
            btn_run_3d = gr.Button("🦷 Segment 3D Mesh Only", variant="secondary")

        # ==============================================================
        # UNIFIED OUTPUT PANEL (2D Diagnostics on Top, 3D Scan Below)
        # ==============================================================
        gr.Markdown("---")
        gr.Markdown("## 📸 1. 2D Clinical Radiography / Photography Diagnostics")
        with gr.Tabs():
            with gr.Tab("🩺 MobileSAM Status (Sound vs Caries)", id="tab_sam"):
                out_sam = gr.Image(type="numpy", label="Clinical Status (🟢 Green = Sound | 🔴 Red = Caries + Lesion Boxes)")
            with gr.Tab("📊 4-Panel Diagnostic Overview", id="tab_grid"):
                out_grid = gr.Image(type="numpy", label="Original | MoLoRA 32-Class | DINOv3 Caries | MobileSAM Status")
            with gr.Tab("🦷 Unified MoLoRA 32-Class FDI Detections", id="tab_yolo"):
                out_yolo = gr.Image(type="numpy", label="Unified MoLoRA Tooth Boxes & FDI Labels")
            with gr.Tab("🔍 DINOv3 Caries Localizations", id="tab_caries"):
                out_caries = gr.Image(type="numpy", label="DINOv3-Base Caries Detections")

        gr.Markdown("---")
        gr.Markdown("## 🦷 2. 3D Intraoral Digital Twin (Pathology Mapped)")
        with gr.Tabs():
            with gr.Tab("🦷 Surface Scan (FDI / Pathology)", id="tab_3d_surface"):
                out_3d_surface = gr.Model3D(
                    label="Original Segmented Surface Scan (FDI / Caries Colors)",
                    display_mode="solid",
                    height=650,
                )
            with gr.Tab("🧊 Fused Solid Anatomy (Surface + Roots/Dentin/Pulp)", id="tab_3d_solid"):
                out_3d_model = gr.Model3D(
                    label="Fused Unity Digital Twin (Original Surface Crowns + CBCT Roots, Dentin & Pulp)",
                    display_mode="solid",
                    height=650,
                )
            with gr.Tab("🔬 Translucent X-Ray Anatomy (Surface + Dentin + Pulp)", id="tab_3d_xray"):
                out_3d_xray = gr.Plot(
                    label="Interactive Translucent 3D Anatomy (Click legend to toggle layers)",
                )
        with gr.Row():
            out_fbx_download = gr.File(label="Download Unity Multi-Object FBX (.fbx)")
            out_obj_download = gr.File(label="Download Unity Grouped OBJ (.obj)")
            out_glb_download = gr.File(label="Download Colorized Model (.glb)")
            out_landmarks_download = gr.File(label="Download 3D Landmarks (.json)")

        gr.Markdown("---")
        out_report = gr.Markdown(label="Clinical Odontogram & Pathology Mapping Report")
        with gr.Accordion("Structured Findings JSON", open=False):
            out_json = gr.JSON()

        # ------------------------------------------------------------------
        # Unified Pipeline Execution Handler
        # ------------------------------------------------------------------
        def _execute(img, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, fuse_templates, predict_landmarks, template_detail_pct, mode):
            if mode == "2d_only" and img is None:
                raise gr.Error("⚠️ Please upload a 2D intraoral photograph or radiograph.")
            if mode == "3d_only" and mesh_file is None:
                raise gr.Error("⚠️ Please upload a 3D intraoral scan mesh (.stl or .obj).")
            if mode == "unified" and img is None and mesh_file is None:
                raise gr.Error("⚠️ Please upload a 2D image, a 3D mesh, or both to begin diagnosis.")

            grid_rgb, sam_rgb, yolo_rgb, caries_rgb = None, None, None, None
            report_2d_md = ""
            payload_2d = None
            carious_fdis = set()

            # 1. 2D Clinical Diagnosis (Direct Unified 32-Class Processing)
            if img is not None and mode in ("unified", "2d_only"):
                grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_2d_md, payload_2d, carious_fdis = run_diagnosis(
                    image_rgb=img,
                    caries_thr=c_thr,
                    yolo_conf=y_conf,
                    case_id=cid,
                    device=device,
                    view_label="unified",
                )

            # 2. 3D Surface Mesh Segmentation, ToothFairy3 Template Fusion & Pathology Color Mapping
            out_surface_glb_path = None
            out_glb_path = None
            out_obj_path = None
            out_fbx_path = None
            out_landmarks_path = None
            xray_fig = None
            res_3d = None
            caries_to_pass = None

            mesh_path_str = (
                (mesh_file.name if hasattr(mesh_file, "name") else str(mesh_file))
                if mesh_file is not None
                else None
            )

            if mesh_path_str is not None and mode in ("unified", "3d_only"):
                from dinodental.surface3d import MeshSegmenter3D, build_xray_plotly_figure
                segmenter = MeshSegmenter3D(device=device)

                m_path = Path(mesh_path_str)
                examples_dir_resolved = (REPO_ROOT / "examples" / "gradio").resolve()
                out_dir_3d = (
                    Path(tempfile.mkdtemp(prefix="dinodental_3d_"))
                    if m_path.parent.resolve() == examples_dir_resolved
                    else m_path.parent
                )
                target_faces = int(target_points * 2) if target_points else 60000

                caries_to_pass = carious_fdis if (mode == "unified" and img is not None) else None

                res_3d = segmenter.segment_and_export_unity(
                    mesh_path=m_path,
                    labels_json_path=None,
                    output_dir=out_dir_3d,
                    arch_type=arch,
                    scale_to_meters=scale_meters,
                    auto_decimate=auto_decimate,
                    target_faces=target_faces,
                    caries_teeth=caries_to_pass,
                    fuse_templates=bool(fuse_templates),
                    template_decimation_ratio=float(template_detail_pct or 100) / 100.0,
                    export_fbx=True,
                    predict_landmarks=bool(predict_landmarks),
                )

                out_surface_glb_path = str(res_3d["output_surface_glb"]) if res_3d.get("output_surface_glb") else None
                out_glb_path = str(res_3d["output_glb"])
                out_obj_path = str(res_3d["output_obj"])
                out_fbx_path = str(res_3d["output_fbx"]) if res_3d.get("output_fbx") else None
                out_landmarks_path = str(res_3d["output_landmarks_json"]) if res_3d.get("output_landmarks_json") else None
                if res_3d.get("exported_parts"):
                    xray_fig = build_xray_plotly_figure(
                        res_3d["exported_parts"],
                        caries_teeth=caries_to_pass,
                        patient_landmarks=res_3d.get("landmarks"),
                    )

            # 3. Assemble Clinical Report
            report_sections = []
            if report_2d_md:
                report_sections.append(report_2d_md)

            if res_3d is not None:
                teeth_list = res_3d.get("detected_teeth", [])
                caries_found = res_3d.get("caries_teeth_found", [])
                healthy_found = res_3d.get("healthy_teeth_found", [])
                fusion_info = res_3d.get("fusion_summary", {}) or {}

                sec = [
                    "## 🦷 3D Intraoral Digital Twin Anatomical Segmentation",
                    f"- **Source Mesh:** `{Path(mesh_path_str).name}`",
                    f"- **Mesh Resolution:** `{res_3d['total_vertices']:,}` vertices | `{res_3d['total_faces']:,}` faces (Decimated: `{auto_decimate}`)",
                    f"- **Gingival Palate (`gum_00`):** `{res_3d.get('gum_faces', 0):,}` faces (🌸 Natural Pink)",
                ]
                lm_info = res_3d.get("landmarks")
                if lm_info:
                    sec.append(
                        f"- **3DTeethLand Scan Landmarks:** ✅ Detected `{lm_info.get('total_landmarks', 0)}` landmarks "
                        f"across `{len(lm_info.get('per_tooth', {}))}` teeth (exported as `{Path(out_landmarks_path).name}`)"
                        if out_landmarks_path
                        else f"- **3DTeethLand Scan Landmarks:** ✅ Detected `{lm_info.get('total_landmarks', 0)}` landmarks across `{len(lm_info.get('per_tooth', {}))}` teeth"
                    )
                elif predict_landmarks:
                    sec.append("- **3DTeethLand Scan Landmarks:** ⚠️ Unavailable (using anatomical arch-frame alignment fallback)")
                if fusion_info.get("applied"):
                    align_counts = fusion_info.get("align_method_counts", {})
                    align_str = ", ".join(f"{k}:{v}" for k, v in align_counts.items()) if align_counts else "6dof"
                    sec.append(
                        f"- **ToothFairy3 3-Layer Fusion:** ✅ Applied to `{len(fusion_info.get('matched_teeth', []))}` teeth "
                        f"in `{fusion_info.get('elapsed_seconds', 0):.2f}s` on `{fusion_info.get('device', 'cpu')}` "
                        f"(Outer+Roots, Dentin, Pulp Cavity | Alignment: `{align_str}` | Template Detail: `{fusion_info.get('template_detail_pct', 100)}%`)"
                    )
                elif fuse_templates:
                    sec.append(
                        f"- **ToothFairy3 3-Layer Fusion:** ⚠️ Skipped (`{fusion_info.get('reason', 'unavailable')}`)"
                    )
                if caries_to_pass is not None:
                    sec.append(
                        f"- **Synchronized Pathology Mapping:** 🔴 **{len(caries_found)} Caries Teeth** | 🟢 **{len(healthy_found)} Healthy Teeth**"
                    )
                sec.extend([
                    f"- **Total Segmented Teeth:** `{len(teeth_list)}` individual teeth",
                    "",
                    "| FDI Code | Anatomical Tooth Name | 3D Clinical Status | Outer/Root Faces | Dentin Faces | Pulp Faces | Align / LM | ICP RMSE | Unity Object Tag |",
                    "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
                ])
                for t in teeth_list:
                    if caries_to_pass is None:
                        status_badge = t.get("status", "FDI Identified")
                    else:
                        status_badge = (
                            "🔴 **Caries (Red)**" if t["is_caries"]
                            else "🟢 **Healthy (Green)**"
                        )
                    d_faces = t.get("dentin_faces", 0)
                    p_faces = t.get("pulp_faces", 0)
                    am = t.get("align_method") or "—"
                    n_lm = t.get("matched_landmarks", 0)
                    align_badge = f"`{am}` ({n_lm})" if am != "—" else "—"
                    rmse_val = t.get("fusion_rmse_mm")
                    rmse_str = f"`{rmse_val:.2f} mm`" if rmse_val is not None else "—"
                    sec.append(
                        f"| **#{t['fdi']}** | {t['name']} | {status_badge} | `{t['faces']:,}` | `{d_faces:,}` | `{p_faces:,}` | {align_badge} | {rmse_str} | `o tooth_{t['fdi']}` |"
                    )

                report_sections.append("\n".join(sec))

            combined_report = "\n\n---\n\n".join(report_sections) if report_sections else "No diagnostics executed."

            # 4. Assemble Findings JSON
            combined_json = {
                "case_id": (cid or "PATIENT-EXAM-01").strip(),
                "2d_diagnostics": payload_2d,
                "3d_digital_twin": {
                    "source_mesh": Path(mesh_path_str).name if mesh_path_str else None,
                    "arch_type": arch,
                    "total_vertices": res_3d["total_vertices"] if res_3d else None,
                    "total_faces": res_3d["total_faces"] if res_3d else None,
                    "caries_teeth_mapped": res_3d.get("caries_teeth_found", []) if res_3d else [],
                    "healthy_teeth_mapped": res_3d.get("healthy_teeth_found", []) if res_3d else [],
                    "detected_teeth": res_3d.get("detected_teeth", []) if res_3d else [],
                    "landmarks": res_3d.get("landmarks") if res_3d else None,
                    "fusion_summary": res_3d.get("fusion_summary") if res_3d else None,
                } if res_3d else None,
            }

            return (
                sam_rgb,
                grid_rgb,
                yolo_rgb,
                caries_rgb,
                out_surface_glb_path,
                out_glb_path,
                xray_fig,
                out_fbx_path,
                out_obj_path,
                out_glb_path,
                out_landmarks_path,
                combined_report,
                _to_json_safe(combined_json),
            )

        all_inputs = [
            in_img,
            in_caries_thr,
            in_yolo_conf,
            in_case,
            in_3d_file,
            in_arch_type,
            in_auto_decimate,
            in_target_points,
            in_scale_unity,
            in_fuse_templates,
            in_predict_landmarks,
            in_template_detail,
        ]
        all_outputs = [
            out_sam,
            out_grid,
            out_yolo,
            out_caries,
            out_3d_surface,
            out_3d_model,
            out_3d_xray,
            out_fbx_download,
            out_obj_download,
            out_glb_download,
            out_landmarks_download,
            out_report,
            out_json,
        ]

        def _run_unified(img, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, fuse_templates, predict_landmarks, template_detail_pct):
            return _execute(img, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, fuse_templates, predict_landmarks, template_detail_pct, mode="unified")

        def _run_2d_only(img, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, fuse_templates, predict_landmarks, template_detail_pct):
            return _execute(img, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, fuse_templates, predict_landmarks, template_detail_pct, mode="2d_only")

        def _run_3d_only(img, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, fuse_templates, predict_landmarks, template_detail_pct):
            return _execute(img, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, fuse_templates, predict_landmarks, template_detail_pct, mode="3d_only")

        btn_unified.click(
            fn=_run_unified,
            inputs=all_inputs,
            outputs=all_outputs,
        )

        btn_run_2d.click(
            fn=_run_2d_only,
            inputs=all_inputs,
            outputs=all_outputs,
        )

        btn_run_3d.click(
            fn=_run_3d_only,
            inputs=all_inputs,
            outputs=all_outputs,
        )

    return demo


def find_available_port(start_port: int, max_scan: int = 50) -> int:
    """Find the first available TCP port starting from start_port."""
    for p in range(start_port, start_port + max_scan):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", p))
                return p
            except OSError:
                continue
    return start_port


def main():
    parser = argparse.ArgumentParser(description="Launch DinoDental Gradio Web Interface")
    parser.add_argument("--device", type=str, default=None, help="Inference device (e.g. cuda:0 or cpu)")
    parser.add_argument("--share", action=argparse.BooleanOptionalAction, default=True, help="Create public gradio.live share link")
    parser.add_argument("--server-name", type=str, default="0.0.0.0", help="Server bind address")
    parser.add_argument("--server-port", type=int, default=7860, help="Server port")
    parser.add_argument("--yolo-conf", type=float, default=0.15, help="Default YOLO confidence threshold")
    parser.add_argument("--caries-thr", type=float, default=0.25, help="Default DINOv3 caries threshold")
    parser.add_argument("--skip-preload", action="store_true", help="Defer model loading until first upload")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    if not args.skip_preload:
        get_pipeline(device=dev, yolo_conf=args.yolo_conf, caries_thr=args.caries_thr)

    demo = create_demo(device=dev, default_yolo_conf=args.yolo_conf, default_caries_thr=args.caries_thr)
    demo.queue(max_size=16)

    examples_root = REPO_ROOT / "examples"
    allowed = [str(examples_root)] if examples_root.exists() else []
    initial_port = find_available_port(args.server_port)
    for port_attempt in range(initial_port, initial_port + 30):
        try:
            print(f"[DinoDental UI] Launching Gradio on {args.server_name}:{port_attempt} (share={args.share})...")
            demo.launch(
                server_name=args.server_name,
                server_port=port_attempt,
                share=args.share,
                allowed_paths=allowed,
            )
            break
        except OSError as e:
            if "port" in str(e).lower() and port_attempt < initial_port + 29:
                print(f"[!] Notice: Port {port_attempt} unavailable ({e}), retrying port {port_attempt + 1}...")
                continue
            raise


if __name__ == "__main__":
    main()

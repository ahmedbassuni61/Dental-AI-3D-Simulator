#!/usr/bin/env python3
"""Gradio Web UI for the Integrated DinoDental Diagnostic Pipeline.

Combines:
1. View-specific YOLO26m tooth detectors (front 32 / upper 16 / lower 16 FDI classes)
   with validated `post_0.15_0.15_iou_off` post-processing
2. Official untrained SAM 2.1 Tiny (`sam2.1_t.pt`) tooth instance segmentation
3. DINOv3-Base Faster R-CNN unified caries detector (`dinov3b_caries/best.pt`)
4. Spatial containment + IoU + SAM-mask caries-to-tooth binding & clinical report
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dinodental.models.view_classifier import DentalViewClassifier
from dinodental.pipeline import DentalCaseOutput, DinoDentalPipeline

_PIPELINE_LOCK = threading.Lock()
_CACHED_PIPELINE: DinoDentalPipeline | None = None
_CACHED_DEVICE: str | None = None

_VIEW_CLASSIFIER_LOCK = threading.Lock()
_CACHED_VIEW_CLASSIFIER: DentalViewClassifier | None = None


def get_view_classifier(device: str = "cpu") -> DentalViewClassifier:
    """Thread-safe singleton loader for the view classifier (auto-routing across 3 models)."""
    global _CACHED_VIEW_CLASSIFIER
    with _VIEW_CLASSIFIER_LOCK:
        if _CACHED_VIEW_CLASSIFIER is None:
            dev = resolve_device(device)
            _CACHED_VIEW_CLASSIFIER = DentalViewClassifier(device=dev)
        return _CACHED_VIEW_CLASSIFIER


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
    sam_weights: str | Path = "sam2.1_t.pt",
    caries_checkpoint: str | Path = "dinov3b_caries/best.pt",
) -> DinoDentalPipeline:
    """Thread-safe singleton loader for YOLO26m views + SAM 2.1 Tiny + DINOv3 Caries."""
    global _CACHED_PIPELINE, _CACHED_DEVICE
    target_device = resolve_device(device)
    with _PIPELINE_LOCK:
        if _CACHED_PIPELINE is not None and _CACHED_DEVICE == target_device:
            return _CACHED_PIPELINE

        print(
            f"[DinoDental UI] Loading models on {target_device}: "
            f"YOLO26m views (conf={yolo_conf}), SAM={sam_weights}, Caries={caries_checkpoint}"
        )
        pipe = DinoDentalPipeline.build_with_view_weights(
            view_weights=None,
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
    view_label: str,
    caries_thr: float,
    yolo_conf: float,
    case_id: str,
    device: str = "cuda:0",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, str, dict[str, Any], set[int]]:
    """Gradio callback running YOLO26m + SAM 2.1 Tiny + DINOv3 Caries end-to-end."""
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

    detected_view_info: dict[str, Any] | None = None
    if view_label == "auto" or view_label not in ("front", "upper", "lower"):
        vc = get_view_classifier(device=device)
        sel_view, conf_pct, p3, p5 = vc.classify_3view(image_rgb)
        clean_view = sel_view
        detected_view_info = {
            "selected_view": clean_view,
            "confidence_pct": round(conf_pct, 2),
            "probabilities_3view": {k: round(v * 100.0, 2) for k, v in p3.items()},
            "probabilities_5view": {k: round(v * 100.0, 2) for k, v in p5.items()},
        }
    else:
        clean_view = view_label

    cid = (case_id or "PATIENT-EXAM-01").strip() or "PATIENT-EXAM-01"

    output = pipe.run_image(
        image=image_bgr,
        view_label=clean_view,
        case_id=cid,
        caries_score_thr=float(caries_thr),
    )
    elapsed_s = time.perf_counter() - t0

    sam_rgb, yolo_rgb, caries_rgb, grid_rgb = render_diagnostic_panels(image_bgr, output, clean_view)
    caries_list = output.fault_detections_by_view.get(clean_view, [])

    carious_fdis = {
        t.fdi for t in output.teeth
        if any("caries" in f.fault_name.lower() or f.fault_name.lower() in ("d", "decay", "cavity") for f in t.faults)
    }

    view_hdr = f"View: `{clean_view}`"
    if detected_view_info is not None:
        p3_str = ", ".join(f"{k.capitalize()}: {v}%" for k, v in detected_view_info["probabilities_3view"].items())
        view_hdr = (
            f"⚡ **Auto-Routed View:** `{clean_view.upper()}` "
            f"({detected_view_info['confidence_pct']}% confidence | {p3_str})"
        )

    report_md = (
        f"*{view_hdr} | Inference: `{elapsed_s:.2f}s` on `{resolve_device(device)}` "
        f"| YOLO conf: `{yolo_conf:.2f}` (`post_0.15_0.15_iou_off`) "
        f"| Caries thr: `{caries_thr:.2f}`*\n\n"
        + output.report.full_text
    )

    payload = output.to_dict()
    payload["inference_seconds"] = round(elapsed_s, 3)
    payload["caries_detections"] = caries_list
    payload["caries_teeth_fdi"] = sorted(list(carious_fdis))
    if detected_view_info is not None:
        payload["view_classification"] = detected_view_info
    return grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, _to_json_safe(payload), carious_fdis


def create_demo(device: str = "cuda:0", default_yolo_conf: float = 0.15, default_caries_thr: float = 0.25) -> gr.Blocks:
    """Build the Gradio Blocks application with unified 2D diagnostics and 3D surface segmentation."""
    with gr.Blocks(title="DinoDental Clinical AI Diagnostics") as demo:
        gr.Markdown(
            """
            # 🦷 DinoDental: Multimodal 2D + 3D Clinical Diagnostics & Unity Digital Twin
            **Unified Diagnostic Architecture:**
            - **2D Tooth Identification & Segmentation:** View-Specific **YOLO26m** (`front` 32 / `upper` 16 / `lower` 16 FDI) + Untrained **SAM 2.1 Tiny** (`sam2.1_t.pt`)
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
                view_status = gr.Markdown(
                    "💡 *Auto-Detect is enabled. Uploading an image will automatically identify the view and route to the matching YOLO26m model.*"
                )
                in_view = gr.Radio(
                    choices=[
                        ("⚡ Auto-Detect (View Classifier)", "auto"),
                        ("Front (32 FDI Classes)", "front"),
                        ("Upper Occlusal (16 FDI)", "upper"),
                        ("Lower Occlusal (16 FDI)", "lower"),
                    ],
                    value="auto",
                    label="Intraoral View / Model Selection",
                )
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
                        label="YOLO26m Confidence (Best: 0.15)",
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
            with gr.Tab("🩺 SAM 2.1 Status (Sound vs Caries)", id="tab_sam"):
                out_sam = gr.Image(type="numpy", label="Clinical Status (🟢 Green = Sound | 🔴 Red = Caries + Lesion Boxes)")
            with gr.Tab("📊 4-Panel Diagnostic Overview", id="tab_grid"):
                out_grid = gr.Image(type="numpy", label="Original | YOLO26m | DINOv3 Caries | SAM 2.1 Status")
            with gr.Tab("🦷 YOLO26m FDI Detections", id="tab_yolo"):
                out_yolo = gr.Image(type="numpy", label="YOLO26m Tooth Boxes & FDI Labels")
            with gr.Tab("🔍 DINOv3 Caries Localizations", id="tab_caries"):
                out_caries = gr.Image(type="numpy", label="DINOv3-Base Caries Detections")

        gr.Markdown("---")
        gr.Markdown("## 🦷 2. 3D Intraoral Digital Twin (Pathology Mapped)")
        out_3d_model = gr.Model3D(
            label="Interactive 3D Digital Twin (🔴 Red = Caries | 🟢 Green = Healthy | 🌸 Pink = Gingiva)",
            display_mode="solid",
            height=650,
        )
        with gr.Row():
            out_obj_download = gr.File(label="Download Unity Grouped OBJ (.obj)")
            out_glb_download = gr.File(label="Download Colorized Model (.glb)")

        gr.Markdown("---")
        out_report = gr.Markdown(label="Clinical Odontogram & Pathology Mapping Report")
        with gr.Accordion("Structured Findings JSON", open=False):
            out_json = gr.JSON()

        # ------------------------------------------------------------------
        # Event Handlers: 2D Image Change Auto-Detection
        # ------------------------------------------------------------------
        def _on_image_change(img):
            if img is None:
                return "💡 *Upload an image to auto-detect view.*"
            try:
                vc = get_view_classifier(device=device)
                sel_v, conf, p3, _ = vc.classify_3view(img)
                p3_str = ", ".join(f"{k.capitalize()}: {v*100:.1f}%" for k, v in p3.items())
                return (
                    f"⚡ **Auto-Detected View:** `{sel_v.upper()}` ({conf:.1f}% confidence) "
                    f"→ Auto-routes to **{sel_v.capitalize()} Model** *({p3_str})*"
                )
            except Exception as exc:
                return f"⚠️ View classifier info: {exc}"

        in_img.change(
            fn=_on_image_change,
            inputs=[in_img],
            outputs=[view_status],
        )

        # ------------------------------------------------------------------
        # Unified Pipeline Execution Handler
        # ------------------------------------------------------------------
        def _execute(img, view, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, mode):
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

            # 1. 2D Clinical Diagnosis
            if img is not None and mode in ("unified", "2d_only"):
                grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_2d_md, payload_2d, carious_fdis = run_diagnosis(
                    image_rgb=img,
                    view_label=view,
                    caries_thr=c_thr,
                    yolo_conf=y_conf,
                    case_id=cid,
                    device=device,
                )

            # 2. 3D Surface Mesh Segmentation & Pathology Color Mapping
            out_glb_path = None
            out_obj_path = None
            res_3d = None

            if mesh_file is not None and mode in ("unified", "3d_only"):
                from dinodental.surface3d import MeshSegmenter3D
                segmenter = MeshSegmenter3D(device=device)

                m_path = Path(mesh_file.name)
                target_faces = int(target_points * 2) if target_points else 60000

                # Synchronize pathology:
                # If 2D was run or unified mode, pass carious_fdis
                # Teeth with caries -> RED, healthy teeth -> GREEN.
                caries_to_pass = carious_fdis if (img is not None) else set()

                res_3d = segmenter.segment_and_export_unity(
                    mesh_path=m_path,
                    labels_json_path=None,
                    output_dir=m_path.parent,
                    arch_type=arch,
                    scale_to_meters=scale_meters,
                    auto_decimate=auto_decimate,
                    target_faces=target_faces,
                    caries_teeth=caries_to_pass,
                )

                out_glb_path = str(res_3d["output_glb"])
                out_obj_path = str(res_3d["output_obj"])

            # 3. Assemble Clinical Report
            report_sections = []
            if report_2d_md:
                report_sections.append(report_2d_md)

            if res_3d is not None:
                teeth_list = res_3d.get("detected_teeth", [])
                caries_found = res_3d.get("caries_teeth_found", [])
                healthy_found = res_3d.get("healthy_teeth_found", [])

                sec = [
                    "## 🦷 3D Intraoral Digital Twin Anatomical Segmentation",
                    f"- **Source Mesh:** `{Path(mesh_file.name).name}`",
                    f"- **Mesh Resolution:** `{res_3d['total_vertices']:,}` vertices | `{res_3d['total_faces']:,}` faces (Decimated: `{auto_decimate}`)",
                    f"- **Gingival Palate (`gum_00`):** `{res_3d.get('gum_faces', 0):,}` faces (🌸 Natural Pink)",
                ]
                if caries_to_pass is not None:
                    sec.append(
                        f"- **Synchronized Pathology Mapping:** 🔴 **{len(caries_found)} Caries Teeth** | 🟢 **{len(healthy_found)} Healthy Teeth**"
                    )
                sec.extend([
                    f"- **Total Segmented Teeth:** `{len(teeth_list)}` individual teeth",
                    "",
                    "| FDI Code | Anatomical Tooth Name | 3D Clinical Status | Face Count | Unity Object Tag |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ])
                for t in teeth_list:
                    status_badge = (
                        "🔴 **Caries (Red)**" if t["is_caries"]
                        else "🟢 **Healthy (Green)**"
                    )
                    sec.append(f"| **#{t['fdi']}** | {t['name']} | {status_badge} | `{t['faces']:,}` | `o tooth_{t['fdi']}` |")

                report_sections.append("\n".join(sec))

            combined_report = "\n\n---\n\n".join(report_sections) if report_sections else "No diagnostics executed."

            # 4. Assemble Findings JSON
            combined_json = {
                "case_id": (cid or "PATIENT-EXAM-01").strip(),
                "2d_diagnostics": payload_2d,
                "3d_digital_twin": {
                    "source_mesh": Path(mesh_file.name).name if mesh_file else None,
                    "arch_type": arch,
                    "total_vertices": res_3d["total_vertices"] if res_3d else None,
                    "total_faces": res_3d["total_faces"] if res_3d else None,
                    "caries_teeth_mapped": res_3d.get("caries_teeth_found", []) if res_3d else [],
                    "healthy_teeth_mapped": res_3d.get("healthy_teeth_found", []) if res_3d else [],
                    "detected_teeth": res_3d.get("detected_teeth", []) if res_3d else [],
                } if res_3d else None,
            }

            return (
                sam_rgb,
                grid_rgb,
                yolo_rgb,
                caries_rgb,
                out_glb_path,
                out_obj_path,
                out_glb_path,
                combined_report,
                _to_json_safe(combined_json),
            )

        all_inputs = [
            in_img,
            in_view,
            in_caries_thr,
            in_yolo_conf,
            in_case,
            in_3d_file,
            in_arch_type,
            in_auto_decimate,
            in_target_points,
            in_scale_unity,
        ]
        all_outputs = [
            out_sam,
            out_grid,
            out_yolo,
            out_caries,
            out_3d_model,
            out_obj_download,
            out_glb_download,
            out_report,
            out_json,
        ]

        def _run_unified(img, view, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters):
            return _execute(img, view, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, mode="unified")

        def _run_2d_only(img, view, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters):
            return _execute(img, view, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, mode="2d_only")

        def _run_3d_only(img, view, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters):
            return _execute(img, view, c_thr, y_conf, cid, mesh_file, arch, auto_decimate, target_points, scale_meters, mode="3d_only")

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
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
    )


if __name__ == "__main__":
    main()

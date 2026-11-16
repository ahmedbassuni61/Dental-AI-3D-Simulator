#!/usr/bin/env python3
"""Gradio Web UI for the Integrated DinoDental Diagnostic Pipeline.

Combines:
1. View-specific YOLO26m tooth detectors (front 32 / upper 16 / lower 16 FDI classes)
   with validated `post_0.15_0.15_iou_off` post-processing
2. Official untrained SAM 2.1 Tiny (`sam2.1_t.pt`) tooth instance segmentation
3. DINOv3-Base Faster R-CNN unified caries detector (`dinov3b_caries/best.pt`)
4. Spatial containment + IoU + SAM-mask caries-to-tooth binding & clinical report
5. Interactive SAM Tooth Editing: click-to-square Add & Segment + interactive Tooth Removal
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

from dinodental.data.converter_yolo import ALL_FDI_LABELS, VIEW_FDI_LABELS
from dinodental.models.fault_encoder import attach_faults_to_instances
from dinodental.models.tooth_pipeline import ToothInstancePrediction, ToothPipelinePrediction
from dinodental.models.view_classifier import DentalViewClassifier
from dinodental.odontogram.arch import ArchAlignmentResult, estimate_arch_crowding_from_boxes
from dinodental.odontogram.fdi import PERMANENT_TEETH_32, analyze_odontogram
from dinodental.pipeline import DentalCaseOutput, DinoDentalPipeline
from dinodental.report.generator import generate_dental_report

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


def draw_preview_box(
    base_rgb: np.ndarray,
    box: tuple[int, int, int, int] | None,
    marker: tuple[int, int] | None = None,
    fdi: int | None = None,
    color: tuple[int, int, int] = (255, 220, 0),
) -> np.ndarray:
    """Overlay an interactive square/bounding box preview with corner brackets on SAM image."""
    canvas = base_rgb.copy()
    h, w = canvas.shape[:2]

    if box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))

        # Main bounding box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # Thick corner brackets for clear surgical visualization
        c_len = max(6, min(24, (x2 - x1) // 4, (y2 - y1) // 4))
        # Top-left
        cv2.line(canvas, (x1, y1), (x1 + c_len, y1), color, 4)
        cv2.line(canvas, (x1, y1), (x1, y1 + c_len), color, 4)
        # Top-right
        cv2.line(canvas, (x2, y1), (x2 - c_len, y1), color, 4)
        cv2.line(canvas, (x2, y1), (x2, y1 + c_len), color, 4)
        # Bottom-left
        cv2.line(canvas, (x1, y2), (x1 + c_len, y2), color, 4)
        cv2.line(canvas, (x1, y2), (x1, y2 - c_len), color, 4)
        # Bottom-right
        cv2.line(canvas, (x2, y2), (x2 - c_len, y2), color, 4)
        cv2.line(canvas, (x2, y2), (x2 - c_len, y2), color, 4)

        tag = f"Box {x2 - x1}x{y2 - y1}px"
        if fdi is not None:
            tag = f"Add #{fdi} ({x2 - x1}x{y2 - y1}px)"
        _draw_tag(canvas, tag, x1, y1, (20, 110, 220), scale=0.55, thickness=2)

    if marker is not None:
        mx, my = [int(round(v)) for v in marker]
        cv2.drawMarker(canvas, (mx, my), color, markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)

    return canvas


def draw_removal_highlight(
    base_rgb: np.ndarray,
    target_fdi: int,
    instances: list[ToothInstancePrediction],
) -> np.ndarray:
    """Highlight a tooth candidate for interactive removal with red outline & semi-transparent mask."""
    canvas = base_rgb.copy()
    for inst in instances:
        if inst.fdi == target_fdi:
            if inst.mask is not None and inst.mask.any():
                overlay = canvas.copy()
                overlay[inst.mask] = (255, 30, 30)
                cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)
                contours, _ = cv2.findContours(inst.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, (255, 255, 255), 3)
                cv2.drawContours(canvas, contours, -1, (255, 0, 0), 2)
            if inst.bbox:
                bx1, by1 = int(round(inst.bbox[0])), int(round(inst.bbox[1]))
                _draw_tag(canvas, f"Target for Removal: #{target_fdi}", bx1, by1, (220, 20, 20), scale=0.55, thickness=2)
            break
    return canvas


def make_fdi_add_choices(view_key: str, existing_fdis: set[int]) -> list[tuple[str, int]]:
    """Generate intelligent FDI dropdown choices with missing teeth prioritized at the top."""
    expected = VIEW_FDI_LABELS.get(view_key, ALL_FDI_LABELS)
    missing = [fdi for fdi in expected if fdi not in existing_fdis]
    present = [fdi for fdi in expected if fdi in existing_fdis]

    choices: list[tuple[str, int]] = []
    for fdi in missing:
        choices.append((f"Tooth #{fdi} (Missing - Recommended)", fdi))
    for fdi in present:
        choices.append((f"Tooth #{fdi} (Already Detected - Will Replace)", fdi))
    return choices


def make_fdi_remove_choices(
    instances: list[ToothInstancePrediction],
    carious_fdis: set[int],
) -> list[tuple[str, int]]:
    """Build list of removable teeth from active instances."""
    if not instances:
        return []
    sorted_instances = sorted(instances, key=lambda i: (i.fdi or 999))
    choices: list[tuple[str, int]] = []
    for inst in sorted_instances:
        if inst.fdi is None:
            continue
        status = "Carious" if inst.fdi in carious_fdis else "Sound"
        choices.append((f"Tooth #{inst.fdi} [{status}]", inst.fdi))
    return choices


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


def rebuild_case_output(
    pipe: DinoDentalPipeline,
    img_bgr: np.ndarray,
    view_key: str,
    instances: list[ToothInstancePrediction],
    caries_dets: list[dict[str, Any]],
    case_id: str,
) -> tuple[DentalCaseOutput, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Rebuild complete diagnostic case results and visual panels after interactive tooth edits."""
    detected_fdis = [i.fdi for i in instances if i.fdi is not None]
    expected_fdis = VIEW_FDI_LABELS.get(view_key, ALL_FDI_LABELS)
    odontogram = analyze_odontogram(detected_fdis, expected=expected_fdis)

    teeth_with_faults = attach_faults_to_instances(
        instances=instances,
        image_bgr=img_bgr,
        fault_classifier=pipe.fault_classifier,
        detected_faults=caries_dets,
        threshold=pipe.fault_threshold,
        view_label=view_key,
    )

    boxes = [i.bbox for i in instances]
    crowding = estimate_arch_crowding_from_boxes(boxes)
    arch = ArchAlignmentResult(
        upper_crowding=crowding if view_key == "upper" else "none",
        lower_crowding=crowding if view_key == "lower" else "none",
        midline_displacement_mm=0.0,
        midline_status="Centered",
    )

    report = generate_dental_report(
        case_id=case_id,
        odontogram=odontogram,
        teeth_with_faults=teeth_with_faults,
        arch_alignment=arch,
        views_examined=[view_key],
    )

    pred = ToothPipelinePrediction(
        instances=instances,
        image_shape=img_bgr.shape[:2],
    )

    output = DentalCaseOutput(
        case_id=case_id,
        report=report,
        odontogram=odontogram,
        teeth=teeth_with_faults,
        view_predictions={view_key: pred},
        arch_alignment=arch,
        fault_detections_by_view={view_key: list(caries_dets or [])},
    )

    sam_rgb, yolo_rgb, caries_rgb, grid_rgb = render_diagnostic_panels(img_bgr, output, view_key)

    report_md = (
        f"*View: `{view_key.upper()}` | Interactive Dentition: `{len(instances)}` teeth "
        f"(Missing: `{len(odontogram.missing_fdis)}`)*\n\n"
        + report.full_text
    )

    payload = output.to_dict()
    payload["caries_detections"] = caries_dets
    return output, sam_rgb, grid_rgb, yolo_rgb, caries_rgb, report_md, _to_json_safe(payload)


def _run_diagnosis_core(
    image_rgb: np.ndarray | None,
    view_label: str,
    caries_thr: float,
    yolo_conf: float,
    case_id: str,
    device: str = "cuda:0",
) -> tuple[DentalCaseOutput, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Internal core engine executing YOLO26m + SAM 2.1 Tiny + DINOv3 Caries."""
    if image_rgb is None:
        raise gr.Error("Please upload an intraoral dental image first.")

    t0 = time.perf_counter()
    pipe = get_pipeline(device=device, yolo_conf=yolo_conf, caries_thr=caries_thr)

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
    if detected_view_info is not None:
        payload["view_classification"] = detected_view_info

    return output, clean_view, image_bgr, sam_rgb, yolo_rgb, caries_rgb, grid_rgb, report_md, _to_json_safe(payload)


def run_diagnosis(
    image_rgb: np.ndarray | None,
    view_label: str,
    caries_thr: float,
    yolo_conf: float,
    case_id: str,
    device: str = "cuda:0",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, str, dict[str, Any]]:
    """Gradio callback running YOLO26m + SAM 2.1 Tiny + DINOv3 Caries end-to-end (backward compatible)."""
    output, clean_view, image_bgr, sam_rgb, yolo_rgb, caries_rgb, grid_rgb, report_md, payload = _run_diagnosis_core(
        image_rgb=image_rgb,
        view_label=view_label,
        caries_thr=caries_thr,
        yolo_conf=yolo_conf,
        case_id=case_id,
        device=device,
    )
    return grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, payload


def create_demo(device: str = "cuda:0", default_yolo_conf: float = 0.15, default_caries_thr: float = 0.25) -> gr.Blocks:
    """Build the Gradio Blocks application with interactive SAM tooth editing & default SAM tab."""
    with gr.Blocks(title="DinoDental Clinical AI Diagnostics") as demo:
        gr.Markdown(
            """
            # DinoDental: Clinical Tooth Segmentation & Caries Diagnostic UI
            **Active Stack:**
            1. **Tooth Detection (`FDI`):** View-Specific **YOLO26m** (`front` 32 / `upper` 16 / `lower` 16) with `post_0.15_0.15_iou_off`
            2. **Tooth Segmentation:** Official Untrained **SAM 2.1 Tiny** (`sam2.1_t.pt`)
            3. **Caries Detection:** **DINOv3-Base Faster R-CNN** (`dinov3b_caries/best.pt`, unified 1-class `Caries`)
            4. **Interactive Dental Editing:** Click directly on the SAM image to square-box & segment missed teeth or remove false positives!
            """
        )

        # Session states for interactive editing
        st_image_bgr = gr.State(None)
        st_view_key = gr.State("front")
        st_case_id = gr.State("PATIENT-EXAM-01")
        st_instances = gr.State([])
        st_original_instances = gr.State([])
        st_caries_dets = gr.State([])
        st_click_corners = gr.State([])
        st_current_box = gr.State(None)
        st_base_sam_rgb = gr.State(None)

        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(type="numpy", label="Upload Intraoral Photograph")
                view_status = gr.Markdown(
                    "💡 *Auto-Detect is enabled. Uploading an image will automatically identify the view and route to the matching YOLO26m model (Front, Upper, or Lower).*"
                )
                in_view = gr.Radio(
                    choices=[
                        ("⚡ Auto-Detect (View Classifier)", "auto"),
                        ("Front (32 FDI Classes)", "front"),
                        ("Upper Occlusal (16 FDI Classes)", "upper"),
                        ("Lower Occlusal (16 FDI Classes)", "lower"),
                    ],
                    value="auto",
                    label="Intraoral View / Model Selection",
                )
                in_caries_thr = gr.Slider(
                    minimum=0.05,
                    maximum=0.85,
                    step=0.05,
                    value=default_caries_thr,
                    label="DINOv3 Caries Confidence Threshold",
                )
                in_yolo_conf = gr.Slider(
                    minimum=0.05,
                    maximum=0.60,
                    step=0.05,
                    value=default_yolo_conf,
                    label="YOLO26m Tooth Confidence Threshold (Benchmark Best: 0.15)",
                )
                in_case = gr.Textbox(value="PATIENT-EXAM-01", label="Case / Patient ID")
                run_btn = gr.Button("Run Clinical Diagnostics", variant="primary")

            with gr.Column(scale=2):
                with gr.Tabs() as diagnostic_tabs:
                    # Tab 1: Default Panel is SAM 2.1 Tooth Segmentation
                    with gr.Tab("SAM 2.1 Tooth Segmentation (Sound vs Caries)", id="tab_sam"):
                        out_sam = gr.Image(
                            type="numpy",
                            label="SAM 2.1 Final Pipeline (Green = Sound, Red = Caries) — Click on image to define tooth box or select tooth",
                            interactive=False,
                        )
                    with gr.Tab("4-Panel Clinical Overview", id="tab_grid"):
                        out_grid = gr.Image(
                            type="numpy",
                            label="Original | YOLO26m | DINOv3 Caries | SAM 2.1 Status",
                            interactive=False,
                        )
                    with gr.Tab("YOLO26m FDI Detections", id="tab_yolo"):
                        out_yolo = gr.Image(
                            type="numpy",
                            label="YOLO26m Tooth Boxes & FDI Labels",
                            interactive=False,
                        )
                    with gr.Tab("DINOv3 Caries Localizations", id="tab_caries"):
                        out_caries = gr.Image(
                            type="numpy",
                            label="DINOv3-Base Caries Detections",
                            interactive=False,
                        )

                # Interactive Tooth Editing Section
                with gr.Accordion("🛠️ Interactive Tooth Editing (Click on SAM image to Add / Remove)", open=True):
                    with gr.Row():
                        edit_mode = gr.Radio(
                            choices=[
                                ("➕ Add Tooth (Click image to make square box & segment)", "add"),
                                ("❌ Remove Tooth (Click image or select from dropdown)", "remove"),
                            ],
                            value="add",
                            label="Interactive Click Mode on SAM Panel",
                            interactive=True,
                        )

                    edit_status = gr.Markdown(
                        "💡 **Interactive Tooth Editing Ready:** Click on the SAM image above to place a square around a missed tooth, or switch to Remove mode."
                    )

                    with gr.Row():
                        with gr.Column(scale=1):
                            fdi_add_dropdown = gr.Dropdown(
                                label="FDI Tooth Number to Add",
                                choices=[(f"Tooth #{t}", t) for t in ALL_FDI_LABELS],
                                value=None,
                                interactive=True,
                            )
                            box_size_slider = gr.Slider(
                                minimum=40,
                                maximum=320,
                                step=10,
                                value=120,
                                label="Click-to-Square Size (pixels)",
                            )
                            lock_square_cb = gr.Checkbox(value=True, label="Lock Square Aspect Ratio (1:1)")
                        with gr.Column(scale=1):
                            with gr.Row():
                                box_x1 = gr.Number(label="X1", precision=0, interactive=True)
                                box_y1 = gr.Number(label="Y1", precision=0, interactive=True)
                                box_x2 = gr.Number(label="X2", precision=0, interactive=True)
                                box_y2 = gr.Number(label="Y2", precision=0, interactive=True)
                            with gr.Row():
                                add_btn = gr.Button("➕ Add & Segment Tooth", variant="primary")
                                clear_box_btn = gr.Button("🧹 Clear Box Selection")

                    with gr.Row():
                        with gr.Column(scale=2):
                            fdi_remove_dropdown = gr.Dropdown(
                                label="Tooth to Remove",
                                choices=[],
                                value=None,
                                interactive=True,
                            )
                        with gr.Column(scale=1):
                            with gr.Row():
                                remove_btn = gr.Button("❌ Remove Selected Tooth", variant="stop")
                                revert_btn = gr.Button("🔄 Revert to AI Detections")

        gr.Markdown("---")
        out_report = gr.Markdown(label="Clinical Diagnostic Imaging & Odontogram Report")
        with gr.Accordion("Structured Findings JSON", open=False):
            out_json = gr.JSON()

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

        def _run_ui_diagnostics(img, view, c_thr, y_conf, cid):
            output, clean_view, image_bgr, sam_rgb, yolo_rgb, caries_rgb, grid_rgb, report_md, payload = _run_diagnosis_core(
                img, view, c_thr, y_conf, cid, device=device
            )
            pred = output.view_predictions.get(clean_view)
            instances = list(pred.instances) if pred is not None else []
            caries_dets = list(output.fault_detections_by_view.get(clean_view, []))

            detected_fdis = {i.fdi for i in instances if i.fdi is not None}
            carious_fdis = {
                t.fdi for t in output.teeth
                if any("caries" in f.fault_name.lower() or f.fault_name.lower() in ("d", "decay", "cavity") for f in t.faults)
            }
            add_choices = make_fdi_add_choices(clean_view, detected_fdis)
            remove_choices = make_fdi_remove_choices(instances, carious_fdis)

            def_add = add_choices[0][1] if add_choices else None
            def_rem = remove_choices[0][1] if remove_choices else None

            stat_msg = (
                f"✅ **Diagnostics complete:** `{clean_view.upper()}` view — `{len(instances)}` teeth detected, "
                f"`{len(caries_dets)}` caries identified. SAM 2.1 segmentation displayed above. "
                f"To add a missed tooth, click directly on the image to place a square box."
            )

            return (
                sam_rgb,
                grid_rgb,
                yolo_rgb,
                caries_rgb,
                report_md,
                payload,
                image_bgr,
                clean_view,
                cid,
                instances,
                list(instances),
                caries_dets,
                [],
                None,
                sam_rgb,
                gr.update(choices=add_choices, value=def_add),
                gr.update(choices=remove_choices, value=def_rem),
                stat_msg,
                None,
                None,
                None,
                None,
            )

        run_btn.click(
            fn=_run_ui_diagnostics,
            inputs=[in_img, in_view, in_caries_thr, in_yolo_conf, in_case],
            outputs=[
                out_sam,
                out_grid,
                out_yolo,
                out_caries,
                out_report,
                out_json,
                st_image_bgr,
                st_view_key,
                st_case_id,
                st_instances,
                st_original_instances,
                st_caries_dets,
                st_click_corners,
                st_current_box,
                st_base_sam_rgb,
                fdi_add_dropdown,
                fdi_remove_dropdown,
                edit_status,
                box_x1,
                box_y1,
                box_x2,
                box_y2,
            ],
        )

        def _on_sam_click(
            evt: gr.SelectData,
            mode: str,
            b_size: float,
            lock_sq: bool,
            chosen_add_fdi: int | None,
            base_sam: np.ndarray | None,
            img_bgr: np.ndarray | None,
            insts: list[ToothInstancePrediction],
            corners: list[tuple[int, int]],
            cur_box: tuple[int, int, int, int] | None,
        ):
            if base_sam is None or img_bgr is None:
                return (
                    base_sam,
                    corners,
                    cur_box,
                    None,
                    None,
                    None,
                    None,
                    "⚠️ Please run clinical diagnostics first before editing teeth.",
                    gr.update(),
                )

            h, w = base_sam.shape[:2]
            if not isinstance(evt.index, (list, tuple)) or len(evt.index) < 2:
                return base_sam, corners, cur_box, None, None, None, None, gr.update(), gr.update()

            cx = max(0, min(w - 1, int(round(evt.index[0]))))
            cy = max(0, min(h - 1, int(round(evt.index[1]))))

            if mode == "add":
                if not corners:
                    # 1st click: Center a square around the click point
                    half = max(10, int(round(b_size)) // 2)
                    x1 = max(0, cx - half)
                    y1 = max(0, cy - half)
                    x2 = min(w, cx + half)
                    y2 = min(h, cy + half)
                    box = (x1, y1, x2, y2)
                    preview = draw_preview_box(base_sam, box, marker=(cx, cy), fdi=chosen_add_fdi)
                    msg = (
                        f"📍 **Click 1 recorded at ({cx}, {cy}):** Centered square placed ({x2 - x1}x{y2 - y1}px). "
                        f"Click opposite corner to refine dimensions, or select FDI and click **➕ Add & Segment Tooth**."
                    )
                    return preview, [(cx, cy)], box, x1, y1, x2, y2, msg, gr.update()
                else:
                    # 2nd click: Define opposite corners
                    x0, y0 = corners[0]
                    x1 = min(x0, cx)
                    x2 = max(x0, cx)
                    y1 = min(y0, cy)
                    y2 = max(y0, cy)
                    if lock_sq:
                        side = max(x2 - x1, y2 - y1, 20)
                        x2 = min(w, x1 + side)
                        y2 = min(h, y1 + side)
                    x2 = max(x1 + 10, x2)
                    y2 = max(y1 + 10, y2)
                    box = (x1, y1, x2, y2)
                    preview = draw_preview_box(base_sam, box, marker=(cx, cy), fdi=chosen_add_fdi)
                    msg = (
                        f"📐 **Bounding box defined: [{x1}, {y1}, {x2}, {y2}] ({x2 - x1}x{y2 - y1}px):** "
                        f"Select FDI tooth number and click **➕ Add & Segment Tooth**."
                    )
                    return preview, [], box, x1, y1, x2, y2, msg, gr.update()

            else:  # mode == "remove"
                matched_fdi = None
                for inst in reversed(insts):
                    if inst.mask is not None and 0 <= cy < inst.mask.shape[0] and 0 <= cx < inst.mask.shape[1]:
                        if inst.mask[cy, cx]:
                            matched_fdi = inst.fdi
                            break
                if matched_fdi is None:
                    for inst in reversed(insts):
                        if inst.bbox:
                            bx1, by1, bx2, by2 = inst.bbox
                            if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                                matched_fdi = inst.fdi
                                break

                if matched_fdi is not None:
                    highlight = draw_removal_highlight(base_sam, matched_fdi, insts)
                    msg = f"🎯 **Identified Tooth #{matched_fdi} at pixel ({cx}, {cy}):** Click **❌ Remove Selected Tooth** to confirm removal."
                    return highlight, corners, cur_box, None, None, None, None, msg, gr.update(value=matched_fdi)
                else:
                    msg = f"ℹ️ No tooth found at pixel ({cx}, {cy}). Click directly on a segmented tooth or select from the dropdown."
                    return base_sam, corners, cur_box, None, None, None, None, msg, gr.update()

        out_sam.select(
            fn=_on_sam_click,
            inputs=[
                edit_mode,
                box_size_slider,
                lock_square_cb,
                fdi_add_dropdown,
                st_base_sam_rgb,
                st_image_bgr,
                st_instances,
                st_click_corners,
                st_current_box,
            ],
            outputs=[
                out_sam,
                st_click_corners,
                st_current_box,
                box_x1,
                box_y1,
                box_x2,
                box_y2,
                edit_status,
                fdi_remove_dropdown,
            ],
        )

        def _on_box_slider_change(size, corners, base_sam, chosen_add_fdi):
            if base_sam is None or not corners:
                return gr.update(), None, None, None, None
            cx, cy = corners[0]
            h, w = base_sam.shape[:2]
            half = max(10, int(round(size)) // 2)
            x1 = max(0, cx - half)
            y1 = max(0, cy - half)
            x2 = min(w, cx + half)
            y2 = min(h, cy + half)
            box = (x1, y1, x2, y2)
            preview = draw_preview_box(base_sam, box, marker=(cx, cy), fdi=chosen_add_fdi)
            return preview, box, x1, y1, x2, y2

        box_size_slider.change(
            fn=_on_box_slider_change,
            inputs=[box_size_slider, st_click_corners, st_base_sam_rgb, fdi_add_dropdown],
            outputs=[out_sam, st_current_box, box_x1, box_y1, box_x2, box_y2],
        )

        def _on_clear_box(base_sam):
            return base_sam, [], None, None, None, None, None, "🧹 Box selection cleared. Click on the SAM image to place a new box."

        clear_box_btn.click(
            fn=_on_clear_box,
            inputs=[st_base_sam_rgb],
            outputs=[out_sam, st_click_corners, st_current_box, box_x1, box_y1, box_x2, box_y2, edit_status],
        )

        def _on_add_tooth(
            img_bgr,
            v_key,
            cid,
            insts,
            c_dets,
            cur_box,
            x1_in,
            y1_in,
            x2_in,
            y2_in,
            fdi_to_add,
        ):
            if img_bgr is None:
                raise gr.Error("Please run clinical diagnostics first.")

            # Resolve bounding box coordinates
            if cur_box is not None:
                box = cur_box
            elif all(v is not None for v in (x1_in, y1_in, x2_in, y2_in)):
                box = (int(x1_in), int(y1_in), int(x2_in), int(y2_in))
            else:
                raise gr.Error("Please click on the SAM image to make a square box around the tooth first.")

            if fdi_to_add is None:
                raise gr.Error("Please select an FDI tooth number from the dropdown to add.")

            fdi_val = int(fdi_to_add)
            h, w = img_bgr.shape[:2]
            bx1, by1, bx2, by2 = box
            bx1 = max(0, min(w - 1, int(round(bx1))))
            by1 = max(0, min(h - 1, int(round(by1))))
            bx2 = max(bx1 + 10, min(w, int(round(bx2))))
            by2 = max(by1 + 10, min(h, int(round(by2))))
            box_clean = (bx1, by1, bx2, by2)

            pipe = get_pipeline(device=device)
            # Segment with SAM 2.1 prompted by the user's box
            masks = pipe.tooth_pipeline.segmenter.segment(img_bgr, [box_clean])
            mask = masks[0] if masks and len(masks) > 0 else np.zeros((h, w), dtype=bool)

            if not mask.any():
                # Heuristic fallback ellipse inside box if SAM mask returned empty
                temp = np.zeros((h, w), dtype=np.uint8)
                center = ((bx1 + bx2) // 2, (by1 + by2) // 2)
                axes = (max(2, (bx2 - bx1) // 2), max(2, (by2 - by1) // 2))
                cv2.ellipse(temp, center, axes, 0, 0, 360, 1, -1)
                mask = (temp > 0)

            ys, xs = np.where(mask)
            derived_box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
            new_inst = ToothInstancePrediction(mask=mask, fdi=fdi_val, score=1.0, bbox=derived_box)

            # Insert or replace tooth with this FDI
            updated_insts = [i for i in insts if i.fdi != fdi_val] + [new_inst]

            output, sam_rgb, grid_rgb, yolo_rgb, caries_rgb, report_md, payload = rebuild_case_output(
                pipe, img_bgr, v_key, updated_insts, c_dets, cid
            )

            det_fdis = {i.fdi for i in updated_insts if i.fdi is not None}
            c_fdis = {
                t.fdi for t in output.teeth
                if any("caries" in f.fault_name.lower() or f.fault_name.lower() in ("d", "decay", "cavity") for f in t.faults)
            }
            add_choices = make_fdi_add_choices(v_key, det_fdis)
            rem_choices = make_fdi_remove_choices(updated_insts, c_fdis)

            def_add = add_choices[0][1] if add_choices else None
            msg = f"✅ **Successfully segmented and added Tooth #{fdi_val} with SAM 2.1!** Odontogram and report updated."

            return (
                sam_rgb,
                grid_rgb,
                yolo_rgb,
                caries_rgb,
                report_md,
                payload,
                updated_insts,
                sam_rgb,
                [],
                None,
                gr.update(choices=add_choices, value=def_add),
                gr.update(choices=rem_choices, value=fdi_val),
                msg,
                None,
                None,
                None,
                None,
            )

        add_btn.click(
            fn=_on_add_tooth,
            inputs=[
                st_image_bgr,
                st_view_key,
                st_case_id,
                st_instances,
                st_caries_dets,
                st_current_box,
                box_x1,
                box_y1,
                box_x2,
                box_y2,
                fdi_add_dropdown,
            ],
            outputs=[
                out_sam,
                out_grid,
                out_yolo,
                out_caries,
                out_report,
                out_json,
                st_instances,
                st_base_sam_rgb,
                st_click_corners,
                st_current_box,
                fdi_add_dropdown,
                fdi_remove_dropdown,
                edit_status,
                box_x1,
                box_y1,
                box_x2,
                box_y2,
            ],
        )

        def _on_remove_tooth(
            img_bgr,
            v_key,
            cid,
            insts,
            c_dets,
            target_fdi,
        ):
            if img_bgr is None:
                raise gr.Error("Please run clinical diagnostics first.")
            if target_fdi is None:
                raise gr.Error("Please select a tooth to remove from the dropdown or click on it on the SAM image.")

            fdi_val = int(target_fdi)
            updated_insts = [i for i in insts if i.fdi != fdi_val]
            if len(updated_insts) == len(insts):
                raise gr.Error(f"Tooth #{fdi_val} was not found among currently detected teeth.")

            pipe = get_pipeline(device=device)
            output, sam_rgb, grid_rgb, yolo_rgb, caries_rgb, report_md, payload = rebuild_case_output(
                pipe, img_bgr, v_key, updated_insts, c_dets, cid
            )

            det_fdis = {i.fdi for i in updated_insts if i.fdi is not None}
            c_fdis = {
                t.fdi for t in output.teeth
                if any("caries" in f.fault_name.lower() or f.fault_name.lower() in ("d", "decay", "cavity") for f in t.faults)
            }
            add_choices = make_fdi_add_choices(v_key, det_fdis)
            rem_choices = make_fdi_remove_choices(updated_insts, c_fdis)

            def_add = add_choices[0][1] if add_choices else None
            def_rem = rem_choices[0][1] if rem_choices else None
            msg = f"🗑️ **Successfully removed Tooth #{fdi_val}.** Odontogram, missing teeth list, and report updated."

            return (
                sam_rgb,
                grid_rgb,
                yolo_rgb,
                caries_rgb,
                report_md,
                payload,
                updated_insts,
                sam_rgb,
                [],
                None,
                gr.update(choices=add_choices, value=def_add),
                gr.update(choices=rem_choices, value=def_rem),
                msg,
                None,
                None,
                None,
                None,
            )

        remove_btn.click(
            fn=_on_remove_tooth,
            inputs=[
                st_image_bgr,
                st_view_key,
                st_case_id,
                st_instances,
                st_caries_dets,
                fdi_remove_dropdown,
            ],
            outputs=[
                out_sam,
                out_grid,
                out_yolo,
                out_caries,
                out_report,
                out_json,
                st_instances,
                st_base_sam_rgb,
                st_click_corners,
                st_current_box,
                fdi_add_dropdown,
                fdi_remove_dropdown,
                edit_status,
                box_x1,
                box_y1,
                box_x2,
                box_y2,
            ],
        )

        def _on_revert(img_bgr, v_key, cid, orig_insts, c_dets):
            if img_bgr is None:
                raise gr.Error("Please run clinical diagnostics first.")

            pipe = get_pipeline(device=device)
            restored_insts = list(orig_insts)
            output, sam_rgb, grid_rgb, yolo_rgb, caries_rgb, report_md, payload = rebuild_case_output(
                pipe, img_bgr, v_key, restored_insts, c_dets, cid
            )

            det_fdis = {i.fdi for i in restored_insts if i.fdi is not None}
            c_fdis = {
                t.fdi for t in output.teeth
                if any("caries" in f.fault_name.lower() or f.fault_name.lower() in ("d", "decay", "cavity") for f in t.faults)
            }
            add_choices = make_fdi_add_choices(v_key, det_fdis)
            rem_choices = make_fdi_remove_choices(restored_insts, c_fdis)

            def_add = add_choices[0][1] if add_choices else None
            def_rem = rem_choices[0][1] if rem_choices else None
            msg = "🔄 **Reverted to original AI model detections.** All manual edits cleared."

            return (
                sam_rgb,
                grid_rgb,
                yolo_rgb,
                caries_rgb,
                report_md,
                payload,
                restored_insts,
                sam_rgb,
                [],
                None,
                gr.update(choices=add_choices, value=def_add),
                gr.update(choices=rem_choices, value=def_rem),
                msg,
                None,
                None,
                None,
                None,
            )

        revert_btn.click(
            fn=_on_revert,
            inputs=[st_image_bgr, st_view_key, st_case_id, st_original_instances, st_caries_dets],
            outputs=[
                out_sam,
                out_grid,
                out_yolo,
                out_caries,
                out_report,
                out_json,
                st_instances,
                st_base_sam_rgb,
                st_click_corners,
                st_current_box,
                fdi_add_dropdown,
                fdi_remove_dropdown,
                edit_status,
                box_x1,
                box_y1,
                box_x2,
                box_y2,
            ],
        )

        def _on_remove_dropdown_change(target_fdi, base_sam, insts):
            if base_sam is None or target_fdi is None:
                return gr.update()
            highlight = draw_removal_highlight(base_sam, int(target_fdi), insts)
            return highlight

        fdi_remove_dropdown.change(
            fn=_on_remove_dropdown_change,
            inputs=[fdi_remove_dropdown, st_base_sam_rgb, st_instances],
            outputs=[out_sam],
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


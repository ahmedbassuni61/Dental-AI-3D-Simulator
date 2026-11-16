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
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, str, dict[str, Any]]:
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
    return grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, _to_json_safe(payload)


def create_demo(device: str = "cuda:0", default_yolo_conf: float = 0.15, default_caries_thr: float = 0.25) -> gr.Blocks:
    """Build the Gradio Blocks application with SAM 2.1 as default active panel."""
    with gr.Blocks(title="DinoDental Clinical AI Diagnostics") as demo:
        gr.Markdown(
            """
            # DinoDental: Clinical Tooth Segmentation & Caries Diagnostic UI
            **Active Stack:**
            1. **Tooth Detection (`FDI`):** View-Specific **YOLO26m** (`front` 32 / `upper` 16 / `lower` 16) with `post_0.15_0.15_iou_off`
            2. **Tooth Segmentation:** Official Untrained **SAM 2.1 Tiny** (`sam2.1_t.pt`)
            3. **Caries Detection:** **DINOv3-Base Faster R-CNN** (`dinov3b_caries/best.pt`, unified 1-class `Caries`)
            """
        )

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
                with gr.Tabs():
                    # Default Panel is the final pipeline SAM output
                    with gr.Tab("SAM 2.1 Status (Sound vs Caries)", id="tab_sam"):
                        out_sam = gr.Image(type="numpy", label="Green = Sound | Red = Caries + Lesion Boxes")
                    with gr.Tab("4-Panel Diagnostic Overview", id="tab_grid"):
                        out_grid = gr.Image(type="numpy", label="Original | YOLO26m | DINOv3 Caries | SAM 2.1 Status")
                    with gr.Tab("YOLO26m FDI Detections", id="tab_yolo"):
                        out_yolo = gr.Image(type="numpy", label="YOLO26m Tooth Boxes & FDI Labels")
                    with gr.Tab("DINOv3 Caries Localizations", id="tab_caries"):
                        out_caries = gr.Image(type="numpy", label="DINOv3-Base Caries Detections")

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

        def _predict(img, view, c_thr, y_conf, cid):
            return run_diagnosis(img, view, c_thr, y_conf, cid, device=device)

        run_btn.click(
            fn=_predict,
            inputs=[in_img, in_view, in_caries_thr, in_yolo_conf, in_case],
            outputs=[out_grid, out_sam, out_yolo, out_caries, out_report, out_json],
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

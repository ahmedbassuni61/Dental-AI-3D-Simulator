#!/usr/bin/env python3
"""
Single-image inference and visualization for DinoDental (AlphaDent Mask R-CNN).

Usage:
    python detection/tools/predict.py \
        --image /path/to/dental_image.jpg \
        --config detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_lora.py \
        --checkpoint /kaggle/working/work_dirs/alphadent_det_vits_lora/best_coco_bbox_mAP_epoch_12.pth \
        --output /kaggle/working/prediction.jpg \
        --score-thr 0.3
"""

import argparse
import os
import sys
from pathlib import Path

# Force non-interactive matplotlib backend for subprocesses to avoid inline ValueError
os.environ['MPLBACKEND'] = 'Agg'

import cv2
import numpy as np
import torch
from PIL import Image

# Ensure detection/ and repo root are in sys.path
_current_dir = Path(__file__).resolve().parent
_detection_root = _current_dir.parent
_repo_root = _detection_root.parent
for _p in [str(_detection_root), str(_repo_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Backward compatibility for PyTorch < 2.4
import functools
import torch.amp
import torch.cuda.amp

_orig_fwd = getattr(torch.cuda.amp, 'custom_fwd', None)
_orig_bwd = getattr(torch.cuda.amp, 'custom_bwd', None)

def _compat_custom_fwd(fwd=None, **kwargs):
    kwargs.pop('device_type', None)
    if _orig_fwd is None:
        return (lambda f: f) if fwd is None else fwd
    if fwd is None:
        return functools.partial(_orig_fwd, **kwargs)
    return _orig_fwd(fwd, **kwargs)

def _compat_custom_bwd(bwd=None, **kwargs):
    kwargs.pop('device_type', None)
    if _orig_bwd is None:
        return (lambda f: f) if bwd is None else bwd
    if bwd is None:
        return functools.partial(_orig_bwd)
    return _orig_bwd(bwd)

torch.cuda.amp.custom_fwd = _compat_custom_fwd
torch.cuda.amp.custom_bwd = _compat_custom_bwd
torch.amp.custom_fwd = _compat_custom_fwd
torch.amp.custom_bwd = _compat_custom_bwd

if hasattr(torch, '_dynamo') and hasattr(torch._dynamo, 'config'):
    try:
        setattr(torch._dynamo.config, 'accumulated_cache_size_limit', 1024)
        setattr(torch._dynamo.config, 'automatic_dynamic_shapes', False)
    except Exception:
        pass

from mmdet.apis import init_detector, inference_detector

CLASSES_9 = [
    'Abrasion',
    'Filling',
    'Crown',
    'Caries 1 class',
    'Caries 2 class',
    'Caries 3 class',
    'Caries 4 class',
    'Caries 5 class',
    'Caries 6 class'
]

PALETTE_9 = [
    (119, 11, 32),    # Abrasion (dark red)
    (0, 102, 204),    # Filling (blue)
    (255, 153, 51),   # Crown (orange)
    (34, 139, 34),    # Caries 1 (forest green)
    (50, 205, 50),    # Caries 2 (lime green)
    (173, 255, 47),   # Caries 3 (green yellow)
    (255, 215, 0),    # Caries 4 (gold)
    (255, 140, 0),    # Caries 5 (dark orange)
    (220, 20, 60),    # Caries 6 (crimson)
]

CLASSES_4 = [
    'Abrasion',
    'Filling',
    'Crown',
    'Caries',
]

PALETTE_4 = [
    (119, 11, 32),    # Abrasion (dark red)
    (0, 102, 204),    # Filling (blue)
    (255, 153, 51),   # Crown (orange)
    (220, 20, 60),    # Caries (crimson)
]

CLASSES_1 = [
    'Caries',
]

PALETTE_1 = [
    (220, 20, 60),    # Caries (crimson red)
]

CLASSES_2 = [
    'd',
    'D',
]

PALETTE_2 = [
    (50, 180, 240),   # d: Primary/Deciduous caries (gold/cyan)
    (220, 20, 60),    # D: Permanent/Secondary caries (crimson red)
]

# Defaults for backward compatibility
CLASSES = CLASSES_9
PALETTE = PALETTE_9


def draw_predictions(img, bboxes, scores, labels, masks=None, score_thr=0.3, classes=None, palette=None):
    """Overlay predicted masks and bounding boxes on image."""
    vis_img = img.copy()
    overlay = img.copy()

    classes_list = classes if classes is not None else CLASSES
    palette_list = palette if palette is not None else PALETTE

    for idx in range(len(bboxes)):
        score = float(scores[idx])
        if score < score_thr:
            continue

        lbl = int(labels[idx])
        class_name = classes_list[lbl] if lbl < len(classes_list) else f"Class {lbl}"
        color_rgb = palette_list[lbl % len(palette_list)]
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

        # Draw Mask if present
        if masks is not None and idx < len(masks):
            mask = masks[idx]
            if isinstance(mask, torch.Tensor):
                mask = mask.cpu().numpy()
            mask = mask.astype(bool)
            overlay[mask] = color_bgr

        # Draw Box
        box = bboxes[idx].astype(int)
        x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color_bgr, 2)

        # Label tag
        label_text = f"{class_name} {score:.0%}"
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis_img, (x1, max(0, y1 - th - baseline - 4)), (x1 + tw + 6, max(0, y1)), color_bgr, -1)
        cv2.putText(vis_img, label_text, (x1 + 3, max(0, y1 - baseline - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # Blend mask overlay (45% opacity)
    if masks is not None and len(masks) > 0:
        cv2.addWeighted(overlay, 0.45, vis_img, 0.55, 0, vis_img)

    return vis_img


def resolve_checkpoint(checkpoint_arg, repo_id="ahmedbassuni61/DinoDental"):
    """Resolve checkpoint path locally or download from Hugging Face Hub."""
    if checkpoint_arg and os.path.exists(checkpoint_arg):
        return checkpoint_arg

    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("Hugging_face")
    except Exception:
        pass
    if not token:
        token = os.environ.get("Hugging_face") or os.environ.get("HF_TOKEN")

    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=token)
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")

        target = checkpoint_arg.replace("hf://", "") if checkpoint_arg else ""
        match = None
        # Exact match or basename match
        for f in files:
            if target and (f == target or os.path.basename(f) == os.path.basename(target)):
                match = f
                break

        # Fallback to model-matched best checkpoint in repo
        if not match and target and ("caries" in target.lower() or "dinov3" in target.lower()):
            caries_candidates = [f for f in files if ("caries" in f.lower() or "dinov3" in f.lower()) and ("best" in f.lower() or f.endswith(".pth") or f.endswith(".pt"))]
            match = caries_candidates[-1] if caries_candidates else None
        if not match:
            bests = [f for f in files if "best" in f.lower() and (f.endswith(".pth") or f.endswith(".pt"))]
            match = bests[-1] if bests else None
        if not match:
            all_weights = [f for f in files if f.endswith(".pth") or f.endswith(".pt")]
            match = all_weights[-1] if all_weights else None

        if match:
            print(f"[HF] Downloading checkpoint '{match}' from {repo_id}...")
            return hf_hub_download(repo_id=repo_id, filename=match, token=token)
    except Exception as e:
        print(f"[Warning] Could not fetch from Hugging Face ({repo_id}): {e}")

    return checkpoint_arg


def predict(image_path, config_path, checkpoint_path, output_path=None, score_thr=0.3, device='cuda:0', repo_id="ahmedbassuni61/DinoDental", save_json_path=None):
    if not torch.cuda.is_available():
        device = 'cpu'

    resolved_ckpt = resolve_checkpoint(checkpoint_path, repo_id=repo_id)
    print(f"Loading detector from {config_path} with weights {resolved_ckpt}...")
    model = init_detector(config_path, resolved_ckpt, device=device)

    # Read original image safely using PIL to support all formats (.webp, .png, .jpg)
    try:
        pil_img = Image.open(image_path).convert('RGB')
        orig_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")

    print(f"Running inference on {image_path}...")
    result = inference_detector(model, orig_bgr)

    pred_instances = result.pred_instances
    # Filter on CPU
    bboxes = pred_instances.bboxes.cpu().numpy()
    scores = pred_instances.scores.cpu().numpy()
    labels = pred_instances.labels.cpu().numpy()
    masks = getattr(pred_instances, 'masks', None)
    if masks is not None:
        masks = masks.cpu().numpy()

    # Dynamically resolve classes and palette
    classes = None
    palette = None
    if hasattr(model, 'dataset_meta') and isinstance(model.dataset_meta, dict):
        if 'classes' in model.dataset_meta and model.dataset_meta['classes']:
            classes = list(model.dataset_meta['classes'])
        if 'palette' in model.dataset_meta and model.dataset_meta['palette']:
            palette = list(model.dataset_meta['palette'])

    if not classes:
        num_classes = None
        if hasattr(model, 'roi_head') and hasattr(model.roi_head, 'bbox_head'):
            num_classes = getattr(model.roi_head.bbox_head, 'num_classes', None)
        if num_classes == 1:
            classes = CLASSES_1
            palette = PALETTE_1
        elif num_classes == 2:
            classes = CLASSES_2
            palette = PALETTE_2
        elif num_classes == 4:
            classes = CLASSES_4
            palette = PALETTE_4
        else:
            classes = CLASSES_9
            palette = PALETTE_9
    elif not palette:
        if len(classes) == 1:
            palette = PALETTE_1
        elif len(classes) == 2:
            palette = PALETTE_2
        elif len(classes) == 4:
            palette = PALETTE_4
        else:
            palette = PALETTE_9

    # Draw
    vis_bgr = draw_predictions(orig_bgr, bboxes, scores, labels, masks, score_thr=score_thr, classes=classes, palette=palette)

    # Summary
    detected = [(classes[int(l)] if int(l) < len(classes) else f"Class {int(l)}", float(s))
                for l, s in zip(labels, scores) if s >= score_thr]
    print(f"\nDetections (score >= {score_thr}):")
    if not detected:
        print("  None detected.")
    else:
        for cls_name, sc in detected:
            print(f"  - {cls_name}: {sc:.1%}")

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, vis_bgr)
        print(f"\nSaved visualization to: {output_path}")

    target_json = save_json_path if save_json_path else (os.path.splitext(output_path)[0] + ".json" if output_path else None)
    if target_json:
        import json
        records = []
        for idx in range(len(bboxes)):
            score = float(scores[idx])
            if score < score_thr:
                continue
            lbl = int(labels[idx])
            cname = classes[lbl] if lbl < len(classes) else f"Class {lbl}"
            b = [round(float(x), 2) for x in bboxes[idx]]
            records.append({
                "class_name": cname,
                "label": lbl,
                "score": round(score, 4),
                "bbox": b,
            })
        try:
            os.makedirs(os.path.dirname(os.path.abspath(target_json)), exist_ok=True)
            with open(target_json, "w", encoding="utf-8") as jf:
                json.dump(records, jf, indent=2)
            print(f"Saved {len(records)} detection record(s) to JSON: {target_json}")
        except Exception as e:
            print(f"[Warning] Failed to write detection JSON: {e}")

    return orig_bgr, vis_bgr, detected


def main():
    parser = argparse.ArgumentParser(description="Predict dental faults on a 2D image")
    parser.add_argument("--image", required=True, help="Path to input dental photograph")
    parser.add_argument("--config", default="detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_lora.py",
                        help="Path to model config")
    parser.add_argument("--checkpoint", required=True, help="Path to trained .pth checkpoint")
    parser.add_argument("--output", default="prediction.jpg", help="Path to save annotated output")
    parser.add_argument("--score-thr", type=float, default=0.3, help="Confidence threshold (default 0.3)")
    parser.add_argument("--device", default="cuda:0", help="Inference device")
    parser.add_argument("--save-json", default=None, help="Path to save detection JSON records")
    args = parser.parse_args()

    predict(
        image_path=args.image,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        score_thr=args.score_thr,
        device=args.device,
        save_json_path=args.save_json,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run YOLO26m + MobileSAM on a test intraoral image and export visual mask overlay."""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ultralytics import YOLO, SAM

# Distinct colors for teeth
COLORS = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199)
]

def main():
    img_path = Path("/scratch/alexgp008/yolo_views/front/images/test/Patient_103_frontal.png")
    if not img_path.exists():
        # Fallback to any test image
        img_dir = Path("/scratch/alexgp008/yolo_views/front/images/test")
        imgs = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg"))
        if not imgs:
            print("No test images found.")
            return
        img_path = imgs[0]

    print(f"[*] Processing: {img_path.name}")
    img_bgr = cv2.imread(str(img_path))
    h, w = img_bgr.shape[:2]

    # 1. YOLO26m tooth detection
    yolo_weights = REPO_ROOT / "ckpts" / "yolo26m_views" / "front" / "best.pt"
    yolo = YOLO(str(yolo_weights))
    det_res = yolo.predict(img_bgr, conf=0.25, iou=0.70, device=0, half=True, verbose=False)[0]

    boxes = det_res.boxes.xyxy.cpu().numpy()
    classes = det_res.boxes.cls.cpu().numpy().astype(int)
    scores = det_res.boxes.conf.cpu().numpy()
    print(f"[+] YOLO detected {len(boxes)} teeth.")

    # 2. MobileSAM prompt segmentation
    print("[*] Loading MobileSAM...")
    sam = SAM("mobile_sam.pt")

    # Predict masks prompted by YOLO bounding boxes
    sam_res = sam(str(img_path), bboxes=boxes, device=0, verbose=False)[0]

    overlay = img_bgr.copy()
    mask_canvas = np.zeros_like(img_bgr)

    if sam_res.masks is not None:
        masks = sam_res.masks.data.cpu().numpy()  # (N, H, W)
        print(f"[+] MobileSAM produced {len(masks)} masks.")

        for i, mask in enumerate(masks):
            # Resize mask to original image shape if needed
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

            color = COLORS[i % len(COLORS)]
            color_mask = np.zeros_like(img_bgr)
            color_mask[mask > 0] = color

            mask_canvas[mask > 0] = color
            overlay = np.where(color_mask > 0, cv2.addWeighted(overlay, 0.6, color_mask, 0.4, 0), overlay)

            # Draw contour
            contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)

            # Draw tooth FDI label
            b = boxes[i].astype(int)
            fdi_label = det_res.names[classes[i]]
            cv2.putText(overlay, fdi_label, (b[0] + 5, b[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Save output visualization
    out_dir = Path("/nfs/slurm/alexgp008/DinoDental/runs/mobilesam_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mobilesam_patient_103_overlay.jpg"
    cv2.imwrite(str(out_path), overlay)
    print(f"[+] Output visual saved to {out_path}")


if __name__ == "__main__":
    main()

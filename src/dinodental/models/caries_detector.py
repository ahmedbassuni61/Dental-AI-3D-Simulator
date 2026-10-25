from __future__ import annotations

"""DINOv3-Base Faster R-CNN Caries Detector Wrapper (Zenodo 2-Class Benchmark).

Detects dental caries, distinguishing:
- Class 'd': Deciduous / Primary tooth caries (pediatric dentition)
- Class 'D': Permanent / Secondary tooth caries (adult permanent dentition)
"""


import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class CariesDinoV3Detector:
    """Inference wrapper for DINOv3-Base Faster R-CNN dental caries detector."""

    CLASSES = ["d", "D"]
    PALETTE = [(50, 180, 240), (220, 20, 60)]  # d: gold/cyan, D: crimson red

    def __init__(
        self,
        config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda:0",
        score_thr: float = 0.25,
        hf_repo: str = "ahmedbassuni61/DinoDental",
    ):
        self.device = device
        self.score_thr = score_thr
        self.hf_repo = hf_repo
        self.config_path = self._resolve_config(config_path)
        self.checkpoint_path = self._resolve_checkpoint(checkpoint_path)
        self.model = None

    def _resolve_config(self, config_arg: str | Path | None) -> Path:
        if config_arg and Path(config_arg).exists():
            return Path(config_arg)

        # Standard repository search
        candidates = [
            Path("/kaggle/working/DinoDental/detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"),
            Path("detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"),
            Path("/kaggle/working/custom_caries_config.py"),
        ]
        for c in candidates:
            if c.exists():
                return c

        return Path(config_arg or candidates[0])

    def _resolve_checkpoint(self, checkpoint_arg: str | Path | None) -> Path:
        if checkpoint_arg and Path(checkpoint_arg).exists():
            return Path(checkpoint_arg)

        # Local search candidates
        local_candidates = [
            Path("/kaggle/working/work_dirs/dinov3b_caries_zenodo"),
            Path("work_dirs/dinov3b_caries_zenodo"),
            Path("/kaggle/working/work_dirs/dinov3b_test_run"),
        ]
        for ldir in local_candidates:
            if ldir.exists():
                bests = sorted(ldir.glob("best_coco_bbox_mAP_*.pth"), key=os.path.getmtime, reverse=True)
                if bests:
                    return bests[0]
                pts = sorted(ldir.glob("best*.pt*"), key=os.path.getmtime, reverse=True)
                if pts:
                    return pts[0]

        # Hugging Face Hub download
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("Hugging_face")
        try:
            from kaggle_secrets import UserSecretsClient
            token = token or UserSecretsClient().get_secret("Hugging_face")
        except Exception:
            pass

        try:
            from huggingface_hub import HfApi, hf_hub_download
            api = HfApi(token=token)
            files = api.list_repo_files(repo_id=self.hf_repo)

            target = str(checkpoint_arg or "")
            match = None
            for f in files:
                if target and (f == target or Path(f).name == Path(target).name):
                    match = f
                    break

            if not match:
                def get_epoch_num(fn: str) -> int:
                    m = re.search(r"epoch_(\d+)", fn)
                    return int(m.group(1)) if m else -1

                if "dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth" in files:
                    match = "dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth"
                else:
                    caries_candidates = [
                        f for f in files
                        if ("caries" in f.lower() or "dinov3" in f.lower())
                        and ("best" in f.lower() or f.endswith(".pth") or f.endswith(".pt"))
                    ]
                    match = max(caries_candidates, key=get_epoch_num) if caries_candidates else None

            if match:
                print(f"[CariesDinoV3Detector] Downloading champion weights from Hugging Face: {self.hf_repo}/{match}...")
                dl = hf_hub_download(repo_id=self.hf_repo, filename=match, token=token)
                return Path(dl)
        except Exception as e:
            print(f"[!] Hugging Face checkpoint resolution notice: {e}")

        return Path(checkpoint_arg or "caries_checkpoint.pth")

    def _ensure_model(self):
        if self.model is not None:
            return

        import torch
        device = self.device if torch.cuda.is_available() else "cpu"

        try:
            from mmdet.apis import init_detector
            self.model = init_detector(str(self.config_path), str(self.checkpoint_path), device=device)
        except ImportError as e:
            raise ImportError(
                "MMDetection is required for CariesDinoV3Detector inference. "
                "Ensure you run inside the Conda environment (/opt/conda/envs/dinodental)."
            ) from e

    def predict(
        self,
        image: np.ndarray | str | Path,
        score_thr: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run caries detection on an image.

        Returns list of detections with:
            [{'class_name': 'd'|'D', 'bbox': [x1, y1, x2, y2], 'score': float}, ...]
        """
        self._ensure_model()
        from mmdet.apis import inference_detector

        thr = self.score_thr if score_thr is None else score_thr

        if isinstance(image, (str, Path)):
            img_bgr = cv2.imread(str(image))
            if img_bgr is None:
                raise ValueError(f"Could not load image at {image}")
        elif isinstance(image, np.ndarray):
            img_bgr = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        result = inference_detector(self.model, img_bgr)
        pred = result.pred_instances.cpu().numpy()

        bboxes = pred.bboxes
        scores = pred.scores
        labels = pred.labels

        detections: list[dict[str, Any]] = []
        for box, score, lbl in zip(bboxes, scores, labels):
            s = float(score)
            if s >= thr:
                c_idx = int(lbl)
                c_name = self.CLASSES[c_idx] if c_idx < len(self.CLASSES) else f"Class_{c_idx}"
                detections.append({
                    "class_name": c_name,
                    "fault_name": "deciduous_caries" if c_name == "d" else "permanent_caries",
                    "bbox": [float(c) for c in box],
                    "score": s,
                    "confidence": s,
                })

        return detections

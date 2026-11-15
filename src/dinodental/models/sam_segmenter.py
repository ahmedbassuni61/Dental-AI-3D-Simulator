"""Promptable SAM segmenter wrapper supporting Light HQ-SAM (ViT-Tiny) and Ultralytics SAM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch


class SamToothSegmenter:
    """Tooth instance segmenter prompted by YOLO bounding boxes.

    Supports:
    1. Light HQ-SAM ViT-Tiny ('segmentanytooth_vit_tiny.pt', 'vit_tiny', or 'sam_hq_vit_tiny.pt')
    2. Ultralytics SAM ('sam_b.pt', 'mobile_sam.pt', 'sam2.pt')
    3. Morphology/contour heuristic fallback
    """

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str | int = "cpu",
        sam_batch_size: int = 10,
    ):
        self.device = str(device)
        self.weights = weights
        self.sam_batch_size = sam_batch_size
        self._sam = None
        self._predictor = None
        self._mode = "none"  # 'hq_tiny', 'ultralytics', or 'fallback'
        self._is_loaded = False

    def _resolved_device(self) -> str:
        dev = str(self.device).strip()
        wants_cuda = ("cuda" in dev.lower()) or dev.isdigit()
        if wants_cuda and not torch.cuda.is_available():
            return "cpu"
        return dev

    def _resolved_weights_path(self) -> str:
        w_path = Path(str(self.weights))
        if w_path.exists():
            return str(w_path)
        repo_root = Path(__file__).resolve().parents[3]
        for cand in (
            repo_root / "weights" / "sam" / w_path.name,
            repo_root / "weights" / w_path.name,
            repo_root / w_path,
        ):
            if cand.exists():
                return str(cand)
        return str(self.weights)

    def _load(self):
        if self._is_loaded:
            return

        if self.weights is not None:
            resolved_weights = self._resolved_weights_path()
            w_str = resolved_weights.lower()

            # 1. Try Light HQ-SAM ViT-Tiny
            if "vit_tiny" in w_str or "segmentanytooth" in w_str or "hq" in w_str:
                try:
                    from segment_anything_hq import sam_model_registry
                    from segment_anything_hq.modeling import Sam
                    from segment_anything_hq.utils.transforms import ResizeLongestSide

                    ckpt_path = resolved_weights
                    model_type = "vit_tiny"
                    sam = sam_model_registry[model_type](checkpoint=ckpt_path)
                    target_dev = "cuda" if self._resolved_device() != "cpu" else "cpu"
                    sam = sam.to(target_dev)
                    sam.eval()
                    self._sam = sam
                    self._mode = "hq_tiny"
                    print(f"[+] Loaded Light HQ-SAM ({model_type}) on {target_dev}.")
                except Exception as e:
                    print(f"[!] Notice: Could not load via segment_anything_hq ({e}). Trying Ultralytics SAM...")

            # 2. Try Ultralytics SAM (sam_b.pt, mobile_sam.pt, sam2.1_t.pt, custom SAM2 ckpts)
            if self._sam is None:
                try:
                    self._sam = load_ultralytics_sam(resolved_weights)
                    self._mode = "ultralytics"
                    print(f"[+] Loaded Ultralytics SAM ({resolved_weights}) on {self._resolved_device()}.")
                except Exception as e:
                    print(f"[!] Warning: Could not initialize SAM ({resolved_weights}): {e}")
                    self._sam = None
                    self._mode = "fallback"
        else:
            self._mode = "fallback"

        self._is_loaded = True

    @torch.no_grad()
    def _segment_hq_tiny(
        self,
        image_bgr: np.ndarray,
        boxes: np.ndarray,
    ) -> list[np.ndarray]:
        """Segment using Light HQ-SAM predictor with batching."""
        from segment_anything_hq.utils.transforms import ResizeLongestSide

        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        target_dev = next(self._sam.parameters()).device

        # Resize image for encoder
        transform = ResizeLongestSide(self._sam.image_encoder.img_size)
        input_image = transform.apply_image(rgb)
        input_image_torch = torch.as_tensor(input_image, device=target_dev)
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]

        # Image embedding
        original_size = (h, w)
        input_size = tuple(input_image_torch.shape[-2:])
        features = self._sam.image_encoder(self._sam.preprocess(input_image_torch))

        # Batch box prediction
        batch_boxes = np.split(boxes, range(self.sam_batch_size, len(boxes), self.sam_batch_size))
        all_masks: list[np.ndarray] = []

        for b_box in batch_boxes:
            if len(b_box) == 0:
                continue
            box_tensor = torch.as_tensor(b_box, dtype=torch.float32, device=target_dev)
            box_transformed = transform.apply_boxes_torch(box_tensor, original_size)

            # Prompt sparse embeddings
            sparse_embeddings, dense_embeddings = self._sam.prompt_encoder(
                points=None,
                boxes=box_transformed,
                masks=None,
            )

            # Predict masks
            low_res_masks, iou_predictions = self._sam.mask_decoder(
                image_embeddings=features,
                image_pe=self._sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
                hq_token_only=False,
            )

            upscaled = self._sam.postprocess_masks(
                low_res_masks,
                input_size=input_size,
                original_size=original_size,
            )
            bin_masks = (upscaled > self._sam.mask_threshold).squeeze(1).cpu().numpy()

            if bin_masks.ndim == 2:
                all_masks.append(bin_masks)
            else:
                for m in bin_masks:
                    all_masks.append(m)

        return all_masks

    def segment(
        self,
        image_bgr: np.ndarray,
        boxes_xyxy: np.ndarray | list[tuple[float, float, float, float]],
    ) -> list[np.ndarray]:
        """Generate high-precision binary masks given image and bounding boxes."""
        self._load()
        h, w = image_bgr.shape[:2]

        if len(boxes_xyxy) == 0:
            return []

        boxes = np.array(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        masks: list[np.ndarray] = []

        # Branch 1: Light HQ-SAM
        if self._mode == "hq_tiny" and self._sam is not None:
            try:
                masks = self._segment_hq_tiny(image_bgr, boxes)
                if len(masks) == len(boxes):
                    return masks
            except Exception as e:
                print(f"[!] Warning: HQ-SAM execution error ({e}), falling back...")

        # Branch 2: Ultralytics SAM
        if self._sam is not None and self._mode == "ultralytics":
            try:
                results = self._sam.predict(
                    image_bgr,
                    bboxes=boxes.tolist(),
                    device=self._resolved_device(),
                    verbose=False,
                )[0]
                if results.masks is not None:
                    raw_masks = results.masks.data.cpu().numpy()
                    for m in raw_masks:
                        if m.shape[:2] != (h, w):
                            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                        masks.append(m > 0.5)
                    if len(masks) == len(boxes):
                        return masks
            except Exception:
                pass

        # Branch 3: Heuristic fallback
        for box in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1 = max(0, min(w - 1, x1))
            x2 = max(x1 + 1, min(w, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(y1 + 1, min(h, y2))

            bw = x2 - x1
            bh = y2 - y1
            center = (x1 + bw // 2, y1 + bh // 2)
            axes = (max(1, int(bw * 0.45)), max(1, int(bh * 0.45)))
            temp = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(temp, center, axes, 0, 0, 360, 1, -1)
            masks.append(temp > 0)

        return masks

    @staticmethod
    def extract_lesion_mask(
        image_bgr: np.ndarray,
        bbox: tuple[float, float, float, float] | Sequence[float],
        host_mask: np.ndarray | None = None,
        luminance_sigma_mult: float = 0.65,
    ) -> np.ndarray:
        """Extract fine-grained demineralized cavitated caries lesion mask.

        Distinguishes dark necrotic pit/fissure pathology from healthy enamel
        to prevent object-level SAM whole-tooth boundary collapse.
        """
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))

        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((h, w), dtype=bool)

        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]

        mean_l = float(np.mean(l_channel))
        std_l = float(np.std(l_channel))
        thr = max(40.0, mean_l - luminance_sigma_mult * std_l)

        lesion_crop = (l_channel < thr).astype(np.uint8)

        # Morphological opening removes noise; closing bridges pit/fissure tracts
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        lesion_crop = cv2.morphologyEx(lesion_crop, cv2.MORPH_OPEN, kernel)
        lesion_crop = cv2.morphologyEx(lesion_crop, cv2.MORPH_CLOSE, kernel)

        full_mask = np.zeros((h, w), dtype=bool)
        full_mask[y1:y2, x1:x2] = (lesion_crop > 0)
        if host_mask is not None:
            full_mask = full_mask & host_mask

        return full_mask

    def segment_faults(
        self,
        image_bgr: np.ndarray,
        fault_boxes: Sequence[tuple[float, float, float, float] | Sequence[float]],
        tooth_masks: Sequence[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """Segment dental fault lesions (e.g. caries cavities) with high clinical margin fidelity."""
        masks: list[np.ndarray] = []
        for i, box in enumerate(fault_boxes):
            host_m = None
            if tooth_masks is not None and i < len(tooth_masks):
                host_m = tooth_masks[i]
            masks.append(self.extract_lesion_mask(image_bgr, box, host_mask=host_m))
        return masks


_KNOWN_SAM_SUFFIXES = (
    "sam_h.pt",
    "sam_l.pt",
    "sam_b.pt",
    "mobile_sam.pt",
    "sam2_t.pt",
    "sam2_s.pt",
    "sam2_b.pt",
    "sam2_l.pt",
    "sam2.1_t.pt",
    "sam2.1_s.pt",
    "sam2.1_b.pt",
    "sam2.1_l.pt",
)


def load_ultralytics_sam(weights: str | Path, base_sam2_weights: str = "sam2.1_t.pt"):
    """Load stock or fine-tuned Ultralytics SAM/SAM2 checkpoints safely by any filename."""
    from ultralytics import SAM

    w_str = str(weights)
    if w_str.endswith(_KNOWN_SAM_SUFFIXES):
        return SAM(w_str)

    w_path = Path(w_str)
    if not w_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {w_path}")

    return SAM(w_str)



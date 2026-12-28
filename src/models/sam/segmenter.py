"""Promptable SAM segmenter wrapper supporting Light HQ-SAM (ViT-Tiny) and Ultralytics SAM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch


def _get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return p.parents[4]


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

    def _resolved_weights_path(self, force_hf: bool = False) -> str:
        w_path = Path(str(self.weights))
        repo_root = _get_repo_root()
        if not force_hf:
            if w_path.exists():
                return str(w_path)
            for cand in (
                repo_root / "weights" / "sam" / w_path.name,
                repo_root / "weights" / w_path.name,
                repo_root / w_path,
            ):
                if cand.exists():
                    return str(cand)
        try:
            from dinodental.utils.hf_hub import download_checkpoint

            return str(download_checkpoint(f"sam/{w_path.name}", force_download=force_hf))
        except Exception:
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

            # 2. Try Ultralytics SAM (auto-fallback to Hugging Face Hub if local load fails)
            if self._sam is None:
                try:
                    self._sam = load_ultralytics_sam(resolved_weights)
                    self._mode = "ultralytics"
                    print(f"[+] Loaded Ultralytics SAM ({resolved_weights}) on {self._resolved_device()}.")
                except Exception as e:
                    print(f"[!] Local SAM load issue ({e}); retrying from Hugging Face Hub...")
                    try:
                        hf_weights = self._resolved_weights_path(force_hf=True)
                        self._sam = load_ultralytics_sam(hf_weights)
                        self._mode = "ultralytics"
                        print(f"[+] Loaded Ultralytics SAM from HF ({hf_weights}) on {self._resolved_device()}.")
                    except Exception as e2:
                        print(f"[!] Warning: Could not initialize SAM ({resolved_weights}): {e2}")
                        self._sam = None
                        self._mode = "fallback"
        else:
            self._mode = "fallback"

        self._is_loaded = True

    @torch.no_grad()
    def _segment_hq_tiny(
        self,
        image_bgr: np.ndarray,
        boxes: Sequence[tuple[float, float, float, float]],
    ) -> list[np.ndarray]:
        from segment_anything_hq.utils.transforms import ResizeLongestSide

        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        target_dev = next(self._sam.parameters()).device

        transform = ResizeLongestSide(self._sam.image_encoder.img_size)
        input_image = transform.apply_image(image_rgb)
        input_image_torch = torch.as_tensor(input_image, device=target_dev)
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]

        input_size = tuple(input_image_torch.shape[-2:])
        input_image = self._sam.preprocess(input_image_torch)
        image_embeddings, interm_embeddings = self._sam.image_encoder(input_image)

        masks: list[np.ndarray] = []
        for box in boxes:
            box_np = np.array([box[0], box[1], box[2], box[3]], dtype=np.float32)
            transformed_box = transform.apply_boxes(box_np[None, :], (h, w))
            box_torch = torch.as_tensor(transformed_box, dtype=torch.float, device=target_dev)

            sparse_embeddings, dense_embeddings = self._sam.prompt_encoder(
                points=None,
                boxes=box_torch,
                masks=None,
            )

            low_res_masks, iou_predictions = self._sam.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self._sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
                hq_token_only=False,
                interm_embeddings=interm_embeddings,
            )

            upscaled_masks = self._sam.postprocess_masks(
                low_res_masks,
                input_size=input_size,
                original_size=(h, w),
            )
            mask_bin = (upscaled_masks[0, 0] > 0.0).cpu().numpy()
            masks.append(mask_bin)

        return masks

    def _segment_ultralytics(
        self,
        image_bgr: np.ndarray,
        boxes: Sequence[tuple[float, float, float, float]],
    ) -> list[np.ndarray]:
        h, w = image_bgr.shape[:2]
        masks: list[np.ndarray] = []
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Batch boxes through SAM
        bboxes_list = [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxes]

        for i in range(0, len(bboxes_list), self.sam_batch_size):
            chunk = bboxes_list[i : i + self.sam_batch_size]
            try:
                sam_results = self._sam(
                    image_rgb,
                    bboxes=chunk,
                    device=self._resolved_device(),
                    verbose=False,
                    retina_masks=True,
                )
                if sam_results and sam_results[0].masks is not None:
                    raw_masks = sam_results[0].masks.data.cpu().numpy()
                    for m in raw_masks:
                        if m.shape[:2] != (h, w):
                            m_resized = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                            masks.append(m_resized > 0)
                        else:
                            masks.append(m > 0)
                else:
                    for b in chunk:
                        masks.append(self._fallback_box_mask(b, (h, w)))
            except Exception as e:
                for b in chunk:
                    masks.append(self._fallback_box_mask(b, (h, w)))

        return masks

    @staticmethod
    def _fallback_box_mask(box: tuple[float, float, float, float] | Sequence[float], shape: tuple[int, int]) -> np.ndarray:
        h, w = shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, min(w, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h, y1))
        y2 = max(0, min(h, y2))
        if x2 > x1 and y2 > y1:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rx, ry = (x2 - x1) // 2, (y2 - y1) // 2
            cv2.ellipse(mask.view(np.uint8), (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
        return mask

    def segment(
        self,
        image_bgr: np.ndarray,
        boxes: Sequence[tuple[float, float, float, float]],
    ) -> list[np.ndarray]:
        """Generate fine-grained binary tooth instance masks from bounding boxes."""
        if len(boxes) == 0:
            return []

        self._load()

        if self._mode == "hq_tiny":
            return self._segment_hq_tiny(image_bgr, boxes)
        elif self._mode == "ultralytics":
            return self._segment_ultralytics(image_bgr, boxes)
        else:
            h, w = image_bgr.shape[:2]
            return [self._fallback_box_mask(b, (h, w)) for b in boxes]

    @staticmethod
    def extract_lesion_mask(
        image_bgr: np.ndarray,
        fault_box: tuple[float, float, float, float] | Sequence[float],
        host_mask: np.ndarray | None = None,
        luminance_sigma_mult: float = 0.85,
    ) -> np.ndarray:
        """Extract a refined binary mask for a detected lesion inside a bounding box."""
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in fault_box]
        x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
        y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:
            return np.zeros((h, w), dtype=bool)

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
    # Prefer organized weights directory if candidate exists
    for candidate in [Path(w_str), Path("weights/sam") / w_str, Path("weights") / w_str]:
        if candidate.is_file():
            w_str = str(candidate)
            break

    if w_str.endswith(_KNOWN_SAM_SUFFIXES) or Path(w_str).is_file():
        return SAM(w_str)

    w_path = Path(w_str)
    if not w_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {w_path}")

    return SAM(w_str)

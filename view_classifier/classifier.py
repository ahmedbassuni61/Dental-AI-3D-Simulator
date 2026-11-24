"""Multi-view photographic classifier and automatic 3-view model routing.

Classifies intraoral photographs into 5 canonical views:
1. frontal (anterior occlusion)
2. upper (maxillary occlusal)
3. lower (mandibular occlusal)
4. right (right buccal / lateral)
5. left (left buccal / lateral)

And provides automatic routing across DinoDental's 3 specialized view models:
- front (32 FDI classes)
- upper (16 FDI classes)
- lower (16 FDI classes)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torchvision.transforms import v2

CANONICAL_VIEWS: tuple[str, ...] = ("right", "front", "left", "upper", "lower")
TARGET_3VIEWS: tuple[str, ...] = ("front", "upper", "lower")

def _get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return p.parents[4]

_ROOT = _get_repo_root()
DEFAULT_WEIGHT_CANDIDATES = (
    _ROOT / "weights" / "view_classifier" / "view.pt",
    _ROOT / "weights" / "view.pt",
    _ROOT / "models" / "view.pt",
    Path("/nfs/slurm/alexgp008/DinoDental/weights/view_classifier/view.pt"),
    Path("/nfs/slurm/alexgp008/DinoDental/models/view.pt"),
    Path("/nfs/slurm/alexgp008/bitemark/models/final2/w/view.pt"),
)


def _imagenet_transform(image_size: int = 320):
    return v2.Compose(
        [
            v2.Resize((int(image_size), int(image_size))),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def resolve_view_classifier_weights(custom_path: str | Path | None = None) -> Path | None:
    """Find available view classifier weights across known locations."""
    if custom_path:
        p = Path(custom_path)
        if p.exists():
            return p
    env_p = os.environ.get("VIEW_CLASSIFIER_WEIGHTS")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in DEFAULT_WEIGHT_CANDIDATES:
        if cand.exists():
            return cand
    return None


class DentalViewClassifier(nn.Module):
    """Classifier for canonical dental intraoral photographic views with 3-model routing."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        pretrained: bool = True,
        backbone_type: str = "efficientnet",
        views: Sequence[str] | None = None,
        **kwargs,
    ):
        super().__init__()
        dev_str = f"cuda:{device}" if str(device).isdigit() else str(device)
        self.device = torch.device(dev_str) if isinstance(device, (str, int)) else device
        if views is not None:
            self.classes = list(views)
        else:
            self.classes = list(CANONICAL_VIEWS)
        self.views = list(self.classes)
        self.view_to_idx = {v: i for i, v in enumerate(self.views)}
        self.idx_to_view = {i: v for i, v in enumerate(self.views)}
        self.num_classes = len(self.views)
        self.image_size: int = 320
        self.model_name: str = "efficientnet_b3"
        self._is_pretrained: bool = False

        resolved = resolve_view_classifier_weights(weights_path)
        if resolved is not None:
            self._load_pretrained(resolved)
        else:
            self._build_fallback()

        self.to(self.device).eval()
        self.transform = _imagenet_transform(self.image_size)

    def _load_pretrained(self, weights_path: Path) -> None:
        try:
            from torchvision.models import (
                convnext_tiny,
                efficientnet_b0,
                efficientnet_b3,
                mobilenet_v3_small,
            )

            ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
            self.classes = list(ckpt.get("classes", CANONICAL_VIEWS))
            self.model_name = ckpt.get("architecture", ckpt.get("model_name", "efficientnet_b3"))
            self.image_size = int(ckpt.get("image_size", 320))

            num_classes = len(self.classes)
            if self.model_name == "efficientnet_b3":
                m = efficientnet_b3(weights=None)
                in_feat = m.classifier[-1].in_features
                m.classifier = nn.Sequential(nn.Dropout(0.45, inplace=True), nn.Linear(in_feat, num_classes))
            elif self.model_name == "efficientnet_b0":
                m = efficientnet_b0(weights=None)
                in_feat = m.classifier[-1].in_features
                m.classifier = nn.Sequential(nn.Dropout(0.35, inplace=True), nn.Linear(in_feat, num_classes))
            elif self.model_name in {"mobilenet_v3_small", "mobilenet_v3_small_bite2text_adapted"}:
                m = mobilenet_v3_small(weights=None)
                m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
            elif self.model_name == "convnext_tiny":
                m = convnext_tiny(weights=None)
                m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
            else:
                raise ValueError(f"Unknown architecture: {self.model_name}")

            m.load_state_dict(ckpt["model"], strict=True)
            self.backbone = m
            self._is_pretrained = True
        except Exception as exc:
            print(f"[!] Warning: Failed loading pretrained view classifier from {weights_path}: {exc}. Using fallback.")
            self._build_fallback()

    def _build_fallback(self) -> None:
        """Lightweight convolutional fallback if pretrained weights are not found."""
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, len(self.classes)),
        )
        self._is_pretrained = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def predict_image(
        self,
        image: np.ndarray | Image.Image,
        target_size: tuple[int, int] | None = None,
    ) -> tuple[str, float]:
        """Predict canonical view label and confidence for a single image (legacy API compatibility)."""
        probs = self.predict_probabilities_5view(image)
        best_view = max(probs, key=lambda k: probs[k])
        return best_view, float(probs[best_view])

    def predict_probabilities(
        self,
        image: np.ndarray | Image.Image,
        target_size: tuple[int, int] | None = None,
    ) -> dict[str, float]:
        """Legacy alias for predict_probabilities_5view."""
        return self.predict_probabilities_5view(image)

    def predict_probabilities_5view(
        self,
        image: np.ndarray | Image.Image,
    ) -> dict[str, float]:
        """Predict full 5-class probability distribution across all trained views."""
        self.eval()
        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                pil_img = Image.fromarray(image).convert("RGB")
            elif image.shape[2] == 4:
                pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_RGBA2RGB))
            else:
                # Gradio numpy images are RGB; OpenCV images are BGR
                # If image appears to be BGR (or RGB), convert reliably
                pil_img = Image.fromarray(image).convert("RGB")
        else:
            pil_img = image.convert("RGB")

        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.forward(tensor)
            probs = F.softmax(logits, dim=1).float().squeeze(0).cpu().numpy()

        return {cls_name: float(probs[i]) for i, cls_name in enumerate(self.classes)}

    def classify_3view(
        self,
        image: np.ndarray | Image.Image,
    ) -> tuple[str, float, dict[str, float], dict[str, float]]:
        """Automatically select among DinoDental's 3 specialized view models (front, upper, lower).

        Restricts and normalizes probabilities across the 3 target models:
        - 'front' (32 FDI classes)
        - 'upper' (16 FDI classes)
        - 'lower' (16 FDI classes)

        Returns:
            (selected_view, confidence_pct, probs_3_dict, probs_5_dict)
        """
        probs_5 = self.predict_probabilities_5view(image)

        # Restrict to the 3 target views
        sum_3 = sum(probs_5.get(v, 0.0) for v in TARGET_3VIEWS)
        if sum_3 > 1e-9:
            probs_3 = {v: (probs_5.get(v, 0.0) / sum_3) for v in TARGET_3VIEWS}
        else:
            probs_3 = {v: (1.0 / len(TARGET_3VIEWS)) for v in TARGET_3VIEWS}

        selected_view = max(TARGET_3VIEWS, key=lambda v: probs_3[v])
        conf_pct = float(probs_3[selected_view]) * 100.0

        return selected_view, conf_pct, probs_3, probs_5

    def assign_views(
        self,
        images: Sequence[np.ndarray],
    ) -> dict[str, int]:
        """Assign input images to canonical views using Hungarian matching."""
        n_images = len(images)
        n_views = len(self.classes)
        if n_images == 0:
            return {}

        prob_matrix = np.zeros((n_images, n_views), dtype=np.float32)
        for i, img in enumerate(images):
            p_dict = self.predict_probabilities_5view(img)
            for j, v in enumerate(self.classes):
                prob_matrix[i, j] = p_dict.get(v, 0.0)

        row_ind, col_ind = linear_sum_assignment(-prob_matrix)
        assignment: dict[str, int] = {}
        for r, c in zip(row_ind, col_ind):
            assignment[self.classes[c]] = int(r)
        return assignment

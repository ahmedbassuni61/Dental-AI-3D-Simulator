"""Multi-view photographic classifier and Hungarian view assignment.

Classifies intraoral photographs into 5 canonical diagnostic views:
1. frontal (anterior occlusion)
2. upper (maxillary occlusal)
3. lower (mandibular occlusal)
4. right (right buccal / lateral)
5. left (left buccal / lateral)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


CANONICAL_VIEWS: tuple[str, ...] = ("frontal", "upper", "lower", "right", "left")


class DentalViewClassifier(nn.Module):
    """Classifier for canonical dental intraoral photographic views."""

    def __init__(
        self,
        views: Sequence[str] = CANONICAL_VIEWS,
        backbone_type: str = "conv",
        pretrained: bool = True,
        weights_path: str | Path | None = None,
    ):
        super().__init__()
        self.views = list(views)
        self.num_classes = len(self.views)
        self.view_to_idx = {v: i for i, v in enumerate(self.views)}
        self.idx_to_view = {i: v for i, v in enumerate(self.views)}

        if backbone_type == "efficientnet":
            try:
                import torchvision.models as models
                weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
                m = models.efficientnet_b0(weights=weights)
                self.backbone = m.features
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                in_feat = 1280
            except Exception:
                backbone_type = "conv"

        if backbone_type == "conv":
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            in_feat = 128

        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feat, self.num_classes),
        )

        if weights_path and Path(weights_path).exists():
            try:
                ckpt = torch.load(str(weights_path), map_location="cpu")
                state_dict = ckpt.get("state_dict", ckpt)
                self.load_state_dict(state_dict, strict=False)
            except Exception:
                pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        feat = self.pool(feat)
        feat = torch.flatten(feat, 1)
        logits = self.head(feat)
        return logits

    def predict_image(
        self,
        image_bgr: np.ndarray,
        target_size: tuple[int, int] = (224, 224),
    ) -> tuple[str, float]:
        """Predict view label and confidence for a single image."""
        probs = self.predict_probabilities(image_bgr, target_size=target_size)
        best_view = max(probs, key=probs.get)  # type: ignore[arg-type]
        return best_view, probs[best_view]

    def predict_probabilities(
        self,
        image_bgr: np.ndarray,
        target_size: tuple[int, int] = (224, 224),
    ) -> dict[str, float]:
        """Predict probability distribution over views."""
        self.eval()
        resized = cv2.resize(image_bgr, target_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy((rgb - mean) / std).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            logits = self.forward(tensor)
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()

        return {v: float(probs[i]) for i, v in enumerate(self.views)}

    def assign_views(
        self,
        images: Sequence[np.ndarray],
    ) -> dict[str, int]:
        """Assign input images to canonical views using Hungarian matching (linear sum assignment).

        Returns:
            dict mapping view_label -> image_index
        """
        n_images = len(images)
        n_views = len(self.views)
        if n_images == 0:
            return {}

        # Build N x V cost matrix (-probabilities)
        prob_matrix = np.zeros((n_images, n_views), dtype=np.float32)
        for i, img in enumerate(images):
            p_dict = self.predict_probabilities(img)
            for j, v in enumerate(self.views):
                prob_matrix[i, j] = p_dict[v]

        # Use Hungarian matching to maximize total probability
        row_ind, col_ind = linear_sum_assignment(-prob_matrix)
        assignment: dict[str, int] = {}
        for r, c in zip(row_ind, col_ind):
            assignment[self.views[c]] = int(r)
        return assignment

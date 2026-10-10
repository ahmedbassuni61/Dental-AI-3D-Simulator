"""Tooth ROI Extractor and Shared Encoder Architecture for Dental Fault Detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn


@dataclass
class ToothPatch:
    """Cropped tooth image patch with clinical identity and mask."""

    crop_rgb: np.ndarray  # (H, W, 3)
    crop_mask: np.ndarray  # (H, W) bool
    fdi: int | None
    original_bbox: tuple[float, float, float, float]
    score: float
    view_label: str
    patient_id: str | None = None


class ToothRoiExtractor:
    """Extracts standardized tooth region-of-interest (ROI) crops for fault analysis."""

    def __init__(
        self,
        target_size: tuple[int, int] = (224, 224),
        padding_ratio: float = 0.15,
        mask_background: bool = False,
    ):
        self.target_size = target_size
        self.padding_ratio = padding_ratio
        self.mask_background = mask_background

    def extract_crop(
        self,
        image_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        mask: np.ndarray | None = None,
        fdi: int | None = None,
        score: float = 1.0,
        view_label: str = "frontal",
        patient_id: str | None = None,
    ) -> ToothPatch:
        """Crop and standardize a single tooth region."""
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = bbox

        # Expand with padding
        bw = x2 - x1
        bh = y2 - y1
        pad_x = bw * self.padding_ratio
        pad_y = bh * self.padding_ratio

        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(w, int(round(x2 + pad_x)))
        cy2 = min(h, int(round(y2 + pad_y)))

        # Safeguard dimensions
        if cx2 <= cx1:
            cx2 = min(w, cx1 + 1)
        if cy2 <= cy1:
            cy2 = min(h, cy1 + 1)

        crop = image_bgr[cy1:cy2, cx1:cx2].copy()

        # Crop mask if available
        if mask is not None:
            m_crop = mask[cy1:cy2, cx1:cx2].copy()
            if self.mask_background:
                crop[~m_crop] = 128  # Neutral gray background
        else:
            m_crop = np.ones((crop.shape[0], crop.shape[1]), dtype=bool)

        # Resize to target size
        crop_resized = cv2.resize(crop, self.target_size, interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(m_crop.astype(np.uint8), self.target_size, interpolation=cv2.INTER_NEAREST) > 0
        crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

        return ToothPatch(
            crop_rgb=crop_rgb,
            crop_mask=mask_resized,
            fdi=fdi,
            original_bbox=bbox,
            score=score,
            view_label=view_label,
            patient_id=patient_id,
        )


class ToothFaultClassifier(nn.Module):
    """Shared Tooth Vision Encoder + Multi-Label Fault Classification Head.

    Downstream pathologies:
    - Caries (dental decay)
    - Calculus / Plaque
    - Restorations / Fillings
    - Fractures / Cracks
    - Attrition / Enamel wear
    """

    DEFAULT_FAULT_CLASSES = [
        "caries",
        "calculus",
        "restoration",
        "fracture",
        "attrition",
    ]

    def __init__(
        self,
        backbone_type: str = "resnet34",
        num_faults: int = 5,
        embed_dim: int = 512,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_faults = num_faults
        self.embed_dim = embed_dim

        # Backbone feature extractor
        if backbone_type == "resnet34":
            import torchvision.models as models
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            m = models.resnet34(weights=weights)
            self.backbone = nn.Sequential(*list(m.children())[:-1])  # (B, 512, 1, 1)
            backbone_out = 512
        else:
            # Simple conv backbone fallback
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            backbone_out = 64

        self.projector = nn.Linear(backbone_out, embed_dim)
        self.fault_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_faults),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract fixed-dimensional tooth embedding."""
        feat = self.backbone(x)
        feat = torch.flatten(feat, 1)
        embed = self.projector(feat)
        return embed

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        embed = self.extract_features(x)
        logits = self.fault_head(embed)
        probs = torch.sigmoid(logits)
        return {"embedding": embed, "logits": logits, "probs": probs}

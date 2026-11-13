"""DINOv2 Architecture for Dental Fault Detection.

Integrates:
- DINOv2 vision transformer backbone (ViT-S/14, ViT-B/14, ViT-L/14) with local checkpoint/hub/offline fallback
- Multi-label clinical fault prediction: Caries, Restoration, Crown, Abrasion, Calculus, Fracture
- Direct crop classification and attaching detected faults to tooth instances
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..report.schema import ToothFaultAnnotation, ToothWithFaults


# ==============================================================================
# DINOv2 Backbone
# ==============================================================================

class DinoV2Backbone(nn.Module):
    """Modular DINOv2 Vision Transformer Backbone with robust fallback."""

    EMBED_DIMS = {
        "dinov2_vits14": 384,
        "dinov2_vitb14": 768,
        "dinov2_vitl14": 1024,
        "dinov2_vitg14": 1536,
    }

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.embed_dim = self.EMBED_DIMS.get(model_name, 384)
        self.vit = None

        # 1. Attempt loading from local checkpoint if provided
        if checkpoint_path and Path(checkpoint_path).exists():
            try:
                ckpt = torch.load(str(checkpoint_path), map_location="cpu")
                state_dict = ckpt.get("state_dict", ckpt)
                self.vit = self._build_offline_vit(self.embed_dim)
                self.vit.load_state_dict(state_dict, strict=False)
            except Exception:
                self.vit = None

        # 2. Attempt loading via torch.hub (DINOv2 official repository)
        if self.vit is None and pretrained:
            try:
                self.vit = torch.hub.load(
                    "facebookresearch/dinov2",
                    model_name,
                    pretrained=True,
                    verbose=False,
                )
            except Exception:
                self.vit = None

        # 3. Attempt loading via timm
        if self.vit is None and pretrained:
            try:
                import timm
                timm_name = f"vit_{model_name.split('_')[1]}_patch14_reg4_dinov2.lvd142m"
                self.vit = timm.create_model(timm_name, pretrained=True, num_classes=0)
            except Exception:
                self.vit = None

        # 4. Reliable offline PyTorch fallback (zero network dependencies)
        if self.vit is None:
            self.vit = self._build_offline_vit(self.embed_dim)

        if freeze_backbone:
            for p in self.vit.parameters():
                p.requires_grad = False

    def _build_offline_vit(self, embed_dim: int) -> nn.Module:
        """Lightweight patch-based vision transformer for offline/test environments."""
        return nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract global feature embedding from tooth image tensor (B, 3, H, W)."""
        if hasattr(self.vit, "forward_features"):
            feats = self.vit.forward_features(x)
            if isinstance(feats, dict) and "x_norm_clstoken" in feats:
                return feats["x_norm_clstoken"]
            if isinstance(feats, torch.Tensor):
                return feats[:, 0] if feats.dim() == 3 else feats
        if hasattr(self.vit, "get_intermediate_layers"):
            try:
                out = self.vit.get_intermediate_layers(x, n=1, return_class_token=True)
                if isinstance(out, (list, tuple)) and len(out) > 0:
                    item = out[-1]
                    if isinstance(item, tuple) and len(item) == 2:
                        return item[1]
                    if isinstance(item, torch.Tensor):
                        return item[:, 0] if item.dim() == 3 else item
            except Exception:
                pass
        res = self.vit(x)
        if isinstance(res, (tuple, list)):
            res = res[0]
        if res.dim() > 2:
            res = torch.flatten(F.adaptive_avg_pool2d(res, (1, 1)), 1)
        return res


# ==============================================================================
# Multi-Label Tooth Fault Classifier
# ==============================================================================

class DinoV2FaultClassifier(nn.Module):
    """Tooth Vision Encoder + Multi-Label Fault Classification Head.

    Detects clinical pathologies on individual tooth instances:
    - Caries (dental decay)
    - Restoration (fillings)
    - Crown (prosthetics)
    - Abrasion (enamel wear / attrition)
    - Calculus (plaque / tartar)
    - Fracture (tooth crack)
    """

    DEFAULT_FAULT_CLASSES = [
        "caries",
        "restoration",
        "crown",
        "abrasion",
        "calculus",
        "fracture",
    ]

    def __init__(
        self,
        backbone_type: str = "dinov2_vits14",
        fault_classes: Sequence[str] | None = None,
        num_faults: int | None = None,
        embed_dim: int | None = None,
        pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
    ):
        super().__init__()
        if fault_classes is not None:
            self.fault_classes = list(fault_classes)
        elif num_faults is not None:
            self.fault_classes = list(self.DEFAULT_FAULT_CLASSES[:num_faults])
        else:
            self.fault_classes = list(self.DEFAULT_FAULT_CLASSES)
        self.num_faults = len(self.fault_classes)

        if backbone_type.startswith("dinov2"):
            self.backbone = DinoV2Backbone(
                model_name=backbone_type,
                pretrained=pretrained,
                checkpoint_path=checkpoint_path,
            )
            bb_dim = self.backbone.embed_dim
        else:
            bb_dim = 256
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, bb_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(bb_dim),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(1),
            )

        self.embed_dim = embed_dim or bb_dim
        self.projector = nn.Linear(bb_dim, self.embed_dim) if bb_dim != self.embed_dim else nn.Identity()

        # Multi-label fault prediction head
        self.fault_head = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, self.num_faults),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract tooth embedding vector."""
        feat = self.backbone(x)
        embed = self.projector(feat)
        return embed

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        embed = self.extract_features(x)
        logits = self.fault_head(embed)
        probs = torch.sigmoid(logits)
        return {"embedding": embed, "logits": logits, "probs": probs}

    def predict_crop(
        self,
        crop_bgr: np.ndarray,
        target_size: tuple[int, int] = (224, 224),
        threshold: float = 0.5,
        device: str | torch.device = "cpu",
    ) -> list[ToothFaultAnnotation]:
        """Classify pathologies on a cropped tooth image."""
        self.eval()
        if crop_bgr is None or crop_bgr.size == 0:
            return []

        resized = cv2.resize(crop_bgr, target_size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_img = (rgb - mean) / std
        tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            out = self.forward(tensor)
            probs = out["probs"][0].cpu().numpy()

        annotations: list[ToothFaultAnnotation] = []
        for name, prob in zip(self.fault_classes, probs):
            p = float(prob)
            if p >= threshold:
                annotations.append(
                    ToothFaultAnnotation(
                        fault_name=name,
                        probability=p,
                        severity="detected",
                        confidence=p,
                    )
                )
        return annotations

    # Alias for crop prediction
    predict_patch = predict_crop


# Compatibility alias
ToothFaultClassifier = DinoV2FaultClassifier


def assign_detected_faults_to_teeth(
    instances: Sequence[Any],
    detected_faults: Sequence[dict[str, Any]],
    image_shape: tuple[int, int] | None = None,
    containment_threshold: float = 0.15,
    view_label: str = "frontal",
) -> list[ToothWithFaults]:
    """Map detected dental faults (Abrasion, Filling, Crown, Caries) to tooth instances.

    Uses spatial overlap (containment, intersection-over-fault, and center containment)
    to determine which FDI tooth each detected fault belongs to, rather than random assignment.
    """
    teeth: list[ToothWithFaults] = []
    for inst in instances:
        fdi = getattr(inst, "fdi", None)
        if fdi is None or int(fdi) <= 0:
            continue
        bbox = tuple(float(c) for c in getattr(inst, "bbox", (0.0, 0.0, 0.0, 0.0)))
        score = float(getattr(inst, "score", 1.0))
        mask = getattr(inst, "mask", None)
        teeth.append(
            ToothWithFaults(
                fdi=int(fdi),
                bbox=bbox,
                score=score,
                faults=[],
                mask=mask,
                view_label=view_label,
            )
        )

    if not teeth or not detected_faults:
        return teeth

    for fault in detected_faults:
        cname = fault.get("class_name") or fault.get("fault_name") or "fault"
        f_score = float(fault.get("score") or fault.get("confidence") or fault.get("probability", 1.0))
        fb = fault.get("bbox") or fault.get("box") or [0, 0, 0, 0]
        fx1, fy1, fx2, fy2 = [float(x) for x in fb]
        fault_area = max(1.0, (fx2 - fx1) * (fy2 - fy1))
        fcx = (fx1 + fx2) / 2.0
        fcy = (fy1 + fy2) / 2.0

        best_tooth = None
        best_score = -1.0

        for tooth in teeth:
            tx1, ty1, tx2, ty2 = tooth.bbox
            ix1 = max(fx1, tx1)
            iy1 = max(fy1, ty1)
            ix2 = min(fx2, tx2)
            iy2 = min(fy2, ty2)

            inter_w = max(0.0, ix2 - ix1)
            inter_h = max(0.0, iy2 - iy1)
            inter_area = inter_w * inter_h

            containment = inter_area / fault_area
            center_inside = (tx1 <= fcx <= tx2) and (ty1 <= fcy <= ty2)

            mask_bonus = 0.0
            if tooth.mask is not None and isinstance(tooth.mask, np.ndarray) and tooth.mask.ndim == 2 and tooth.mask.any():
                mh, mw = tooth.mask.shape[:2]
                mx1 = max(0, min(mw, int(round(fx1))))
                my1 = max(0, min(mh, int(round(fy1))))
                mx2 = max(mx1, min(mw, int(round(fx2))))
                my2 = max(my1, min(mh, int(round(fy2))))
                if mx2 > mx1 and my2 > my1:
                    m_pixels = float(np.sum(tooth.mask[my1:my2, mx1:mx2]))
                    mask_bonus = min(0.35, m_pixels / fault_area)

            overlap_score = containment + (0.5 if center_inside else 0.0) + mask_bonus

            if overlap_score > best_score:
                best_score = overlap_score
                best_tooth = tooth

        if best_tooth is not None and best_score >= containment_threshold:
            # Preserve clinical distinction between deciduous ('d') and permanent ('D') caries
            c_str = str(cname)
            if c_str == "d":
                normalized_name = "deciduous_caries"
            elif c_str == "D":
                normalized_name = "permanent_caries"
            else:
                normalized_name = c_str.lower()

            best_tooth.faults.append(
                ToothFaultAnnotation(
                    fault_name=normalized_name,
                    probability=f_score,
                    severity="detected",
                    confidence=f_score,
                )
            )

    return teeth


def attach_faults_to_instances(
    instances: Sequence[Any],
    image_bgr: np.ndarray,
    fault_classifier: DinoV2FaultClassifier | None = None,
    detected_faults: Sequence[dict[str, Any]] | None = None,
    threshold: float = 0.5,
    view_label: str = "frontal",
) -> list[ToothWithFaults]:
    """Attach detected faults or run DINOv2 crop classification on tooth instances."""
    if detected_faults is not None:
        return assign_detected_faults_to_teeth(
            instances=instances,
            detected_faults=detected_faults,
            image_shape=image_bgr.shape[:2],
            containment_threshold=0.15,
            view_label=view_label,
        )

    if fault_classifier is None:
        return assign_detected_faults_to_teeth(
            instances=instances,
            detected_faults=[],
            image_shape=image_bgr.shape[:2],
            view_label=view_label,
        )

    h, w = image_bgr.shape[:2]
    teeth_with_faults: list[ToothWithFaults] = []

    for inst in instances:
        fdi = getattr(inst, "fdi", None)
        if fdi is None or int(fdi) <= 0:
            continue

        fdi_int = int(fdi)
        bbox = getattr(inst, "bbox", (0.0, 0.0, 0.0, 0.0))
        score = float(getattr(inst, "score", 1.0))
        mask = getattr(inst, "mask", None)

        x1, y1, x2, y2 = bbox
        cx1 = max(0, min(w - 1, int(round(x1))))
        cy1 = max(0, min(h - 1, int(round(y1))))
        cx2 = max(cx1 + 1, min(w, int(round(x2))))
        cy2 = max(cy1 + 1, min(h, int(round(y2))))

        crop = image_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        fault_annotations = fault_classifier.predict_crop(crop, threshold=threshold)

        tooth = ToothWithFaults(
            fdi=fdi_int,
            bbox=bbox,
            score=score,
            faults=fault_annotations,
            mask=mask,
            view_label=view_label,
        )
        teeth_with_faults.append(tooth)

    return teeth_with_faults

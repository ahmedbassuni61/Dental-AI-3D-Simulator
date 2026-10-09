"""
Custom Compound Loss Functions for Dental Pathology Instance Segmentation.
Tailored for AlphaDent intraoral photography to handle:
1. High foreground-background RoI pixel disparity (small demineralized lesions occupying <10% of RoI)
2. Fine margin boundaries on composite restorations and wear facets
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mmdet.registry import MODELS
except ImportError:
    class _DummyRegistry:
        def register_module(self):
            return lambda cls: cls
        def get(self, name):
            return None
        def __contains__(self, name):
            return False
    MODELS = _DummyRegistry()


@MODELS.register_module()
class DentalCompoundMaskLoss(nn.Module):
    """
    Compound BCE + Dice Loss for Dental Instance Mask Segmentation.

    Loss = loss_weight * (bce_weight * L_BCE + dice_weight * L_Dice)

    Why this is critical for dental imaging:
    - Standard Binary Cross-Entropy treats every pixel equally. Inside an RoI crop
      surrounding a tooth fissure, 85-95% of pixels are healthy tooth enamel background.
      BCE gradients are dominated by background pixels, leading to under-segmented masks.
    - Dice Loss measures the set overlap ratio 2|X ∩ Y| / (|X| + |Y|), which is
      scale-invariant and completely immune to the surrounding background pixel ratio.
    - Combining both ensures smooth pixel probability optimization (BCE) while guaranteeing
      strong gradient flow on tiny fissure tips and micro-abrasions (Dice).
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        loss_weight: float = 1.0,
        eps: float = 1e-5,
        reduction: str = "mean",
        use_mask: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.loss_weight = float(loss_weight)
        self.eps = float(eps)
        self.reduction = reduction
        self.use_mask = bool(use_mask)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        avg_factor: Optional[int] = None,
        reduction_override: Optional[str] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            pred (Tensor): Predicted mask logits before sigmoid activation.
                Shape (N, C, H, W) for multi-class heads, or (N, H, W) / (N, 1, H, W).
            target (Tensor): Binary ground truth masks with values in {0, 1}.
                Shape (N, H, W).
            label (Tensor, optional): Ground-truth class labels for each RoI instance.
                Shape (N,) with integer class indices. Passed as 3rd arg by FCNMaskHead.
            weight (Tensor, optional): Sample-wise loss weights.
            avg_factor (int, optional): Average factor for reduction.
            reduction_override (str, optional): The reduction method override.

        Returns:
            Tensor: Scaled compound loss.
        """
        if pred.numel() == 0 or target.numel() == 0:
            return pred.sum() * 0.0

        # Resolve class label for multi-class mask heads:
        # FCNMaskHead calls self.loss_mask(mask_preds, mask_targets, labels)
        class_label = label
        if class_label is None:
            if 'labels' in kwargs and kwargs['labels'] is not None:
                class_label = kwargs['labels']
            elif 'label' in kwargs and kwargs['label'] is not None:
                class_label = kwargs['label']
            elif weight is not None and weight.dtype in (torch.int64, torch.int32, torch.long):
                class_label = weight
                weight = None

        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)

        # Multi-class mask prediction: slice to the ground-truth class channel
        if pred.dim() == 4 and target.dim() == 3:
            if pred.size(1) == 1:
                pred = pred.squeeze(1)
            elif class_label is not None:
                if class_label.dim() == 1 and class_label.size(0) == pred.size(0):
                    valid = (class_label >= 0) & (class_label < pred.size(1))
                    if not valid.all():
                        pred = pred[valid]
                        target = target[valid]
                        class_label = class_label[valid]
                        if weight is not None and weight.dim() == 1:
                            weight = weight[valid]
                    if pred.size(0) == 0:
                        return pred.sum() * 0.0
                    inds = torch.arange(0, pred.size(0), dtype=torch.long, device=pred.device)
                    pred = pred[inds, class_label]

        # Ensure target is float matching pred
        target = target.to(pred.dtype)

        # 1. Binary Cross-Entropy with Logits
        bce = F.binary_cross_entropy_with_logits(
            pred, target, reduction="none"
        )
        if weight is not None:
            bce = bce * weight

        reduction = reduction_override or self.reduction
        if reduction == "mean":
            bce_loss = bce.mean()
        elif reduction == "sum":
            bce_loss = bce.sum()
        else:
            bce_loss = bce

        # 2. Soft Dice Loss
        pred_sigmoid = torch.sigmoid(pred)

        # Flatten spatial dimensions per RoI instance: (N, -1)
        if pred_sigmoid.dim() > 1:
            pred_flat = pred_sigmoid.flatten(1)
            target_flat = target.flatten(1)
        else:
            pred_flat = pred_sigmoid.unsqueeze(0)
            target_flat = target.unsqueeze(0)

        intersection = (pred_flat * target_flat).sum(dim=1)
        cardinality = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        dice = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        dice_loss = 1.0 - dice

        if weight is not None and weight.dim() == 1 and weight.size(0) == dice_loss.size(0):
            dice_loss = dice_loss * weight

        if reduction == "mean":
            dice_loss = dice_loss.mean()
        elif reduction == "sum":
            dice_loss = dice_loss.sum()

        total_loss = (
            self.bce_weight * bce_loss + self.dice_weight * dice_loss
        ) * self.loss_weight

        return total_loss

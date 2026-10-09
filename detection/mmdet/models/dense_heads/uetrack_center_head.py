#!/usr/bin/env python3
"""
UETrack-Style Anchor-Free Center Head for DinoDental.

Transplanted from UETrack (Kang et al., 2026, Section 3.3 / decoder.py):
- Replaces two-stage Mask R-CNN (no RPN, no anchors, no RoIAlign).
- Multi-scale FPN feature fusion (P2-P5) into Stride-4 representation.
- Center heatmap branch with Gaussian Focal Loss.
- Sub-pixel offset branch with L1 Loss.
- Size regression branch (w, h) with GIoU + L1 Loss in normalized coordinates.
- 3x3 local max-pool peak extraction for anchor-free inference.
"""

from typing import Dict, List, Optional, Tuple, Union
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mmdet.registry import MODELS
except ImportError:
    try:
        from mmengine.registry import MODELS
    except ImportError:
        MODELS = None

try:
    from mmengine.structures import InstanceData
except ImportError:
    try:
        from mmdet.structures import InstanceData
    except ImportError:
        InstanceData = dict

try:
    from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
except ImportError:
    try:
        from mmdet.models.dense_heads import BaseDenseHead
    except ImportError:
        BaseDenseHead = nn.Module


def gaussian2D(radius: int, sigma: float = 1.0, dtype=torch.float32, device="cpu") -> torch.Tensor:
    """Generates a 2D Gaussian kernel."""
    x = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    y = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    gaussian = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return gaussian


def gaussian_radius(det_size: Tuple[float, float], min_overlap: float = 0.3) -> int:
    """Computes Gaussian radius for CenterNet target generation."""
    height, width = det_size
    a1 = 1.0
    b1 = (height + width)
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 ** 2 - 4 * a1 * c1))
    r1 = (b1 - sq1) / (2 * a1)

    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = math.sqrt(max(0.0, b2 ** 2 - 4 * a2 * c2))
    r2 = (b2 - sq2) / (2 * a2)

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    sq3 = math.sqrt(max(0.0, b3 ** 2 - 4 * a3 * c3))
    r3 = (b3 + sq3) / (2 * a3)

    return max(0, int(min(r1, r2, r3)))


def draw_truncate_gaussian(heatmap: torch.Tensor, center: Tuple[int, int], radius: int) -> None:
    """Draws a 2D Gaussian peak truncated at image borders onto a heatmap tensor."""
    diameter = 2 * radius + 1
    gaussian = gaussian2D(radius, sigma=diameter / 6.0, dtype=heatmap.dtype, device=heatmap.device)

    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[0], heatmap.shape[1]

    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]

    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        torch.max(masked_heatmap, masked_gaussian, out=masked_heatmap)


def bbox_giou_loss(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Computes GIoU loss between paired boxes [N, 4] in [x1, y1, x2, y2] format.
    Returns 1 - GIoU (range [0, 2]).
    """
    if boxes1.shape[0] == 0:
        return boxes1.sum() * 0.0

    x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

    intersection = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)
    union = area1 + area2 - intersection + 1e-7
    iou = intersection / union

    # Smallest enclosing convex box
    cx1 = torch.min(boxes1[:, 0], boxes2[:, 0])
    cy1 = torch.min(boxes1[:, 1], boxes2[:, 1])
    cx2 = torch.max(boxes1[:, 2], boxes2[:, 2])
    cy2 = torch.max(boxes1[:, 3], boxes2[:, 3])
    c_area = (cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0) + 1e-7

    giou = iou - (c_area - union) / c_area
    return 1.0 - giou


class ConvModule(nn.Module):
    """Standard Conv2d + GroupNorm + ReLU block matching UETrack."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        num_groups = min(16, out_channels)
        while out_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups, out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


def _build_branch(in_channels: int, channel: int, out_channels: int) -> nn.Sequential:
    """Builds a 4-conv progressive refinement branch matching UETrack CenterPredictor."""
    c1 = channel
    c2 = max(16, channel // 2)
    c3 = max(16, channel // 4)
    c4 = max(16, channel // 8)
    return nn.Sequential(
        ConvModule(in_channels, c1),
        ConvModule(c1, c2),
        ConvModule(c2, c3),
        ConvModule(c3, c4),
        nn.Conv2d(c4, out_channels, kernel_size=1, bias=True)
    )


def register_if_available(cls):
    if MODELS is not None:
        return MODELS.register_module()(cls)
    return cls


@register_if_available
class UETrackCenterHead(BaseDenseHead):
    """
    Anchor-Free Dense Center Head transplanted from UETrack.

    Operates directly on multi-scale or single-scale feature maps:
    1. Multi-scale feature fusion across all FPN levels into Stride 4 representation.
    2. Center Heatmap Branch (Gaussian Focal Loss).
    3. Sub-pixel Offset Branch (L1 Loss).
    4. Box Dimension Branch (GIoU + L1 Loss in normalized coordinates).
    """

    def __init__(
        self,
        num_classes: int = 4,
        in_channels: int = 256,
        feat_channels: int = 256,
        feat_stride: int = 4,
        loss_center_weight: float = 1.0,
        loss_offset_weight: float = 1.0,
        loss_size_weight: float = 2.0,
        score_thr: float = 0.05,
        test_topk: int = 100,
        init_cfg: Optional[Dict] = None,
        **kwargs,
    ):
        if BaseDenseHead is not nn.Module and init_cfg is not None:
            super().__init__(init_cfg=init_cfg)
        else:
            super().__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.feat_stride = feat_stride
        self.loss_center_weight = loss_center_weight
        self.loss_offset_weight = loss_offset_weight
        self.loss_size_weight = loss_size_weight
        self.score_thr = score_thr
        self.test_topk = test_topk

        # Multi-level fusion conv to merge FPN levels cleanly
        num_groups = min(16, in_channels)
        while in_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, in_channels),
            nn.ReLU(inplace=True)
        )

        # 1. Center heatmap branch: predicts num_classes channels
        self.heatmap_branch = _build_branch(in_channels, feat_channels, num_classes)

        # 2. Sub-pixel offset branch: predicts (dx, dy)
        self.offset_branch = _build_branch(in_channels, feat_channels, 2)

        # 3. Size regression branch: predicts (w, h) normalized to [0, 1]
        self.size_branch = _build_branch(in_channels, feat_channels, 2)

        self._init_head_weights()

    def _init_head_weights(self):
        # Center heatmap bias initialized to -2.19 (prior probability 0.1) for focal loss stability
        final_conv = self.heatmap_branch[-1]
        nn.init.constant_(final_conv.bias, -2.19)
        # Offset and size final conv weights zero-initialized
        nn.init.zeros_(self.offset_branch[-1].weight)
        nn.init.zeros_(self.offset_branch[-1].bias)
        nn.init.zeros_(self.size_branch[-1].weight)
        nn.init.zeros_(self.size_branch[-1].bias)

    def forward_single(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on fused Stride-4 feature map."""
        heatmap = self.heatmap_branch(feat).sigmoid()
        heatmap = torch.clamp(heatmap, min=1e-4, max=1.0 - 1e-4)

        offset = self.offset_branch(feat)
        # Size uses sigmoid to normalize bounding box dimension in [0, 1]
        size = self.size_branch(feat).sigmoid()
        return heatmap, offset, size

    def forward(self, feats: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]]) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        Fuses all FPN feature levels (P2, P3, P4, P5) into highest resolution P2 (Stride 4).
        This guarantees every FPN level participates in backprop, eliminating DDP unused parameter errors.
        """
        if isinstance(feats, (list, tuple)):
            if len(feats) > 1:
                p2 = feats[0]
                target_hw = p2.shape[2:]
                fused = p2
                for i in range(1, len(feats)):
                    fused = fused + F.interpolate(feats[i], size=target_hw, mode="bilinear", align_corners=False)
                feat = self.fusion_conv(fused)
            else:
                feat = self.fusion_conv(feats[0])
        else:
            feat = self.fusion_conv(feats)

        heatmap, offset, size = self.forward_single(feat)
        return [heatmap], [offset], [size]

    def loss_by_feat(
        self,
        heatmaps: List[torch.Tensor],
        offsets: List[torch.Tensor],
        sizes: List[torch.Tensor],
        batch_gt_instances: List,
        batch_img_metas: Optional[List] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Calculates Gaussian Focal Loss, Offset L1 Loss, and Size GIoU + L1 Loss."""
        pred_heatmap = heatmaps[0]
        pred_offset = offsets[0]
        pred_size = sizes[0]

        device = pred_heatmap.device
        b, c, h, w = pred_heatmap.shape

        target_heatmap = torch.zeros_like(pred_heatmap)
        target_offset = torch.zeros((b, 2, h, w), device=device)
        target_size = torch.zeros((b, 2, h, w), device=device)
        mask = torch.zeros((b, 1, h, w), device=device)

        pred_boxes_list = []
        target_boxes_list = []

        total_targets = 0

        for i, gt in enumerate(batch_gt_instances):
            bboxes = getattr(gt, "bboxes", None) if hasattr(gt, "bboxes") else gt.get("bboxes", None)
            labels = getattr(gt, "labels", None) if hasattr(gt, "labels") else gt.get("labels", None)

            if bboxes is None or len(bboxes) == 0:
                continue

            for bbox, label in zip(bboxes, labels):
                cls_id = int(label)
                if cls_id < 0 or cls_id >= self.num_classes:
                    continue

                x1, y1, x2, y2 = bbox[:4]
                fx1, fy1 = float(x1) / self.feat_stride, float(y1) / self.feat_stride
                fx2, fy2 = float(x2) / self.feat_stride, float(y2) / self.feat_stride

                bw = max(1e-2, fx2 - fx1)
                bh = max(1e-2, fy2 - fy1)
                cx = (fx1 + fx2) / 2.0
                cy = (fy1 + fy2) / 2.0

                icx = int(math.floor(cx))
                icy = int(math.floor(cy))

                if 0 <= icx < w and 0 <= icy < h:
                    radius = gaussian_radius((bh, bw), min_overlap=0.3)
                    draw_truncate_gaussian(target_heatmap[i, cls_id], (icx, icy), radius)

                    # Sub-pixel offset target
                    dx = cx - icx
                    dy = cy - icy
                    target_offset[i, 0, icy, icx] = dx
                    target_offset[i, 1, icy, icx] = dy

                    # Normalized box size target [0, 1] relative to feature map
                    norm_bw = bw / float(w)
                    norm_bh = bh / float(h)
                    target_size[i, 0, icy, icx] = norm_bw
                    target_size[i, 1, icy, icx] = norm_bh

                    mask[i, 0, icy, icx] = 1.0
                    total_targets += 1

                    # Collect paired boxes for GIoU calculation
                    pred_dx = pred_offset[i, 0, icy, icx]
                    pred_dy = pred_offset[i, 1, icy, icx]
                    pred_bw = pred_size[i, 0, icy, icx]
                    pred_bh = pred_size[i, 1, icy, icx]

                    pred_cx = (icx + pred_dx) / float(w)
                    pred_cy = (icy + pred_dy) / float(h)
                    p_x1 = pred_cx - pred_bw / 2.0
                    p_y1 = pred_cy - pred_bh / 2.0
                    p_x2 = pred_cx + pred_bw / 2.0
                    p_y2 = pred_cy + pred_bh / 2.0
                    pred_boxes_list.append(torch.stack([p_x1, p_y1, p_x2, p_y2]))

                    gt_cx = cx / float(w)
                    gt_cy = cy / float(h)
                    g_x1 = gt_cx - norm_bw / 2.0
                    g_y1 = gt_cy - norm_bh / 2.0
                    g_x2 = gt_cx + norm_bw / 2.0
                    g_y2 = gt_cy + norm_bh / 2.0
                    target_boxes_list.append(torch.tensor([g_x1, g_y1, g_x2, g_y2], device=device, dtype=torch.float32))

        num_pos = max(1.0, float(total_targets))

        # 1. Gaussian Focal Loss for center heatmap
        pos_mask = (target_heatmap == 1.0)
        neg_mask = (target_heatmap < 1.0)

        pos_loss = -torch.log(pred_heatmap[pos_mask]) * ((1.0 - pred_heatmap[pos_mask]) ** 2.0)
        neg_loss = -torch.log(1.0 - pred_heatmap[neg_mask]) * (pred_heatmap[neg_mask] ** 2.0) * ((1.0 - target_heatmap[neg_mask]) ** 4.0)
        loss_heatmap = (pos_loss.sum() + neg_loss.sum()) / num_pos

        # 2. Sub-pixel Offset L1 Loss
        offset_mask = mask.expand(-1, 2, -1, -1)
        loss_offset = F.l1_loss(pred_offset[offset_mask == 1.0], target_offset[offset_mask == 1.0], reduction="sum") / num_pos

        # 3. Size GIoU + L1 Loss (normalized)
        size_mask = mask.expand(-1, 2, -1, -1)
        loss_size_l1 = F.l1_loss(pred_size[size_mask == 1.0], target_size[size_mask == 1.0], reduction="sum") / num_pos

        if len(pred_boxes_list) > 0:
            p_boxes = torch.stack(pred_boxes_list)
            t_boxes = torch.stack(target_boxes_list)
            loss_giou = bbox_giou_loss(p_boxes, t_boxes).mean()
        else:
            loss_giou = pred_size.sum() * 0.0

        total_size_loss = loss_size_l1 + loss_giou

        return {
            "loss_center_heatmap": loss_heatmap * self.loss_center_weight,
            "loss_offset": loss_offset * self.loss_offset_weight,
            "loss_size": total_size_loss * self.loss_size_weight,
        }

    def loss(self, feats: Tuple[torch.Tensor, ...], batch_data_samples: List) -> Dict[str, torch.Tensor]:
        """MMDetection loss entrypoint."""
        heatmaps, offsets, sizes = self(feats)
        batch_gt_instances = [s.gt_instances for s in batch_data_samples]
        batch_img_metas = [s.metainfo for s in batch_data_samples]
        return self.loss_by_feat(heatmaps, offsets, sizes, batch_gt_instances, batch_img_metas)

    def predict_by_feat(
        self,
        heatmaps: List[torch.Tensor],
        offsets: List[torch.Tensor],
        sizes: List[torch.Tensor],
        batch_img_metas: Optional[List] = None,
        rescale: bool = True,
        **kwargs,
    ) -> List:
        """
        Extracts peak detections via 3x3 local max-pooling (CenterNet style)
        without any RPN proposals.
        """
        pred_heatmap = heatmaps[0]
        pred_offset = offsets[0]
        pred_size = sizes[0]

        b, c, h, w = pred_heatmap.shape

        # 3x3 Max-Pooling peak extraction
        hmax = F.max_pool2d(pred_heatmap, kernel_size=3, stride=1, padding=1)
        keep = (pred_heatmap == hmax)
        peaks = pred_heatmap * keep.float()

        results_list = []

        for i in range(b):
            scores = peaks[i].reshape(-1)
            topk_scores, topk_inds = torch.topk(scores, min(self.test_topk, scores.size(0)))

            valid_mask = topk_scores > self.score_thr
            if not valid_mask.any():
                if InstanceData is not dict:
                    inst = InstanceData(
                        bboxes=torch.zeros((0, 4), device=pred_heatmap.device),
                        scores=torch.zeros((0,), device=pred_heatmap.device),
                        labels=torch.zeros((0,), dtype=torch.long, device=pred_heatmap.device)
                    )
                else:
                    inst = {
                        "bboxes": torch.zeros((0, 4), device=pred_heatmap.device),
                        "scores": torch.zeros((0,), device=pred_heatmap.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=pred_heatmap.device)
                    }
                results_list.append(inst)
                continue

            topk_scores = topk_scores[valid_mask]
            topk_inds = topk_inds[valid_mask]

            topk_classes = topk_inds // (h * w)
            topk_spatial = topk_inds % (h * w)
            topk_ys = (topk_spatial // w).to(torch.float32)
            topk_xs = (topk_spatial % w).to(torch.float32)

            spatial_inds = topk_spatial.unsqueeze(0).expand(2, -1).unsqueeze(0)
            offset_i = pred_offset[i].reshape(2, h * w).gather(1, spatial_inds[0])
            size_i = pred_size[i].reshape(2, h * w).gather(1, spatial_inds[0])

            # Reconstruct pixel coordinates: (norm_coord * feat_dim) * stride
            cx = (topk_xs + offset_i[0]) * self.feat_stride
            cy = (topk_ys + offset_i[1]) * self.feat_stride
            bw = size_i[0] * (w * self.feat_stride)
            bh = size_i[1] * (h * self.feat_stride)

            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            x2 = cx + bw / 2.0
            y2 = cy + bh / 2.0
            bboxes = torch.stack([x1, y1, x2, y2], dim=-1)

            if rescale and batch_img_metas is not None and i < len(batch_img_metas):
                meta = batch_img_metas[i]
                scale_factor = meta.get("scale_factor", None)
                if scale_factor is not None:
                    if isinstance(scale_factor, (list, tuple)):
                        sf = bboxes.new_tensor(scale_factor[:2])
                        bboxes[:, 0::2] /= sf[0]
                        bboxes[:, 1::2] /= sf[1]
                    elif isinstance(scale_factor, torch.Tensor):
                        sf = scale_factor[:2].to(bboxes.device)
                        bboxes[:, 0::2] /= sf[0]
                        bboxes[:, 1::2] /= sf[1]

            if InstanceData is not dict:
                inst = InstanceData(
                    bboxes=bboxes,
                    scores=topk_scores,
                    labels=topk_classes.to(torch.long)
                )
            else:
                inst = {
                    "bboxes": bboxes,
                    "scores": topk_scores,
                    "labels": topk_classes.to(torch.long)
                }
            results_list.append(inst)

        return results_list

    def predict(self, feats: Tuple[torch.Tensor, ...], batch_data_samples: List, rescale: bool = True) -> List:
        """MMDetection prediction entrypoint."""
        heatmaps, offsets, sizes = self(feats)
        batch_img_metas = [s.metainfo for s in batch_data_samples]
        return self.predict_by_feat(heatmaps, offsets, sizes, batch_img_metas, rescale=rescale)


# Secondary registration check
if MODELS is not None and "UETrackCenterHead" not in MODELS:
    try:
        MODELS.register_module(module=UETrackCenterHead, name="UETrackCenterHead")
    except Exception:
        pass

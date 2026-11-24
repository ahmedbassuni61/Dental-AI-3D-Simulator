"""Ultra-lightweight and Dental Spatial-Aware Routers for YOLO26-Master MoE.

Extracted and refined from YOLO-Master for DinoDental.
Provides:
- BaseRouter: Core Top-K selection with soft (training) and hard (inference) routing.
- UltraEfficientRouter: Depthwise-separable routing with aggressive spatial pooling.
- DentalSpatialRouter: Specialized router with bilateral strip-pooling (GAP + Vert + Horiz)
  to preserve dental quadrant and maxillary/mandibular spatial layout.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseRouter(nn.Module):
    """Base router with Top-K selection and FP32 numerical safety."""

    def __init__(
        self,
        num_experts: int,
        top_k: int = 2,
        capacity_factor: Optional[float] = None,
        temperature: float = 1.0,
        noise_std: float = 1.0,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = min(int(top_k), self.num_experts)
        self.capacity_factor = capacity_factor
        self.temperature = max(float(temperature), 1e-3)
        self.noise_std = float(noise_std)

    def set_noise_std(self, noise_std: float) -> None:
        """Anneal exploration noise over training epochs to prevent late routing jitter."""
        self.noise_std = max(float(noise_std), 0.0)

    def set_temperature(self, temp: float) -> None:
        """Anneal softmax temperature over training epochs."""
        self.temperature = max(float(temp), 1e-3)

    def _process_logits(
        self,
        logits: torch.Tensor,
        training: bool,
        top_k: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Process raw logits into Top-K normalized routing weights and indices.

        Returns:
            topk_vals: [B, K] or [B, K, 1, 1] normalized gating weights
            topk_indices: [B, K] or [B, K, 1, 1] selected expert indices
            usage_frequency: [E] average expert assignment frequency (training only)
            importance: [E] average expert probability weight (training only)
            z_loss: scalar tensor measuring logit explosion (training only)
        """
        B = logits.shape[0]
        k = self.top_k if top_k is None else min(int(top_k), self.num_experts)

        # 1. Noise injection during training (exploration)
        if training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std

        # 2. Clamping for numerical stability under FP16/AMP
        logits_clamped = logits.clamp(-30.0, 30.0)
        scaled_logits = logits_clamped / self.temperature

        # 3. Router Z-loss (prevents logit drift)
        z_loss = None
        if training:
            z_loss = torch.logsumexp(scaled_logits.float(), dim=1).pow(2).mean()

        # 4. Probabilities computed strictly in FP32
        probs = F.softmax(scaled_logits.float(), dim=1).type_as(logits)

        # 5. Top-K selection
        topk_vals, topk_indices = torch.topk(probs, k, dim=1)

        # 6. Training (Soft Top-K) vs Inference (Hard Top-K)
        # Re-normalize Top-K values so their sum equals 1.0
        topk_vals = topk_vals / topk_vals.sum(dim=1, keepdim=True).clamp_min(1e-6)

        if training:
            importance = probs.mean(dim=0).view(self.num_experts)
            mask = F.one_hot(topk_indices.view(B, k), num_classes=self.num_experts).float()
            usage_frequency = mask.sum(dim=[0, 1]) / max(B * k, 1)
            return topk_vals, topk_indices, usage_frequency, importance, z_loss
        else:
            return topk_vals, topk_indices, None, None, None


class UltraEfficientRouter(BaseRouter):
    """Depthwise-separable router with aggressive downsampling.

    FLOPs reduction: ~95% relative to local dense routing.
    """

    def __init__(
        self,
        in_channels: int,
        num_experts: int = 4,
        top_k: int = 2,
        reduction: int = 8,
        pool_scale: int = 8,
        temperature: float = 1.0,
        noise_std: float = 1.0,
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            temperature=temperature,
            noise_std=noise_std,
        )
        self.in_channels = in_channels
        self.pool_scale = pool_scale
        reduced = max(in_channels // reduction, 8)

        self.router = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.GroupNorm(min(8, in_channels), in_channels),
            nn.SiLU(inplace=False),
            nn.Conv2d(in_channels, reduced, 1, bias=False),
            nn.GroupNorm(min(4, reduced), reduced),
            nn.SiLU(inplace=False),
            nn.Conv2d(reduced, num_experts, 1, bias=True),
        )

    def forward(
        self, x: torch.Tensor, top_k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, C, H, W = x.shape
        if H > self.pool_scale and W > self.pool_scale:
            x_down = F.avg_pool2d(x, kernel_size=self.pool_scale, stride=self.pool_scale)
        else:
            x_down = x

        logits = self.router(x_down)
        global_logits = logits.mean(dim=[2, 3])  # [B, E]
        return self._process_logits(global_logits, self.training, top_k=top_k)


class DentalSpatialRouter(BaseRouter):
    """Dental-specific router preserving bilateral arch symmetry and vertical quadrant separation.

    Fuses:
    - Global Average Pooling (overall scene brightness and camera type)
    - Vertical strip pooling (maxillary arch vs mandibular arch differentiation)
    - Horizontal strip pooling (quadrant 1/4 vs quadrant 2/3 lateral alignment)
    """

    def __init__(
        self,
        in_channels: int,
        num_experts: int = 4,
        top_k: int = 2,
        reduction: int = 8,
        temperature: float = 1.0,
        noise_std: float = 1.0,
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            temperature=temperature,
            noise_std=noise_std,
        )
        self.in_channels = in_channels
        reduced = max(in_channels // reduction, 8)

        # Compress 3 fused spatial perspectives: [Global; Vert; Horiz] -> 3 * C -> reduced
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 3, reduced, 1, bias=False),
            nn.GroupNorm(min(4, reduced), reduced),
            nn.SiLU(inplace=False),
            nn.Conv2d(reduced, num_experts, 1, bias=True),
        )

    def forward(
        self, x: torch.Tensor, top_k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, C, H, W = x.shape

        # 1. Global context [B, C, 1, 1]
        p_global = F.adaptive_avg_pool2d(x, (1, 1))

        # 2. Vertical asymmetry (Maxillary vs Mandibular arch separation) [B, C, 1, 1]
        mid_h = max(H // 2, 1)
        p_top = x[:, :, :mid_h, :].mean(dim=[2, 3], keepdim=True)
        p_bot = x[:, :, mid_h:, :].mean(dim=[2, 3], keepdim=True)
        p_vert = p_top - p_bot

        # 3. Horizontal asymmetry (Bilateral quadrant 1/4 vs 2/3 contrast) [B, C, 1, 1]
        mid_w = max(W // 2, 1)
        p_left = x[:, :, :, :mid_w].mean(dim=[2, 3], keepdim=True)
        p_right = x[:, :, :, mid_w:].mean(dim=[2, 3], keepdim=True)
        p_horiz = p_left - p_right

        # Concatenate along channel dimension: [B, 3*C, 1, 1]
        p_fused = torch.cat([p_global, p_vert, p_horiz], dim=1)

        logits = self.fusion(p_fused).squeeze(-1).squeeze(-1)  # [B, E]
        return self._process_logits(logits, self.training, top_k=top_k)

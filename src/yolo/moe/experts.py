"""Efficient Depthwise-Separable Convolutional Experts for YOLO26-Master MoE.

Extracted and refined from YOLO-Master for DinoDental.
Provides:
- InvertedResidualExpert: Lightweight DWConv block using GroupNorm for batch-size-invariant stability.
- EfficientExpertGroup: Collection of diverse receptive field experts (3x3, 5x5, 7x7, dilated).
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


class InvertedResidualExpert(nn.Module):
    """Single expert powered by Depthwise Separable Convolution.

    Uses GroupNorm instead of BatchNorm so running statistics do not corrupt
    when an expert receives small batch partitions or single-sample assignments (N=1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        expansion: float = 2.0,
    ):
        super().__init__()
        mid_channels = int(in_channels * expansion)
        padding = (kernel_size // 2) * dilation

        num_groups_in = min(8, in_channels) if in_channels % 8 == 0 else 1
        num_groups_mid = min(8, mid_channels) if mid_channels % 8 == 0 else 1

        self.block = nn.Sequential(
            # 1x1 expansion
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.GroupNorm(num_groups_mid, mid_channels),
            nn.SiLU(inplace=False),
            # Depthwise conv with diverse kernel / dilation
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=mid_channels,
                bias=False,
            ),
            nn.GroupNorm(num_groups_mid, mid_channels),
            nn.SiLU(inplace=False),
            # 1x1 projection
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.GroupNorm(num_groups_in, out_channels),
        )

        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.shortcut(x)


class EfficientExpertGroup(nn.Module):
    """Group of E experts with complementary receptive fields.

    Default configuration for 4 experts:
    - Expert 0: kernel 3x3 (anterior tooth fine margins & fissures)
    - Expert 1: kernel 5x5 (premolar occlusal patterns & restorations)
    - Expert 2: kernel 7x7 (large molar anatomy & arch curvature)
    - Expert 3: kernel 5x5, dilation 2 (distal wisdom teeth & retromolar context)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_experts: int = 4,
        expansion: float = 2.0,
    ):
        super().__init__()
        self.num_experts = int(num_experts)

        kernel_configs = [
            (3, 1),  # k=3, d=1
            (5, 1),  # k=5, d=1
            (7, 1),  # k=7, d=1
            (5, 2),  # k=5, d=2 (dilated)
        ]

        self.experts = nn.ModuleList()
        for i in range(self.num_experts):
            k, d = kernel_configs[i % len(kernel_configs)]
            self.experts.append(
                InvertedResidualExpert(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=k,
                    dilation=d,
                    expansion=expansion,
                )
            )

    def forward_expert(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Evaluate a single expert by index."""
        return self.experts[expert_idx](x)

    def forward_all(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Evaluate all experts (used during dense forward or training graph creation)."""
        return [expert(x) for expert in self.experts]

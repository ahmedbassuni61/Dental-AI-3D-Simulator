"""Mixture-of-LoRA (MoLoRA) Adapter System for Multi-View Clinical Dental Transfer.

Provides:
- MoLoRAConv2d: Convolutional adapter with 3 view specialists (Upper, Lower, Front)
- MoLoRALinear: Fully-connected adapter
- inject_molora_to_yolo: In-place injection that freezes base YOLO26 and adds view experts
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoLoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    num_experts: int = 3
    top_k: int = 2
    domain_experts: Optional[Dict[str, List[int]]] = None


class MoLoRAConv2d(nn.Module):
    """Convolutional layer augmented with Mixture-of-LoRA (MoLoRA) experts.

    Base conv is frozen; zero-initialized LoRA B ensures mathematical identity at Step 0.
    """

    def __init__(
        self,
        base_conv: nn.Conv2d,
        num_experts: int = 3,
        top_k: int = 2,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base_conv = base_conv
        self.base_conv.weight.requires_grad = False
        if self.base_conv.bias is not None:
            self.base_conv.bias.requires_grad = False

        self.num_experts = int(num_experts)
        self.top_k = min(int(top_k), self.num_experts)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)

        in_c = base_conv.in_channels
        out_c = base_conv.out_channels
        k = base_conv.kernel_size
        stride = base_conv.stride
        padding = base_conv.padding
        dilation = base_conv.dilation
        groups = base_conv.groups

        # Multi-expert low-rank conv branches
        # LoRA A is 1x1 down-projection, LoRA B is KxK spatial convolution
        self.lora_A = nn.ModuleList([
            nn.Conv2d(in_c, r, kernel_size=1, bias=False) for _ in range(self.num_experts)
        ])
        self.lora_B = nn.ModuleList([
            nn.Conv2d(
                r,
                out_c,
                kernel_size=k,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            )
            for _ in range(self.num_experts)
        ])

        # Lightweight spatial-aware routing network
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_c, self.num_experts, bias=False),
        )
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        # Kaiming uniform for A, zero init for B (exact identity at Step 0)
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_A[i].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[i].weight)
        nn.init.normal_(self.router[2].weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_conv(x)
        B, C, H, W = x.shape

        # Router computes view gating in parameter dtype
        router_weight = self.router[2].weight
        logits = self.router(x.to(router_weight.dtype))  # [B, E]
        probs = F.softmax(logits, dim=-1)

        # Top-K selection
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        lora_out = torch.zeros_like(base_out)
        x_d = self.dropout(x)

        for k in range(self.top_k):
            k_val = topk_vals[:, k].view(B, 1, 1, 1).to(dtype=x.dtype)
            k_idx = topk_idx[:, k]

            for e in range(self.num_experts):
                b_mask = (k_idx == e).to(dtype=x.dtype).view(B, 1, 1, 1)
                if b_mask.any():
                    delta = self.lora_B[e](self.lora_A[e](x_d)) * self.scaling
                    lora_out = lora_out + b_mask * k_val * delta.to(dtype=x.dtype)

        return base_out + lora_out


class MoLoRALinear(nn.Module):
    """Linear layer augmented with Mixture-of-LoRA (MoLoRA) experts."""

    def __init__(
        self,
        base_layer: nn.Linear,
        config: MoLoRAConfig,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.r = config.r
        self.scaling = config.lora_alpha / config.r
        self.num_experts = config.num_experts
        self.top_k = min(config.top_k, self.num_experts)

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # Freeze base layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        self.lora_A = nn.ParameterList([
            nn.Parameter(torch.empty(self.r, in_features)) for _ in range(self.num_experts)
        ])
        self.lora_B = nn.ParameterList([
            nn.Parameter(torch.empty(out_features, self.r)) for _ in range(self.num_experts)
        ])

        self.router = nn.Linear(in_features, self.num_experts, bias=False)
        self.dropout = nn.Dropout(p=config.lora_dropout) if config.lora_dropout > 0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_A[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[i])
        nn.init.normal_(self.router.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        logits = self.router(x)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1)

        lora_out = torch.zeros_like(base_out)
        x_dropped = self.dropout(x)

        for k in range(self.top_k):
            idx = topk_idx[..., k]
            w = weights[..., k : k + 1]
            for e_idx in range(self.num_experts):
                b_mask = (idx == e_idx).float().unsqueeze(-1)
                if b_mask.any():
                    delta = (x_dropped @ self.lora_A[e_idx].T) @ self.lora_B[e_idx].T
                    lora_out = lora_out + b_mask * w * delta * self.scaling

        return base_out + lora_out


def inject_molora_to_yolo(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    num_experts: int = 3,
    top_k: int = 2,
    target_layers: Sequence[int] = (4, 6, 8),
) -> int:
    """Inject MoLoRAConv2d into the bottleneck layers of target backbone blocks.

    Freezes all base parameters and leaves only LoRA experts + routers trainable.
    """
    # 1. Freeze entire base model
    for param in model.parameters():
        param.requires_grad = False

    injected = 0
    # 2. Walk target layers and wrap bottleneck convs
    detection_model = getattr(model, "model", model)
    submodules = getattr(detection_model, "model", detection_model)

    for layer_idx in target_layers:
        if layer_idx < len(submodules):
            block = submodules[layer_idx]
            # Standard C3k2 block has bottleneck list in .m
            bottlenecks = getattr(block, "m", [])
            for b_idx, btn in enumerate(bottlenecks):
                for conv_name in ["cv1", "cv2"]:
                    if hasattr(btn, conv_name):
                        conv_mod = getattr(btn, conv_name)
                        if hasattr(conv_mod, "conv") and isinstance(conv_mod.conv, nn.Conv2d):
                            orig_conv = conv_mod.conv
                            wrapped = MoLoRAConv2d(
                                orig_conv,
                                num_experts=num_experts,
                                top_k=top_k,
                                r=r,
                                alpha=alpha,
                            )
                            conv_mod.conv = wrapped
                            injected += 1

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (trainable_params / total_params) * 100.0

    print("=" * 75)
    print(f"[+] MoLoRA Injection Complete: Wrapped {injected} Conv2d layers across layers {target_layers}")
    print(f"    - Total Parameters:     {total_params:,}")
    print(f"    - Trainable Parameters: {trainable_params:,} ({pct:.2f}% of total)")
    print(f"    - Frozen Parameters:    {total_params - trainable_params:,}")
    print(f"    - Num Experts:          {num_experts} (Upper=0, Lower=1, Front=2)")
    print(f"    - Active Top-K:         {top_k}")
    print("=" * 75)
    return injected

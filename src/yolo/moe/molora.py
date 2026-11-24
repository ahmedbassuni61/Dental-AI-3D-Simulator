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

    def expand_experts(self, target_experts: int, top_k: Optional[int] = None):
        """Expand number of experts from current self.num_experts to target_experts.

        Warm-starts existing experts, appends new LoRA branches with zero-initialized B,
        and expands router projection matrix.
        """
        if target_experts <= self.num_experts:
            if top_k is not None:
                self.top_k = min(int(top_k), self.num_experts)
            return

        old_experts = self.num_experts
        additional = target_experts - old_experts

        in_c = self.base_conv.in_channels
        out_c = self.base_conv.out_channels
        k = self.base_conv.kernel_size
        stride = self.base_conv.stride
        padding = self.base_conv.padding
        dilation = self.base_conv.dilation
        groups = self.base_conv.groups
        device = self.lora_A[0].weight.device
        dtype = self.lora_A[0].weight.dtype

        for _ in range(additional):
            new_A = nn.Conv2d(in_c, self.r, kernel_size=1, bias=False).to(device=device, dtype=dtype)
            nn.init.kaiming_uniform_(new_A.weight, a=math.sqrt(5))
            self.lora_A.append(new_A)

            new_B = nn.Conv2d(
                self.r,
                out_c,
                kernel_size=k,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ).to(device=device, dtype=dtype)
            nn.init.zeros_(new_B.weight)
            self.lora_B.append(new_B)

        old_router_linear = self.router[2]
        new_router_linear = nn.Linear(in_c, target_experts, bias=False).to(
            device=device, dtype=old_router_linear.weight.dtype
        )
        with torch.no_grad():
            new_router_linear.weight[:old_experts, :].copy_(old_router_linear.weight)
            nn.init.normal_(new_router_linear.weight[old_experts:, :], std=0.02)

        self.router[2] = new_router_linear
        self.num_experts = target_experts
        if top_k is not None:
            self.top_k = min(int(top_k), self.num_experts)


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


def is_molora_layer(mod: nn.Module) -> bool:
    """Identify if a PyTorch module is a MoLoRA adapter layer (duck typing)."""
    return hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "router")


def expand_molora_conv_layer(module: nn.Module, target_experts: int = 5, top_k: int = 2):
    """Surgically expand a single MoLoRA layer to target_experts."""
    old_experts = getattr(module, "num_experts", len(module.lora_A))
    if target_experts <= old_experts:
        module.top_k = min(int(top_k), old_experts)
        return

    additional = target_experts - old_experts
    base_conv = getattr(module, "base_conv", None)
    if base_conv is None:
        return

    in_c = base_conv.in_channels
    out_c = base_conv.out_channels
    k = base_conv.kernel_size
    stride = base_conv.stride
    padding = base_conv.padding
    dilation = base_conv.dilation
    groups = base_conv.groups
    r = getattr(module, "r", 16)
    device = module.lora_A[0].weight.device
    dtype = module.lora_A[0].weight.dtype

    for _ in range(additional):
        new_A = nn.Conv2d(in_c, r, kernel_size=1, bias=False).to(device=device, dtype=dtype)
        nn.init.kaiming_uniform_(new_A.weight, a=math.sqrt(5))
        module.lora_A.append(new_A)

        new_B = nn.Conv2d(
            r,
            out_c,
            kernel_size=k,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        ).to(device=device, dtype=dtype)
        nn.init.zeros_(new_B.weight)
        module.lora_B.append(new_B)

    # Router expansion
    router = module.router
    old_linear = router[2]
    new_linear = nn.Linear(in_c, target_experts, bias=False).to(device=device, dtype=old_linear.weight.dtype)
    with torch.no_grad():
        new_linear.weight[:old_experts, :].copy_(old_linear.weight)
        nn.init.normal_(new_linear.weight[old_experts:, :], std=0.02)

    router[2] = new_linear
    module.num_experts = target_experts
    module.top_k = min(int(top_k), target_experts)


def expand_molora_model(
    model: nn.Module,
    target_experts: int = 5,
    top_k: int = 2,
) -> int:
    """Perform warm-start surgery to expand all MoLoRA layers to target_experts.

    Preserves weights of existing experts (0..old-1), appends new LoRA experts with
    zero-initialized B matrices, and expands router projection weights.
    """
    expanded_count = 0
    for module in model.modules():
        if is_molora_layer(module):
            expand_molora_conv_layer(module, target_experts=target_experts, top_k=top_k)
            expanded_count += 1

    print("=" * 75)
    print(f"[+] MoLoRA Warm-Start Surgery Complete: Expanded {expanded_count} layers to {target_experts} experts")
    print(f"    - Active Top-K:         {top_k}")
    print(f"    - Expert 0:             Maxillary (Upper) Arch")
    print(f"    - Expert 1:             Mandibular (Lower) Arch")
    print(f"    - Expert 2:             Frontal Smile")
    print(f"    - Expert 3:             Right Buccal (Warm-started)")
    print(f"    - Expert 4:             Left Buccal (Warm-started)")
    print("=" * 75)
    return expanded_count

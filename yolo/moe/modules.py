"""Core Mixture-of-Experts Modules for YOLO26-Master.

Extracted and refined from YOLO-Master for DinoDental.
Provides:
- ES_MOE: Efficient Sparse MoE block with phased routing.
- A2C2fMoE: MoE-enhanced C2f/C3k2 block for seamless YOLO26 backbone integration.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .experts import EfficientExpertGroup
from .routers import DentalSpatialRouter, UltraEfficientRouter


class ES_MOE(nn.Module):
    """Efficient Sparse Mixture-of-Experts (ES-MoE) Block.

    Combines:
    - Dynamic Routing Network (UltraEfficientRouter or DentalSpatialRouter)
    - Receptive-field diverse DWConv experts (EfficientExpertGroup)
    - Phased soft/hard routing execution
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_experts: int = 4,
        top_k: int = 2,
        router_type: str = "dental",  # "dental" or "ultra"
        expansion: float = 2.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = int(num_experts)
        self.top_k = min(int(top_k), self.num_experts)

        # 1. Router
        if router_type == "dental":
            self.router = DentalSpatialRouter(
                in_channels=in_channels,
                num_experts=self.num_experts,
                top_k=self.top_k,
            )
        else:
            self.router = UltraEfficientRouter(
                in_channels=in_channels,
                num_experts=self.num_experts,
                top_k=self.top_k,
            )

        # 2. Expert Group
        self.expert_group = EfficientExpertGroup(
            in_channels=in_channels,
            out_channels=out_channels,
            num_experts=self.num_experts,
            expansion=expansion,
        )

        # 3. Normalization layer for aggregation stability
        num_groups = min(8, out_channels) if out_channels % 8 == 0 else 1
        self.norm = nn.GroupNorm(num_groups, out_channels)

        # Cache for loss calculation during training
        self.last_routing_info: dict = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Route
        topk_vals, topk_indices, usage, importance, z_loss = self.router(x)

        if self.training:
            self.last_routing_info = {
                "usage": usage,
                "importance": importance,
                "z_loss": z_loss,
            }

        # Weighted aggregation across Top-K active experts
        out = torch.zeros(B, self.out_channels, H, W, device=x.device, dtype=x.dtype)

        if self.training:
            # During training: soft Top-K gradient flow with strict dtype consistency
            all_expert_outputs = self.expert_group.forward_all(x)
            for k in range(self.top_k):
                k_idx = topk_indices[:, k]  # [B]
                k_val = topk_vals[:, k].view(B, 1, 1, 1).to(dtype=x.dtype)

                for e in range(self.num_experts):
                    b_mask = (k_idx == e).to(dtype=x.dtype).view(B, 1, 1, 1)
                    if b_mask.any():
                        out = out + b_mask * k_val * all_expert_outputs[e].to(dtype=x.dtype)
        else:
            # During inference: evaluate ONLY the selected top-K experts per sample
            for b in range(B):
                x_b = x[b : b + 1]
                for k in range(self.top_k):
                    e_idx = int(topk_indices[b, k].item())
                    e_val = float(topk_vals[b, k].item())
                    y_eb = self.expert_group.forward_expert(e_idx, x_b)
                    out[b : b + 1] = out[b : b + 1] + e_val * y_eb.to(dtype=x.dtype)

        return self.norm(out).to(dtype=x.dtype)


class A2C2fMoE(nn.Module):
    """Area-Attention / C2f block with Mixture-of-Experts Feed-Forward Network.

    Drop-in replacement for standard Ultralytics C3k2/C2f blocks in the YOLO26 backbone.
    Compatible with both standard YOLO and YOLO-Master YAML signatures.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        a2: bool = True,
        area: int = 1,
        residual: bool = False,
        mlp_ratio: float = 2.0,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
        num_experts: int = 4,
        top_k: int = 2,
        router_type: str = "dental",
        **kwargs,
    ):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1, bias=False)
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(2 * self.c)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=False)

        # MoE blocks replacing traditional bottlenecks
        self.m = nn.ModuleList(
            ES_MOE(
                in_channels=self.c,
                out_channels=self.c,
                num_experts=int(num_experts),
                top_k=int(top_k),
                router_type=router_type,
            )
            for _ in range(n)
        )
        self.shortcut = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.act(self.bn1(self.cv1(x))).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        out = self.act(self.bn2(self.cv2(torch.cat(y, 1)))).to(dtype=x.dtype)
        return (x + out if self.shortcut else out).to(dtype=x.dtype)


def register_moe_modules():
    """Register and patch Ultralytics parse_model to support A2C2fMoE natively."""
    import copy
    import ultralytics.nn.tasks as ut
    import ultralytics.nn.modules as um

    setattr(ut, "A2C2fMoE", A2C2fMoE)
    setattr(um, "A2C2fMoE", A2C2fMoE)
    setattr(ut, "ES_MOE", ES_MOE)
    setattr(um, "ES_MOE", ES_MOE)

    if getattr(ut, "_moe_patched", False):
        return

    orig_parse = ut.parse_model

    def moe_parse_model(d, ch, verbose=True):
        d_copy = copy.deepcopy(d)
        replaced = []
        for section in ["backbone", "head"]:
            if section in d_copy:
                for idx, item in enumerate(d_copy[section]):
                    if item[2] == "A2C2fMoE":
                        num_exp = item[3][-2] if len(item[3]) >= 10 else 4
                        tk = item[3][-1] if len(item[3]) >= 10 else 2
                        item[2] = "A2C2f"
                        item[3] = item[3][:8]
                        replaced.append((section, idx, num_exp, tk))

        model, save = orig_parse(d_copy, ch, verbose=verbose)

        for section, idx, num_exp, tk in replaced:
            layer_idx = idx if section == "backbone" else idx + len(d["backbone"])
            old_m = model[layer_idx]
            c1 = old_m.cv1.conv.in_channels
            c2 = old_m.cv2.conv.out_channels
            new_m = A2C2fMoE(c1=c1, c2=c2, num_experts=num_exp, top_k=tk)
            new_m.i = old_m.i
            new_m.f = old_m.f
            new_m.type = "dinodental.models.moe.A2C2fMoE"
            new_m.np = sum(x.numel() for x in new_m.parameters())
            model[layer_idx] = new_m

        return model, save

    ut.parse_model = moe_parse_model
    ut._moe_patched = True
    print("[MoE] Successfully registered A2C2fMoE and patched Ultralytics parse_model.")

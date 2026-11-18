"""Mixture-of-LoRA (MoLoRA) Adapter Layer for Parameter-Efficient Dental Transfer.

Extracted and refined from YOLO-Master for DinoDental.
Enables fine-tuning view-specific or institution-specific experts while keeping base
YOLO26 weights frozen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoLoRAConfig:
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    num_experts: int = 4
    top_k: int = 2
    domain_experts: Optional[Dict[str, List[int]]] = None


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
        self.lora_alpha = config.lora_alpha
        self.scaling = self.lora_alpha / self.r
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.domain_experts = config.domain_experts

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # Freeze base layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # Multi-expert low-rank matrices
        self.lora_A = nn.ParameterList([
            nn.Parameter(torch.empty(self.r, in_features))
            for _ in range(self.num_experts)
        ])
        self.lora_B = nn.ParameterList([
            nn.Parameter(torch.empty(out_features, self.r))
            for _ in range(self.num_experts)
        ])

        # Lightweight linear router
        self.router = nn.Linear(in_features, self.num_experts, bias=False)
        self.dropout = nn.Dropout(p=config.lora_dropout) if config.lora_dropout > 0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        # Kaiming uniform for A, zero init for B (standard LoRA identity at init)
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_A[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[i])
        nn.init.normal_(self.router.weight, std=0.02)

    def forward(self, x: torch.Tensor, domain: Optional[str] = None) -> torch.Tensor:
        # Base forward
        base_out = self.base_layer(x)

        # Route
        if domain is not None and self.domain_experts and domain in self.domain_experts:
            # Domain-isolated hard routing
            active_experts = self.domain_experts[domain]
            logits = self.router(x)
            mask = torch.full_like(logits, float("-inf"))
            mask[..., active_experts] = logits[..., active_experts]
            weights = F.softmax(mask, dim=-1)
        else:
            logits = self.router(x)
            topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
            weights = F.softmax(topk_vals, dim=-1)

        # Apply active LoRA experts
        lora_out = torch.zeros_like(base_out)
        x_dropped = self.dropout(x)

        if domain is not None and self.domain_experts and domain in self.domain_experts:
            for e_idx in self.domain_experts[domain]:
                w = weights[..., e_idx : e_idx + 1]
                delta = (x_dropped @ self.lora_A[e_idx].T) @ self.lora_B[e_idx].T
                lora_out = lora_out + w * delta * self.scaling
        else:
            for k in range(self.top_k):
                idx = topk_idx[..., k]
                w = weights[..., k : k + 1]
                for e_idx in range(self.num_experts):
                    b_mask = (idx == e_idx).float().unsqueeze(-1)
                    if b_mask.any():
                        delta = (x_dropped @ self.lora_A[e_idx].T) @ self.lora_B[e_idx].T
                        lora_out = lora_out + b_mask * w * delta * self.scaling

        return base_out + lora_out

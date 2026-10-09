"""
DINOv3 + UETrack Architecture for Dental Pathology Instance Segmentation.
Integrates:
1. Meta DINOv3 Foundation Model (ViT-Small / Base)
2. Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning
3. Token-Pooling Mixture-of-Experts (TP-MoE) for dental domain specialization
4. ConvSwiGLU Local Refinement Multi-Scale Rescaling Neck
"""

import os
import sys
import math
import re
from typing import Optional, Dict, Tuple, List
from collections import defaultdict
import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

# Backward compatibility for PyTorch < 2.4
import torch.amp
import torch.cuda.amp

_orig_fwd = getattr(torch.cuda.amp, 'custom_fwd', None)
_orig_bwd = getattr(torch.cuda.amp, 'custom_bwd', None)

def _compat_custom_fwd(fwd=None, **kwargs):
    kwargs.pop('device_type', None)
    if _orig_fwd is None:
        return (lambda f: f) if fwd is None else fwd
    if fwd is None:
        return functools.partial(_orig_fwd, **kwargs)
    return _orig_fwd(fwd, **kwargs)

def _compat_custom_bwd(bwd=None, **kwargs):
    kwargs.pop('device_type', None)
    if _orig_bwd is None:
        return (lambda f: f) if bwd is None else bwd
    if bwd is None:
        return functools.partial(_orig_bwd)
    return _orig_bwd(bwd)

torch.cuda.amp.custom_fwd = _compat_custom_fwd
torch.cuda.amp.custom_bwd = _compat_custom_bwd
torch.amp.custom_fwd = _compat_custom_fwd
torch.amp.custom_bwd = _compat_custom_bwd

try:
    from mmengine.model import BaseModule
    from mmdet.registry import MODELS
except ImportError:
    class BaseModule(nn.Module):
        def __init__(self, init_cfg=None):
            super().__init__()
            self.init_cfg = init_cfg
    class _DummyRegistry:
        def register_module(self):
            return lambda cls: cls
        def get(self, name):
            return None
        def __contains__(self, name):
            return False
    MODELS = _DummyRegistry()

# Import UETrack layers
from .uetrack_layers import (
    Norm2d,
    SwiGLU,
    ConvSwiGLU,
    BatchedSwiGLUExpert,
    TokenPoolingMoE,
    LocalConvRefine,
)


# -------------------------
#  LoRA Module
# -------------------------
class LoRALinear(nn.Linear):
    """
    Drop-in replacement for nn.Linear with LoRA adapters:
    W = W0 + (alpha / r) * (B @ A)
    """
    def __init__(self, in_features, out_features, bias=True, r=8, alpha=16, dropout=0.0):
        super().__init__(in_features, out_features, bias=bias)
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.lora_dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        if self.r > 0:
            self.lora_A = nn.Parameter(torch.zeros(self.r, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, self.r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = super().forward(x)
        if self.r > 0:
            x_d = self.lora_dropout(x)
            lora_out = F.linear(F.linear(x_d, self.lora_A), self.lora_B)
            res = res + lora_out * self.scaling
        return res


def inject_lora_by_name(model: nn.Module, target_keywords: List[str], r=8, alpha=16, dropout=0.0) -> int:
    """Replaces nn.Linear layers matching target_keywords with LoRALinear."""
    if not target_keywords:
        return 0

    replaced = 0
    stack = [("", model)]
    visited = set()

    while stack:
        prefix, parent = stack.pop()
        p_id = id(parent)
        if p_id in visited:
            continue
        visited.add(p_id)

        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                if any(kw in full_name for kw in target_keywords):
                    in_f, out_f = child.in_features, child.out_features
                    has_bias = child.bias is not None

                    lora_layer = LoRALinear(
                        in_f, out_f, bias=has_bias, r=r, alpha=alpha, dropout=dropout
                    )
                    lora_layer.to(device=child.weight.device, dtype=child.weight.dtype)
                    lora_layer.weight.data.copy_(child.weight.data)
                    if has_bias:
                        lora_layer.bias.data.copy_(child.bias.data)

                    setattr(parent, name, lora_layer)
                    replaced += 1
                    continue

            stack.append((full_name, child))

    return replaced


def mark_only_lora_trainable(model: nn.Module):
    """Freezes all parameters except LoRA parameters."""
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            p.requires_grad = True
        else:
            p.requires_grad = False


# -------------------------
#  DINOv3 + UETrack Backbone
# -------------------------
@MODELS.register_module()
class DINOv3UETrackBackbone(BaseModule):
    """
    DINOv3 Foundation Backbone with UETrack Architectural Enhancements:
    1. Low-Rank Adaptation (LoRA) on attention and MLP projections
    2. Token-Pooling Mixture of Experts (TP-MoE) on deep semantic tokens
    3. ConvSwiGLU & LocalConvRefine Rescaling Neck for small tooth lesions (AP_small recovery)
    """
    def __init__(
        self,
        *,
        repo_or_dir: Optional[str] = None,
        model_name: str = "dinov3_vits16",
        out_indices: Tuple[int, ...] = (3, 6, 9, 11),
        patch_size: int = 16,
        frozen: bool = True,
        fp16: bool = False,
        fpn: bool = True,
        pretrained: Optional[str] = None,
        lora: Optional[Dict] = None,
        num_experts: int = 4,
        use_tp_moe: bool = True,
        tp_moe_indices: Tuple[int, ...] = (3,),  # Apply TP-MoE to 4th output (Layer 11)
        use_convswiglu: bool = True,
        mock_vit: Optional[nn.Module] = None,
        init_cfg=None,
    ):
        if init_cfg is None and pretrained:
            init_cfg = dict(type="Pretrained", checkpoint=pretrained)
        super().__init__(init_cfg=init_cfg)

        self.model_name = model_name
        self.pretrained = pretrained
        self.out_indices = tuple(out_indices)
        self.frozen = frozen
        self.fp16 = fp16
        self.fpn = fpn
        self.lora_cfg = lora
        self.num_experts = num_experts
        self.use_tp_moe = use_tp_moe
        self.tp_moe_indices = tuple(tp_moe_indices)
        self.use_convswiglu = use_convswiglu
        self._lora_injected = False

        # Load DINOv3 foundation model
        if mock_vit is not None:
            self.vit = mock_vit
            self.embed_dim = getattr(self.vit, "embed_dim", 384)
        else:
            dinov3_default = os.environ.get("DINOV3_PATH", "/kaggle/working/dinov3")
            self.repo_or_dir = repo_or_dir or dinov3_default
            if os.path.exists(self.repo_or_dir) and self.repo_or_dir not in sys.path:
                sys.path.append(self.repo_or_dir)

            self.vit = torch.hub.load(
                self.repo_or_dir,
                model_name,
                source="local",
                weights=pretrained
            )
            self.embed_dim = getattr(self.vit, "embed_dim", 384)

        self.out_channels = [self.embed_dim] * len(self.out_indices)

        # -----------------------------------------------------------------
        # 1. TP-MoE Dental Subspace Adapters (from UETrack)
        # -----------------------------------------------------------------
        if self.use_tp_moe:
            self.tp_moe_adapters = nn.ModuleDict()
            for idx in self.tp_moe_indices:
                self.tp_moe_adapters[str(idx)] = TokenPoolingMoE(
                    dim=self.embed_dim,
                    num_experts=self.num_experts,
                    mlp_ratio=4.0,
                    drop=0.0,
                    init_values=1e-4,
                )

        # -----------------------------------------------------------------
        # 2. ConvSwiGLU Multi-Scale Rescaling Neck (from UETrack / Fast-iTPN)
        # -----------------------------------------------------------------
        rescales = [4, 2, 1, 0.5]
        if self.fpn:
            self.rescale_ops = nn.ModuleList()
            for rscale in rescales:
                if rscale == 4:
                    # Stride 4 (P2): 2x ConvTranspose2d with ConvSwiGLU local refinement
                    if self.use_convswiglu:
                        op = nn.Sequential(
                            nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2, bias=False),
                            LocalConvRefine(self.embed_dim),
                            nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2, bias=False),
                            LocalConvRefine(self.embed_dim),
                        )
                    else:
                        op = nn.Sequential(
                            nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2, bias=False),
                            Norm2d(self.embed_dim),
                            nn.GELU(),
                            nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2),
                        )
                elif rscale == 2:
                    # Stride 8 (P3): 1x ConvTranspose2d with ConvSwiGLU local refinement
                    if self.use_convswiglu:
                        op = nn.Sequential(
                            nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2, bias=False),
                            LocalConvRefine(self.embed_dim),
                        )
                    else:
                        op = nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2)
                elif rscale == 1:
                    # Stride 16 (P4): Native ViT token resolution
                    if self.use_convswiglu:
                        op = LocalConvRefine(self.embed_dim)
                    else:
                        op = nn.Identity()
                elif rscale == 0.5:
                    # Stride 32 (P5): Max pooling with ConvSwiGLU refinement
                    if self.use_convswiglu:
                        op = nn.Sequential(
                            nn.MaxPool2d(kernel_size=2, stride=2),
                            LocalConvRefine(self.embed_dim),
                        )
                    else:
                        op = nn.MaxPool2d(kernel_size=2, stride=2)
                else:
                    raise KeyError(f"Invalid rescale factor: {rscale}")

                self.rescale_ops.append(op)

        # Inject LoRA into DINOv3 backbone
        self._inject_lora_if_needed()
        self._apply_freeze_policy()
        if self.lora_cfg:
            mark_only_lora_trainable(self.vit)

    def _apply_freeze_policy(self):
        if self.frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        else:
            for name, p in self.vit.named_parameters():
                if "pos_embed" in name or "patch_embed" in name:
                    p.requires_grad_(False)

    def _inject_lora_if_needed(self):
        if self._lora_injected or not self.lora_cfg:
            return

        r = int(self.lora_cfg.get("r", 8))
        alpha = int(self.lora_cfg.get("alpha", 16))
        dropout = float(self.lora_cfg.get("dropout", 0.0))
        target_keywords = self.lora_cfg.get("target_keywords", ["qkv", "proj", "fc1", "fc2"])

        replaced = inject_lora_by_name(
            self.vit,
            target_keywords=target_keywords,
            r=r,
            alpha=alpha,
            dropout=dropout,
        )
        self._lora_injected = True
        print(f"[DINOv3-UETrack][LoRA] Replaced {replaced} Linear layers "
              f"(r={r}, alpha={alpha}, dropout={dropout})")

    def init_weights(self):
        """Initializes TP-MoE, ConvSwiGLU, and rescaling neck parameters."""
        self._apply_freeze_policy()
        if self.lora_cfg:
            mark_only_lora_trainable(self.vit)

        if self.fpn:
            for m in self.rescale_ops.modules():
                if isinstance(m, nn.ConvTranspose2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        with autocast(enabled=self.fp16, dtype=torch.float16):
            feats = self.vit.get_intermediate_layers(
                x,
                n=self.out_indices,
                reshape=True,
                norm=True,
                return_class_token=False,
            )

        feats = [f.float() for f in feats]

        # Apply TP-MoE Dental Subspace Specialization to selected levels
        if self.use_tp_moe:
            refined_feats = []
            for i, f in enumerate(feats):
                if str(i) in self.tp_moe_adapters:
                    refined = self.tp_moe_adapters[str(i)](f)
                    refined_feats.append(refined)
                else:
                    refined_feats.append(f)
            feats = refined_feats

        # Apply ConvSwiGLU Multi-Scale Rescaling Neck
        if self.fpn:
            return tuple(op(f) for op, f in zip(self.rescale_ops, feats))
        return tuple(feats)

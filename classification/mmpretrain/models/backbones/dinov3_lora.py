import os
import sys
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
import functools
import torch.amp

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

# Backward compatibility for torch._dynamo.config in PyTorch < 2.4
if hasattr(torch, '_dynamo') and hasattr(torch._dynamo, 'config'):
    try:
        _dynamo_cfg = torch._dynamo.config
        _dynamo_cls = type(_dynamo_cfg)
        _orig_dynamo_setattr = _dynamo_cls.__setattr__

        def _safe_dynamo_setattr(self, name, value):
            try:
                _orig_dynamo_setattr(self, name, value)
            except AttributeError:
                self.__dict__[name] = value

        _dynamo_cls.__setattr__ = _safe_dynamo_setattr
        setattr(_dynamo_cfg, 'accumulated_cache_size_limit', 1024)
        setattr(_dynamo_cfg, 'automatic_dynamic_shapes', False)
    except Exception:
        pass



from mmengine.runner.checkpoint import _load_checkpoint
from mmpretrain.registry import MODELS

# 如果你项目里有 BaseBackbone，就用它；没有的话可改成 mmengine.model.BaseModule
from .base_backbone import BaseBackbone

DINOV3_PATH = os.environ.get("DINOV3_PATH", "/data/tangkun/project/dinov3/")


# -------------------------
# Utils
# -------------------------
class Norm2d(nn.Module):
    """LayerNorm on a (N, C, H, W) tensor."""
    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2).contiguous()


# -------------------------
# LoRA
# -------------------------
class LoRALinear(nn.Linear):
    """
    Drop-in replacement for nn.Linear:
    - keeps parameter names: weight / bias
    - adds lora_A / lora_B
    """
    def __init__(self, in_features, out_features, bias=True,
                 r=8, alpha=16, dropout=0.0):
        super().__init__(in_features, out_features, bias=bias)

        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.lora_dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        if self.r > 0:
            self.lora_A = nn.Parameter(torch.empty(self.r, in_features))
            self.lora_B = nn.Parameter(torch.empty(out_features, self.r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.lora_A = None
            self.lora_B = None

    @torch.no_grad()
    def load_from_linear(self, linear: nn.Linear):
        self.weight.copy_(linear.weight)
        if self.bias is not None and linear.bias is not None:
            self.bias.copy_(linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self.r > 0:
            x_d = self.lora_dropout(x)
            lora = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scaling
            y = y + lora
        return y


def inject_lora_by_name(model: nn.Module,
                        target_keywords=("qkv", "proj", "fc1", "fc2"),
                        r=8, alpha=16, dropout=0.0) -> int:
    """
    Non-recursive injection to avoid RecursionError.
    Replace nn.Linear whose full name contains any keyword in target_keywords.
    """
    if not target_keywords:
        return 0

    replaced = 0
    stack = [("", model)]
    visited = set()

    while stack:
        prefix, parent = stack.pop()
        pid = id(parent)
        if pid in visited:
            continue
        visited.add(pid)

        for child_name, child in list(parent._modules.items()):
            if child is None:
                continue

            full_name = f"{prefix}.{child_name}" if prefix else child_name

            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                if any(k in full_name for k in target_keywords):
                    new = LoRALinear(
                        child.in_features,
                        child.out_features,
                        bias=(child.bias is not None),
                        r=r, alpha=alpha, dropout=dropout,
                    )
                    new.load_from_linear(child)

                    # freeze base weight/bias
                    new.weight.requires_grad_(False)
                    if new.bias is not None:
                        new.bias.requires_grad_(False)

                    parent._modules[child_name] = new
                    replaced += 1
                    continue

            stack.append((full_name, child))

    return replaced


def mark_only_lora_trainable(model: nn.Module):
    """Ensure LoRA params trainable."""
    for m in model.modules():
        if isinstance(m, LoRALinear):
            if m.lora_A is not None:
                m.lora_A.requires_grad_(True)
            if m.lora_B is not None:
                m.lora_B.requires_grad_(True)


# -------------------------
# Classification Backbone
# -------------------------
@MODELS.register_module()
class DINOv3ClsBackboneLoRA(BaseBackbone):
    """
    DINOv3 ViT backbone for classification (MMPretrain).

    - use_cls_token=True: return cls tokens (tuple of [N,C]) for out_indices
    - use_cls_token=False: return patch feature maps (tuple of [N,C,H,W]) if reshape=True
    - LoRA injected in __init__ (MMEngine-friendly)
    """
    def __init__(self,
                 *,
                 repo_or_dir: str | None = None,
                 model_name: str = "dinov3_vitl16",
                 out_indices: Sequence[int] = (11,),
                 frozen: bool = True,
                 fp16: bool = False,
                 use_cls_token: bool = True,
                 pretrained: str | None = None,
                 # (可选) 兼容你之前的写法；分类通常不需要 FPN，但保留接口
                 use_fpn: bool = False,
                 rescale_factors: Sequence[float] | None = None,
                 # LoRA config
                 lora: dict | None = None):
        init_cfg = dict(type="Pretrained", checkpoint=pretrained) if pretrained else None
        super().__init__(init_cfg=init_cfg)

        self.repo_or_dir = repo_or_dir or DINOV3_PATH
        if self.repo_or_dir not in sys.path:
            sys.path.append(self.repo_or_dir)

        self.model_name = model_name
        self.pretrained = pretrained
        self.out_indices = tuple(out_indices)
        self.frozen = frozen
        self.fp16 = fp16
        self.use_cls_token = use_cls_token
        self.use_fpn = use_fpn
        self.lora_cfg = lora
        self._lora_injected = False

        # ✅ Load once via hub
        self.vit = torch.hub.load(self.repo_or_dir, model_name, source="local", weights=pretrained)

        self.embed_dim = getattr(self.vit, "embed_dim", None) or getattr(self.vit, "num_features", 1024)
        self.out_channels = [self.embed_dim] * len(self.out_indices)

        # optional FPN-like rescale (一般分类不需要)
        if self.use_fpn:
            factors = rescale_factors or [1 for _ in self.out_indices]
            assert len(factors) == len(self.out_indices), "rescale_factors must align with out_indices"
            self.ops = nn.ModuleList()
            for factor in factors:
                if factor == 1:
                    self.ops.append(nn.Identity())
                elif factor == 2:
                    self.ops.append(nn.ConvTranspose2d(self.embed_dim, self.embed_dim, 2, 2))
                elif factor == 4:
                    self.ops.append(nn.Sequential(
                        nn.ConvTranspose2d(self.embed_dim, self.embed_dim, 2, 2, bias=False),
                        Norm2d(self.embed_dim),
                        nn.GELU(),
                        nn.ConvTranspose2d(self.embed_dim, self.embed_dim, 2, 2),
                    ))
                elif factor == 0.5:
                    self.ops.append(nn.MaxPool2d(2, 2))
                else:
                    raise KeyError(f"Invalid rescale factor: {factor}")

        # 1) Inject LoRA in constructor
        self._inject_lora_if_needed()

        # 2) Apply freeze policy
        self._apply_freeze_policy()
        if self.lora_cfg:
            mark_only_lora_trainable(self.vit)

    def _apply_freeze_policy(self):
        if self.frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        else:
            # 你也可以选择默认冻 patch_embed/pos_embed 减少不稳定
            for name, p in self.vit.named_parameters():
                if "pos_embed" in name or "patch_embed" in name:
                    p.requires_grad_(False)

    def _inject_lora_if_needed(self):
        if self._lora_injected or (not self.lora_cfg):
            return

        r = int(self.lora_cfg.get("r", 8))
        alpha = int(self.lora_cfg.get("alpha", 16))
        dropout = float(self.lora_cfg.get("dropout", 0.0))
        target_keywords = self.lora_cfg.get("target_keywords", ["qkv", "proj", "fc1", "fc2"])

        replaced = inject_lora_by_name(
            self.vit,
            target_keywords=target_keywords,
            r=r, alpha=alpha, dropout=dropout,
        )
        self._lora_injected = True
        print(f"[DINOv3][ClsLoRA] injected: replaced {replaced} Linear layers "
              f"(r={r}, alpha={alpha}, dropout={dropout}, targets={target_keywords})")

    def init_weights(self):
        """
        IMPORTANT:
        - Do NOT add/replace parameters here (MMEngine asserts).
        - Do NOT load pretrained here; already loaded in __init__ via torch.hub.
        """
        with torch.no_grad():
            wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f"[DINOv3][Cls] hub-loaded weight abs-mean fingerprint: {wt_sum:.3f}")

        # safe: re-apply freeze + reopen LoRA
        self._apply_freeze_policy()
        if self.lora_cfg:
            mark_only_lora_trainable(self.vit)

        # init only optional FPN ops
        if self.use_fpn:
            for m in self.ops.modules():
                if isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, Norm2d):
                    nn.init.ones_(m.ln.weight)
                    nn.init.zeros_(m.ln.bias)
                elif isinstance(m, nn.ConvTranspose2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        """
        Return:
          - if use_cls_token and not use_fpn: tuple(cls_tokens), each [N, C]
          - else: tuple(feature_maps), each [N, C, H, W] (optionally rescaled)
        """
        with autocast(enabled=self.fp16, dtype=torch.float16):
            if self.use_cls_token and (not self.use_fpn):
                feats = self.vit.get_intermediate_layers(
                    x,
                    n=self.out_indices,
                    reshape=False,
                    norm=True,
                    return_class_token=True,
                )
            else:
                feats = self.vit.get_intermediate_layers(
                    x,
                    n=self.out_indices,
                    reshape=True,
                    norm=True,
                    return_class_token=False,
                )

        if self.use_cls_token and (not self.use_fpn):
            # each item: (patch_tokens, cls_token)
            cls_tokens = [f[1].float() for f in feats]
            return tuple(cls_tokens)

        feats = [f.float() for f in feats]  # [N,C,H,W]
        if self.use_fpn:
            feats = [op(f) for op, f in zip(self.ops, feats)]
        return tuple(feats)


__all__ = ["DINOv3ClsBackboneLoRA"]


if __name__ == "__main__":
    m = DINOv3ClsBackboneLoRA(
        model_name="dinov3_vitl16",
        pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
        out_indices=(11,),
        frozen=True,
        fp16=True,
        use_cls_token=True,
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=["qkv", "proj", "fc1", "fc2"],
        ),
    )
    m.init_weights()
    y = m(torch.randn(2, 3, 224, 224))
    print("num outputs:", len(y), "shape:", y[0].shape)  # (2, C)

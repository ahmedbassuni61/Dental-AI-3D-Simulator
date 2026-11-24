
import os
import sys
from typing import Optional, Dict
DINOV3_PATH = os.environ.get("DINOV3_PATH", "/data/tangkun/project/dinov3/dinov3/")
if os.path.exists(DINOV3_PATH) and DINOV3_PATH not in sys.path:
    sys.path.append(DINOV3_PATH)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

# Backward compatibility for PyTorch < 2.4 where custom_fwd lived in torch.cuda.amp
import functools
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



from mmengine.model import BaseModule
from mmdet.registry import MODELS


# -------------------------
#  Utils
# -------------------------
class Norm2d(nn.Module):
    """LayerNorm on a (N,C,H,W) tensor."""
    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=1e-6)

    def forward(self, x):
        x = self.ln(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2).contiguous()


# -------------------------
#  LoRA (MMEngine-friendly)
#  - LoRA injected in __init__ (no new params in init_weights)
#  - Keep pretrained keys intact: qkv.weight stays qkv.weight
# -------------------------
class LoRALinear(nn.Linear):
    """
    Drop-in replacement for nn.Linear:
    - keeps parameter names: weight / bias
    - adds lora_A / lora_B
    """
    def __init__(self, in_features, out_features, bias=True, r=8, alpha=16, dropout=0.0):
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
        """Copy pretrained weight/bias from an existing nn.Linear."""
        self.weight.copy_(linear.weight)
        if self.bias is not None and linear.bias is not None:
            self.bias.copy_(linear.bias)

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if self.r > 0:
            x_d = self.lora_dropout(x)
            lora = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scaling
            y = y + lora
        return y

import re
from collections import defaultdict, Counter
import torch.nn as nn

def lora_match_report(model: nn.Module,
                      target_keywords=("qkv", "proj", "fc1", "fc2"),
                      only_linear=True,
                      print_examples=30,
                      prefix="[LoRA pre]"):
    """统计注入前：关键词命中哪些 Linear，命中率/分布如何。"""
    total = 0
    matched = 0
    per_kw = Counter()
    per_block = defaultdict(Counter)
    examples = []

    block_re = re.compile(r"(blocks\.(\d+))\.")

    for name, m in model.named_modules():
        if only_linear and not isinstance(m, nn.Linear):
            continue
        total += 1

        hit_kws = [kw for kw in target_keywords if kw in name]
        if hit_kws:
            matched += 1
            for kw in hit_kws:
                per_kw[kw] += 1

            m1 = block_re.search(name)
            block_key = m1.group(1) if m1 else "NO_BLOCK"
            for kw in hit_kws:
                per_block[block_key][kw] += 1

            if len(examples) < print_examples:
                examples.append(name)

    rate = (matched / total * 100.0) if total else 0.0

    print("=" * 90)
    print(f"{prefix} Total Linear: {total}")
    print(f"{prefix} Matched Linear: {matched} | Match rate: {rate:.2f}%")
    print(f"{prefix} Matched by keyword: {dict(per_kw)}")
    print("-" * 90)
    print(f"{prefix} Examples:")
    for x in examples:
        print("  -", x)
    print("-" * 90)

    # per-block 概览
    keys = sorted([k for k in per_block.keys() if k.startswith("blocks.")],
                  key=lambda s: int(s.split(".")[1]))
    if "NO_BLOCK" in per_block:
        keys.append("NO_BLOCK")

    print(f"{prefix} Per-block hits (first 30):")
    for k in keys[:30]:
        print(f"  {k}: {dict(per_block[k])}")
    if len(keys) > 30:
        print(f"  ... ({len(keys)-30} blocks omitted)")
    print("=" * 90)

    return {
        "total_linear": total,
        "matched_linear": matched,
        "match_rate_percent": rate,
        "matched_by_keyword": dict(per_kw),
        "per_block": {k: dict(v) for k, v in per_block.items()},
        "examples": examples,
    }


def post_injection_report(model: nn.Module, print_examples=40, prefix="[LoRA post]"):
    """统计注入后：到底替换了多少 LoRA 层、可训练参数是不是对的。"""
    lora_modules = []
    linear_modules = 0

    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            linear_modules += 1
        # 兼容 LoRALinear：一般有 lora_A/lora_B
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            lora_modules.append(name)

    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    total_trainable = sum(x[1] for x in trainable)

    print("=" * 90)
    print(f"{prefix} Total Linear(after): {linear_modules}")
    print(f"{prefix} LoRA modules found: {len(lora_modules)}")
    print(f"{prefix} LoRA examples:")
    for x in lora_modules[:print_examples]:
        print("  -", x)
    if len(lora_modules) > print_examples:
        print(f"  ... ({len(lora_modules)-print_examples} omitted)")

    print("-" * 90)
    print(f"{prefix} Trainable tensors: {len(trainable)}, elements: {total_trainable:,}")
    print(f"{prefix} Trainable param examples:")
    for n, num in trainable[:print_examples]:
        print(f"  - {n} ({num:,})")
    if len(trainable) > print_examples:
        print(f"  ... ({len(trainable)-print_examples} omitted)")
    print("=" * 90)

    return {
        "num_linear": linear_modules,
        "num_lora_modules": len(lora_modules),
        "trainable_param_tensors": len(trainable),
        "trainable_param_elements": total_trainable,
        "lora_module_names": lora_modules,
        "trainable_params": trainable,
    }

def inject_lora_by_name(model: nn.Module, target_keywords, r=8, alpha=16, dropout=0.0):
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
                        r=r,
                        alpha=alpha,
                        dropout=dropout,
                    )
                    # copy base weights (already pretrained if hub loaded weights=pretrained)
                    new.load_from_linear(child)

                    # Freeze base weight/bias; LoRA stays trainable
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
#  Backbone
# -------------------------
@MODELS.register_module()
class DINOv3Backbonelora(BaseModule):
    def __init__(
        self,
        *,
        repo_or_dir: Optional[str] = None,   # kept for config compatibility
        model_name: str,
        out_indices=(3, 6, 9, 11),
        patch_size=16,                    # kept for compatibility
        frozen=True,
        fp16=False,
        fpn=True,
        pretrained: Optional[str] = None,
        lora: Optional[Dict] = None,
    ):
        # Keep init_cfg for MMEngine bookkeeping; but do NOT load in init_weights
        init_cfg = dict(type="Pretrained", checkpoint=pretrained) if pretrained else None
        super().__init__(init_cfg=init_cfg)

        self.model_name = model_name
        self.pretrained = pretrained
        self.out_indices = tuple(out_indices)
        self.frozen = frozen
        self.fp16 = fp16
        self.fpn = fpn
        self.lora_cfg = lora
        self._lora_injected = False

        # ✅ Only load pretrained ONCE here
        # DINOv3 hub requires a non-None weights; you pass your ckpt path.
        self.repo_or_dir = repo_or_dir or os.environ.get("DINOV3_PATH", DINOV3_PATH)
        if self.repo_or_dir not in sys.path and os.path.exists(self.repo_or_dir):
            sys.path.append(self.repo_or_dir)
        self.vit = torch.hub.load(self.repo_or_dir, model_name, source="local", weights=pretrained)

        self.embed_dim = getattr(self.vit, "embed_dim", 1024)
        self.out_channels = [self.embed_dim] * len(self.out_indices)

        # FPN-like rescale ops
        rescales = [4, 2, 1, 0.5]
        if self.fpn:
            self.ops = nn.ModuleList()
            for rscale in rescales:
                if rscale == 4:
                    op = nn.Sequential(
                        nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2, bias=False),
                        Norm2d(self.embed_dim),
                        nn.GELU(),
                        nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2),
                    )
                elif rscale == 2:
                    op = nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2)
                elif rscale == 1:
                    op = nn.Identity()
                elif rscale == 0.5:
                    op = nn.MaxPool2d(kernel_size=2, stride=2)
                else:
                    raise KeyError(f"Invalid rescale factor: {rscale}")
                self.ops.append(op)

        # 1) Inject LoRA HERE (constructor), not in init_weights (MMEngine restriction)
        self._inject_lora_if_needed()

        # 2) Apply freeze policy (freeze base), then re-open LoRA params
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
        if self._lora_injected:
            return
        if not self.lora_cfg:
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
        print(f"[DINOv3][LoRA] injected: replaced {replaced} Linear layers "
              f"(r={r}, alpha={alpha}, dropout={dropout}, targets={target_keywords})")
    def init_weights(self):
        """
        IMPORTANT:
        - Do NOT add/replace parameters here (MMEngine asserts).
        - And per your request, do NOT load pretrained here (already loaded in __init__).
        """
        # fingerprint after hub-load + LoRA injection (optional)
        with torch.no_grad():
            wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f"[DINOv3] hub-loaded weight abs-mean fingerprint: {wt_sum:.3f}")

        # re-apply freeze policy + reopen LoRA (safe)
        self._apply_freeze_policy()
        if self.lora_cfg:
            mark_only_lora_trainable(self.vit)

        # init only FPN ops
        if self.fpn:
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

    def forward(self, x):
        with autocast(enabled=self.fp16, dtype=torch.float16):
            feats = self.vit.get_intermediate_layers(
                x,
                n=self.out_indices,
                reshape=True,
                norm=True,
                return_class_token=False,
            )

        feats = [f.float() for f in feats]

        if self.fpn:
            return tuple(op(f) for op, f in zip(self.ops, feats))
        return tuple(feats)


if __name__ == "__main__":
    dinov3 = DINOv3Backbonelora(
        model_name="dinov3_vitl16",
        pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
        frozen=True,
        fp16=True,
        fpn=True,
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=["qkv", "proj", "fc1", "fc2"],
        ),
    )
    dinov3.init_weights()
    y = dinov3(torch.randn(1, 3, 1024, 1024))
    print([t.shape for t in y])

    trainable = [(n, p.numel()) for n, p in dinov3.named_parameters() if p.requires_grad]
    print("Trainable param tensors:", len(trainable))
    print("First 30 trainable:", [n for n, _ in trainable[:30]])

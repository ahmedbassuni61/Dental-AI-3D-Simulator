import math
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmengine.runner.checkpoint import _load_checkpoint
from mmdet.registry import MODELS


# ==============================================================================
# LoRA (Low-Rank Adaptation) Layers for Vision Transformers
# ==============================================================================

class LoRALinear(nn.Linear):
    """
    Drop-in replacement for nn.Linear with trainable low-rank adapters:
    W_new = W_base + (B * A) * (alpha / r)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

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
        """Copies pretrained weights and bias from a frozen linear layer."""
        self.weight.copy_(linear.weight)
        if self.bias is not None and linear.bias is not None:
            self.bias.copy_(linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self.r > 0 and self.lora_A is not None and self.lora_B is not None:
            x_d = self.lora_dropout(x)
            lora = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scaling
            y = y + lora
        return y


def inject_lora_into_vit(
    model: nn.Module,
    target_keywords=("qkv", "proj", "fc1", "fc2"),
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
) -> int:
    """Non-recursive iterative injection of LoRA into target Linear modules."""
    if not target_keywords:
        return 0

    replaced = 0
    stack = [("", model)]
    visited = set()

    while stack:
        parent_name, parent = stack.pop()
        obj_id = id(parent)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name

            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                if any(kw in full_name for kw in target_keywords):
                    new_linear = LoRALinear(
                        in_features=child.in_features,
                        out_features=child.out_features,
                        bias=(child.bias is not None),
                        r=r,
                        alpha=alpha,
                        dropout=dropout,
                    )
                    new_linear.load_from_linear(child)
                    new_linear.weight.requires_grad_(False)
                    if new_linear.bias is not None:
                        new_linear.bias.requires_grad_(False)

                    parent._modules[child_name] = new_linear
                    replaced += 1
                    continue

            stack.append((full_name, child))

    return replaced


def mark_only_lora_trainable(model: nn.Module):
    """Ensures base weights remain strictly frozen while LoRA parameters are trainable."""
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            if m.lora_A is not None:
                m.lora_A.requires_grad_(True)
            if m.lora_B is not None:
                m.lora_B.requires_grad_(True)


# ==============================================================================
# DINOv2 Backbone for MMDetection
# ==============================================================================

@MODELS.register_module()
class DINOv2Backbone(BaseModule):
    """
    Robust DINOv2 Vision Transformer Backbone for MMDetection.
    Supports ViT-Small, ViT-Base, ViT-Large, and ViT-Giant architectures with
    dynamic local/remote Hub loading, LoRA parameter-efficient adaptation,
    and multi-scale feature alignment for standard Feature Pyramid Networks (FPN).

    Supported models:
        - 'dinov2_vits14' (embed_dim=384)
        - 'dinov2_vitb14' (embed_dim=768)
        - 'dinov2_vitl14' (embed_dim=1024)
        - 'dinov2_vitg14' (embed_dim=1536)
    """

    EMBED_DIMS = {
        'dinov2_vits14': 384,
        'dinov2_vitb14': 768,
        'dinov2_vitl14': 1024,
        'dinov2_vitg14': 1536,
        'dinov2_vits14_reg': 384,
        'dinov2_vitb14_reg': 768,
        'dinov2_vitl14_reg': 1024,
        'dinov2_vitg14_reg': 1536,
    }

    def __init__(
        self,
        *,
        repo_or_dir: Optional[str] = None,
        model_name: str = "dinov2_vitb14",
        out_indices: Tuple[int, ...] = (3, 6, 9, 11),
        frozen: bool = True,
        fp16: bool = False,
        out_channels: int = 256,
        pretrained: Optional[Union[str, bool]] = None,
        lora: Optional[Dict] = None,
        init_cfg: Optional[Dict] = None,
    ):
        if init_cfg is None and isinstance(pretrained, str) and pretrained:
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)

        super().__init__(init_cfg=init_cfg)

        self.model_name = model_name
        self.out_indices = tuple(out_indices)
        self.frozen = frozen
        self.fp16 = fp16
        self.out_channels = out_channels
        self.lora_cfg = lora
        self.pretrained = pretrained

        # 1. Resolve DINOv2 Hub Repository (Local clone preferred; GitHub fallback)
        resolved_repo = self._resolve_repo(repo_or_dir)
        has_local_file_ckpt = isinstance(pretrained, str) and os.path.isfile(pretrained)

        try:
            if resolved_repo and Path(resolved_repo).is_dir() and (Path(resolved_repo) / 'hubconf.py').exists():
                print(f"[DINOv2Backbone] Loading {model_name} from local repo: {resolved_repo}")
                if str(resolved_repo) not in sys.path:
                    sys.path.insert(0, str(resolved_repo))
                self.vit = torch.hub.load(
                    str(resolved_repo),
                    model_name,
                    source='local',
                    pretrained=(not has_local_file_ckpt),
                )
            else:
                print(f"[DINOv2Backbone] Loading {model_name} via PyTorch Hub (facebookresearch/dinov2)")
                self.vit = torch.hub.load(
                    'facebookresearch/dinov2',
                    model_name,
                    source='github',
                    pretrained=(not has_local_file_ckpt),
                )
        except Exception as e:
            raise RuntimeError(
                f"[DINOv2Backbone] Failed to load DINOv2 model '{model_name}'!\n"
                f"Resolved repo: {resolved_repo}\nError: {e}"
            )

        # 2. Load custom pretrained checkpoint if local file provided
        if has_local_file_ckpt:
            self._load_local_weights(pretrained)

        # 3. Infer backbone embedding dimension
        self.embed_dim = getattr(self.vit, "embed_dim", None)
        if self.embed_dim is None:
            self.embed_dim = self.EMBED_DIMS.get(model_name, 768)

        # 4. Multi-scale feature projection layers for standard FPN strides [4, 8, 16, 32]
        self.in_out_convs = nn.ModuleList([
            nn.Conv2d(self.embed_dim, out_channels, kernel_size=1, bias=False)
            for _ in self.out_indices
        ])

        # 5. Optional Parameter-Efficient LoRA Adaptation
        if self.lora_cfg:
            r = self.lora_cfg.get('r', 8)
            alpha = self.lora_cfg.get('alpha', 16)
            dropout = self.lora_cfg.get('dropout', 0.05)
            target_kws = self.lora_cfg.get('target_keywords', ['qkv', 'proj', 'fc1', 'fc2'])

            injected_count = inject_lora_into_vit(
                self.vit,
                target_keywords=target_kws,
                r=r,
                alpha=alpha,
                dropout=dropout,
            )
            print(f"[DINOv2Backbone] LoRA active: injected {injected_count} adapters (r={r}, alpha={alpha})")
            mark_only_lora_trainable(self.vit)
        elif self.frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)
            print(f"[DINOv2Backbone] Frozen mode active: all backbone parameters frozen.")
        else:
            print(f"[DINOv2Backbone] Full fine-tuning active.")

    def _resolve_repo(self, repo_or_dir: Optional[str]) -> Optional[str]:
        """Detects the DINOv2 repository location across HPC, local, and default environments."""
        candidates = [
            repo_or_dir,
            os.environ.get("DINOV2_PATH"),
            "dinov2",
            os.path.expanduser("~/dinov2"),
            os.path.expanduser("~/DinoDental/dinov2"),
            "../dinov2",
        ]
        for c in candidates:
            if c and os.path.isdir(c) and os.path.exists(os.path.join(c, "hubconf.py")):
                return str(Path(c).resolve())
        return repo_or_dir

    def _load_local_weights(self, ckpt_path: str):
        """Loads state dictionary from local checkpoint with flexible key handling."""
        print(f"[DINOv2Backbone] Loading weights from local checkpoint: {ckpt_path}")
        sd = torch.load(ckpt_path, map_location='cpu')
        if isinstance(sd, dict):
            if 'state_dict' in sd:
                sd = sd['state_dict']
            elif 'model' in sd:
                sd = sd['model']

        clean_sd = {}
        for k, v in sd.items():
            if k.startswith('backbone.vit.'):
                clean_sd[k.replace('backbone.vit.', '')] = v
            elif k.startswith('backbone.'):
                clean_sd[k.replace('backbone.', '')] = v
            elif k.startswith('vit.'):
                clean_sd[k.replace('vit.', '')] = v
            else:
                clean_sd[k] = v

        missing, unexpected = self.vit.load_state_dict(clean_sd, strict=False)
        print(f"[DINOv2Backbone] Weights loaded successfully (missing={len(missing)}, unexpected={len(unexpected)})")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Extracts multi-level feature maps from DINOv2 and aligns them to standard FPN strides [4, 8, 16, 32].
        """
        N, C, H, W = x.shape

        # Patch size is 14; pad minimally to nearest multiple of 14 if required
        pad_h = (14 - H % 14) % 14
        pad_w = (14 - W % 14) % 14
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        else:
            x_in = x

        try:
            feats = self.vit.get_intermediate_layers(
                x_in,
                n=self.out_indices,
                reshape=True,
                norm=True,
                return_class_token=False,
            )
        except Exception:
            # Fallback if get_intermediate_layers signature changes
            out = self.vit(x_in)
            if isinstance(out, (tuple, list)):
                feats = out
            else:
                raise RuntimeError("[DINOv2Backbone] ViT forward did not return multi-level features.")

        outputs = []
        for idx, feat in enumerate(feats):
            feat = feat.float()
            # 1x1 conv projection to out_channels (256)
            feat = self.in_out_convs[idx](feat)

            # Bilinear interpolation to target standard FPN strides [4, 8, 16, 32]
            target_stride = 2 ** (idx + 2)
            target_h = max(1, H // target_stride)
            target_w = max(1, W // target_stride)

            feat = F.interpolate(
                feat,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False,
            )
            outputs.append(feat)

        return tuple(outputs)


# Register alias for config compatibility
@MODELS.register_module()
class DINOv2Backbonelora(DINOv2Backbone):
    """Alias for DINOv2Backbone with LoRA adaptation."""
    pass

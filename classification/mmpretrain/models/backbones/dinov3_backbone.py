import os
import sys
from typing import Sequence

import torch
import torch.nn as nn
from mmengine.runner.checkpoint import _load_checkpoint
from .base_backbone import BaseBackbone
from mmpretrain.registry import MODELS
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



# Default path to the local DINOv3 repo. You can override it via the
# ``repo_or_dir`` argument or DINOV3_PATH environment variable.
DINOV3_PATH = os.environ.get('DINOV3_PATH', '/data/tangkun/project/dinov3/')


class Norm2d(nn.Module):
    """LayerNorm on a (N, C, H, W) tensor."""

    def __init__(self, channels: int):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2).contiguous()


@MODELS.register_module()
class DINOv3Backbone(BaseBackbone):
    """DINOv3 ViT backbone for classification.

    Args:
        repo_or_dir (str, optional): Path to the local DINOv3 repo or a torch
            hub repo name. Defaults to :data:`DINOV3_PATH`.
        model_name (str): Model name defined in the DINOv3 repo.
        out_indices (Sequence[int]): Indexes of transformer layers to output.
            Defaults to ``(11,)`` (the last block of a 12-layer ViT).
        frozen (bool): Whether to freeze the entire backbone. Defaults to
            ``False``.
        fp16 (bool): Enable amp autocast in the backbone forward. Defaults to
            ``False``.
        use_fpn (bool): Whether to keep the simple up/down sampling heads used
            in detection. Defaults to ``False``.
        rescale_factors (Sequence[float], optional): Spatial rescale factors
            for each output when ``use_fpn`` is True. Defaults to all ones,
            meaning no rescale.
        use_cls_token (bool): If True, return pooled cls tokens for
            classification; otherwise return patch features (for FPN/dense
            heads). Defaults to True.
        pretrained (str, optional): Checkpoint path to load weights.
    """

    def __init__(self,
                 *,
                 repo_or_dir: str | None = None,
                 model_name: str = 'dinov3_vitl16',
                 out_indices: Sequence[int] = (11,),
                 frozen: bool = True,
                 fp16: bool = False,
                 use_fpn: bool = False,
                 rescale_factors: Sequence[float] | None = None,
                 use_cls_token: bool = True,
                 pretrained: str | None = None):
        init_cfg = dict(type='Pretrained', checkpoint=pretrained) \
            if pretrained else None
        super().__init__(init_cfg=init_cfg)

        self.repo_or_dir = repo_or_dir or DINOV3_PATH
        if self.repo_or_dir not in sys.path:
            sys.path.append(self.repo_or_dir)

        # Instantiate the ViT; weights are loaded in ``init_weights`` to keep
        # control over missing/unexpected keys.
        self.vit = torch.hub.load(
            self.repo_or_dir, model_name, source='local', weights=pretrained)

        self.out_indices = tuple(out_indices)
        self.embed_dim = getattr(self.vit, 'embed_dim', None) or getattr(
            self.vit, 'num_features', 1024)
        self.fp16 = fp16
        self.frozen = frozen
        self.use_fpn = use_fpn
        self.use_cls_token = use_cls_token
        self.out_channels = [self.embed_dim] * len(self.out_indices)

        if frozen:
            for param in self.vit.parameters():
                param.requires_grad_(False)
        # else:
        #     # Keep patch embedding and positional encoding frozen by default
        #     # to reduce instability when fine-tuning.
        #     for name, param in self.vit.named_parameters():
        #         if 'pos_embed' in name or 'patch_embed' in name:
        #             param.requires_grad_(False)

        if self.use_fpn:
            factors = rescale_factors or [1 for _ in self.out_indices]
            assert len(factors) == len(self.out_indices), \
                'rescale_factors should align with out_indices'
            self.ops = nn.ModuleList()
            for factor in factors:
                if factor == 1:
                    self.ops.append(nn.Identity())
                elif factor == 2:
                    self.ops.append(
                        nn.ConvTranspose2d(
                            self.embed_dim,
                            self.embed_dim,
                            kernel_size=2,
                            stride=2))
                elif factor == 4:
                    self.ops.append(
                        nn.Sequential(
                            nn.ConvTranspose2d(
                                self.embed_dim,
                                self.embed_dim,
                                kernel_size=2,
                                stride=2,
                                bias=False),
                            Norm2d(self.embed_dim),
                            nn.GELU(),
                            nn.ConvTranspose2d(
                                self.embed_dim,
                                self.embed_dim,
                                kernel_size=2,
                                stride=2)))
                elif factor == 0.5:
                    self.ops.append(nn.MaxPool2d(kernel_size=2, stride=2))
                else:
                    raise KeyError(f'Invalid rescale factor: {factor}')

    def init_weights(self):
        """Load ViT weights from ``init_cfg`` and init optional FPN heads."""
        if not self.init_cfg or 'checkpoint' not in self.init_cfg:
            return
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f'[DINOv3] post-load weight abs-mean fingerprint: {wt_sum:.3f}')
        # ckpt_path = self.init_cfg['checkpoint']
        # print(f'Loading DINOv3 weights from {ckpt_path}')
        # checkpoint = _load_checkpoint(ckpt_path, map_location='cpu')
        # state_dict = checkpoint.get('state_dict', checkpoint)
        # missing, unexpected = self.vit.load_state_dict(
        #     state_dict, strict=False)
        # print(f'[DINOv3] Loaded: missing_keys={missing}, '
        #       f'unexpected_keys={unexpected}')

        if self.use_fpn:
            for module in self.ops.modules():
                if isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)
                elif isinstance(module, Norm2d):
                    nn.init.ones_(module.ln.weight)
                    nn.init.zeros_(module.ln.bias)
                elif isinstance(module, nn.ConvTranspose2d):
                    nn.init.kaiming_normal_(
                        module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor):
        with autocast(enabled=self.fp16, dtype=torch.float16):
            if self.use_fpn or not self.use_cls_token:
                feats = self.vit.get_intermediate_layers(
                    x,
                    n=self.out_indices,
                    reshape=True,
                    norm=True,
                    return_class_token=False,
                )
            else:
                feats = self.vit.get_intermediate_layers(
                    x,
                    n=self.out_indices,
                    reshape=False,
                    norm=True,
                    return_class_token=True,
                )

        # When use_cls_token, each item is (patches, cls_token)
        if self.use_cls_token and not self.use_fpn:
            cls_tokens = [feat[1].float() for feat in feats]
            return tuple(cls_tokens)

        feats = [feat.float() for feat in feats]
        if self.use_fpn:
            feats = [op(feat) for op, feat in zip(self.ops, feats)]

        return tuple(feats)


__all__ = ['DINOv3Backbone']

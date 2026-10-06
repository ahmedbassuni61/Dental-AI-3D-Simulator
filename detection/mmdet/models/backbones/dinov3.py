import os
import sys
from typing import Optional


DINOV3_PATH = os.environ.get("DINOV3_PATH", "/data/tangkun/project/dinov3/dinov3/")
if os.path.exists(DINOV3_PATH) and DINOV3_PATH not in sys.path:
    sys.path.append(DINOV3_PATH)

import torch
import torch.nn as nn
from mmengine.runner.checkpoint import _load_checkpoint
from mmengine.model import BaseModule
from mmdet.registry import MODELS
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




class Norm2d(nn.Module):
    """LayerNorm on a (N,C,H,W) tensor."""
    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=1e-6)
    def forward(self, x):
        # (N,C,H,W) → (N,H,W,C) → LN → back to (N,C,H,W)
        x = self.ln(x.permute(0,2,3,1))
        return x.permute(0,3,1,2).contiguous()


@MODELS.register_module()
class DINOv3Backbone(BaseModule):

    def __init__(self,
                 *,
                 repo_or_dir: Optional[str] = None,
                 model_name : str,
                 out_indices=(3, 6, 9, 11),
                 patch_size=16,
                 frozen=False,
                 fp16=False,
                 fpn = True,
                 pretrained: Optional[str] = None):
        init_cfg = dict(type='Pretrained', checkpoint=pretrained) if pretrained else None
        super().__init__(init_cfg=init_cfg)

        self.repo_or_dir = repo_or_dir or os.environ.get("DINOV3_PATH", DINOV3_PATH)
        if self.repo_or_dir not in sys.path and os.path.exists(self.repo_or_dir):
            sys.path.append(self.repo_or_dir)
        self.vit = torch.hub.load(self.repo_or_dir, model_name, source='local', weights=pretrained)

        self.out_indices  = tuple(out_indices)
        self.embed_dim    = getattr(self.vit, 'embed_dim', 1024)
        self.out_channels = [self.embed_dim] * len(self.out_indices)
        self.frozen       = frozen
        self.fp16         = fp16
        self.fpn = fpn

        if frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        if not frozen:
            for name, p in self.vit.named_parameters():
                if 'pos_embed' in name or 'patch_embed' in name:
                    p.requires_grad_(False)

        rescales = [4, 2, 1, 0.5]

        if self.fpn:
            self.ops = nn.ModuleList()
            for r in rescales:
                branch = []
                if r == 4:
                    branch.append(nn.Sequential(
                        nn.ConvTranspose2d(self.embed_dim // 1, self.embed_dim // 1, kernel_size=2, stride=2, bias=False),
                        Norm2d(self.embed_dim // 1),
                        nn.GELU(),
                        nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2),
                    ))
                elif r == 2:
                    branch.append(nn.ConvTranspose2d(self.embed_dim // 1, self.embed_dim // 1, kernel_size=2, stride=2))
                elif r == 1:
                    branch.append(nn.Identity())
                elif r == 0.5:
                    branch.append(nn.MaxPool2d(kernel_size=2, stride=2))
                else:
                    raise KeyError(f"Invalid rescale factor: {r}")
                self.ops.append(nn.Sequential(*branch))

            

    def init_weights(self):
        """Load ViT from init_cfg checkpoint, then init only scale_ops."""
        # 1) fingerprint
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f'\n[DINOv3] pre-load weight abs-mean fingerprint: {wt_sum:.3f}')

        # 2) load checkpoint (MMEngine already passed us the path via init_cfg)
        print(f"Loading from {self.init_cfg['checkpoint']}")
        ckpt = _load_checkpoint(self.init_cfg['checkpoint'], map_location='cpu')
        sd   = ckpt.get('state_dict', ckpt)
        missing, unexpected = self.vit.load_state_dict(sd, strict=False)
        print(f"[DINOv3] Loaded ViT: missing_keys={missing}, unexpected_keys={unexpected}")

        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f'[DINOv3] post-load weight abs-mean fingerprint: {wt_sum:.3f}')
        
        # 3) (re)initialize only the up/down-sampling heads
        if self.fpn:
            for m in self.ops.modules():
                if isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, Norm2d):
                    nn.init.ones_(m.ln.weight)
                    nn.init.zeros_(m.ln.bias)
                elif isinstance(m, nn.ConvTranspose2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        
    
    def forward(self, x):
        '''
        if self.training:
            print("=== ViT parameter requires_grad states ===")
            for name, p in self.vit.named_parameters():
                print(f"{name:60s}  requires_grad={p.requires_grad}")
            print("==========================================")
        '''
            
        with autocast(enabled=True, dtype=torch.float16):
            feats = self.vit.get_intermediate_layers(
                x,
                n=self.out_indices,
                reshape=True,
                norm=True,           
                return_class_token=False,
            )
        feats = [f.float() for f in feats]
        if self.fpn:
            return tuple(op(f) for op,f in zip(self.ops, feats))
        else:
            return feats
        
if __name__ == "__main__":
    # dinov3 = DinoV3ConvNeXt()     # 默认base模型
    # dinov3 = DINOv3Backbone(		# 可以修改参数使用不同的模型
    #     model_name = "dinov3_vits16",		# 指定模型
    #     pretrained = "/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"	# 指定权重文件路径
    # )
    dinov3 = DINOv3Backbone(		# 可以修改参数使用不同的模型
        model_name = "dinov3_vitl16",		# 指定模型
        pretrained = "/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"	# 指定权重文件路径
    )
    # 打印每个特征图的shape，后续配置文件修改neck里的参数需要根据这个输出来。
    print([i.shape for i in dinov3(torch.randn(1, 3, 1024, 1024))])

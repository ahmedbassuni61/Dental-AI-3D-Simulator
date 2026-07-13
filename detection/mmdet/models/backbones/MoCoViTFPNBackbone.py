import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

from mmengine.runner.checkpoint import _load_checkpoint
from mmengine.model import BaseModule
from mmdet.registry import MODELS


def _unwrap_state_dict(ckpt):
    """Get a flat state_dict from common checkpoint formats."""
    if isinstance(ckpt, dict):
        for k in ['state_dict', 'model', 'student', 'teacher', 'ema']:
            if k in ckpt and isinstance(ckpt[k], dict) and len(ckpt[k]) > 0:
                return ckpt[k]
    return ckpt


def _strip_prefix(k: str) -> str:
    prefixes = [
        # ✅ MoCo v3 / SSL 常见：动量分支（你现在 ckpt 就是这个）
        'momentum_encoder.',
        'module.momentum_encoder.',
        'online_encoder.',
        'module.online_encoder.',

        # 其它常见
        'state_dict.',
        'model.',
        'module.',
        'backbone.',
        'module.backbone.',
        'encoder.',
        'module.encoder.',
        'base_encoder.',
        'module.base_encoder.',
        'student.',
        'teacher.',
    ]
    for p in prefixes:
        if k.startswith(p):
            return k[len(p):]
    return k

def _remap_vit_key(k: str) -> str:
    # block norm naming
    k = k.replace('.norm1.', '.ln1.')
    k = k.replace('.norm2.', '.ln2.')

    # mlp -> ffn naming (mmpretrain sometimes uses FFN module with layers list)
    k = k.replace('.mlp.fc1.', '.ffn.layers.0.0.')
    k = k.replace('.mlp.fc2.', '.ffn.layers.1.')

    return k

@MODELS.register_module()
class MoCoV3ViTFPNBackbone(BaseModule):
    """
    MoCo v3 ViT-B/16 -> 4-level features for standard FPN.

    - Internally uses mmpretrain VisionTransformer (not mmdet builtin)
    - init_weights() prints:
        * abs-mean fingerprint (pre/post)
        * key match rate + shape match rate
        * missing/unexpected keys (counts + first few)
    - forward returns 4 feature maps aligned to strides [4,8,16,32]
      and projected to out_channels (default 256)
    """

    def __init__(self,
                 *,
                 arch='base',
                 patch_size=16,
                 out_indices=(3, 5, 7, 11),
                 out_channels=256,
                 frozen=False,
                 fp16=False,
                 pretrained=None):
        init_cfg = dict(type='Pretrained', checkpoint=pretrained) if pretrained else None
        super().__init__(init_cfg=init_cfg)

        # ✅ 来自 mmpretrain（不是 mmdet 默认）
        from mmpretrain.models.backbones import VisionTransformer

        self.arch = arch
        self.patch_size = patch_size
        self.out_indices = tuple(out_indices)
        self.out_channels = [out_channels] * 4
        self.frozen = frozen
        self.fp16 = fp16
        self.pretrained = pretrained

        # 输出 featmap: (B, C, H/patch, W/patch)
        self.vit = VisionTransformer(
            arch=arch,
            patch_size=patch_size,
            out_indices=self.out_indices,
            out_type='featmap',       # 关键：吐 (B,C,H',W')
            with_cls_token=True,
        )

        # infer embed dim
        self.embed_dim = getattr(self.vit, 'embed_dims', None) or getattr(self.vit, 'embed_dim', None)
        if self.embed_dim is None:
            # fallback for vit-base
            self.embed_dim = 768 if arch == 'base' else 1024

        # project each level to out_channels (256)
        self.proj = nn.ModuleList([nn.Conv2d(self.embed_dim, out_channels, 1) for _ in range(4)])

        if frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)

    def _print_match_stats(self, model_sd: dict, ckpt_sd_raw: dict):
        # normalize ckpt keys
        ckpt_sd = {}
        for k, v in ckpt_sd_raw.items():
            ckpt_sd[_strip_prefix(k)] = v

        model_keys = set(model_sd.keys())
        ckpt_keys = set(ckpt_sd.keys())
        common = model_keys & ckpt_keys

        # shape matches within common keys
        shape_match = 0
        shape_mismatch = 0
        mismatch_examples = []
        for k in common:
            if tuple(model_sd[k].shape) == tuple(ckpt_sd[k].shape):
                shape_match += 1
            else:
                shape_mismatch += 1
                if len(mismatch_examples) < 10:
                    mismatch_examples.append((k, tuple(model_sd[k].shape), tuple(ckpt_sd[k].shape)))

        key_match_rate_model = 100.0 * len(common) / max(1, len(model_keys))
        key_match_rate_ckpt  = 100.0 * len(common) / max(1, len(ckpt_keys))
        shape_match_rate_model  = 100.0 * shape_match / max(1, len(model_keys))
        shape_match_rate_common = 100.0 * shape_match / max(1, len(common))

        print("\n[MoCoV3ViT] ===== Matching Stats =====")
        print(f"[MoCoV3ViT] model_keys={len(model_keys)} | ckpt_keys={len(ckpt_keys)} | common={len(common)}")
        print(f"[MoCoV3ViT] key_match_rate: common/model={key_match_rate_model:.2f}% | common/ckpt={key_match_rate_ckpt:.2f}%")
        print(f"[MoCoV3ViT] shape_match: {shape_match} | shape_mismatch_in_common: {shape_mismatch}")
        print(f"[MoCoV3ViT] shape_match_rate: shape_match/model={shape_match_rate_model:.2f}% | shape_match/common={shape_match_rate_common:.2f}%")
        if mismatch_examples:
            print("[MoCoV3ViT] shape mismatch examples (up to 10):")
            for k, ms, cs in mismatch_examples:
                print(f"  - {k}: model={ms} ckpt={cs}")
        print("[MoCoV3ViT] ==========================\n")

    def init_weights(self):
        # fingerprint
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f"\n[MoCoV3ViT] pre-load weight abs-mean fingerprint: {wt_sum:.3f}")

        if self.init_cfg is None or self.init_cfg.get('checkpoint', None) is None:
            print("[MoCoV3ViT] init_cfg checkpoint is None, skip loading.")
            return

        ckpt_path = self.init_cfg['checkpoint']
        print(f"[MoCoV3ViT] Loading from {ckpt_path}")

        ckpt = _load_checkpoint(ckpt_path, map_location='cpu')
        ckpt_sd_raw = _unwrap_state_dict(ckpt)

        # match stats
        # self._print_match_stats(self.vit.state_dict(), ckpt_sd_raw)

        # normalize keys then load
        ckpt_sd = {}
        for k, v in ckpt_sd_raw.items():
            kk = _strip_prefix(k)
            kk = _remap_vit_key(kk)

            # ✅ 丢掉 MoCo 的 projection head / predictor head（检测不需要）
            if kk.startswith('head.'):
                continue

            # ✅ 只保留 ViT 主干相关 key（减少 unexpected）
            if not kk.startswith(('cls_token', 'pos_embed', 'patch_embed.', 'layers.', 'norm.')):
                continue

            ckpt_sd[kk] = v
          # ====== fix: top-level norm -> ln1 (optional, to get missing=0 unexpected=0) ======
        model_sd = self.vit.state_dict()
        has_ln1 = ('ln1.weight' in model_sd) and ('ln1.bias' in model_sd)
        has_norm_in_ckpt = ('norm.weight' in ckpt_sd) and ('norm.bias' in ckpt_sd)

        if has_ln1 and has_norm_in_ckpt:
            # map ckpt's final norm to model's ln1
            ckpt_sd['ln1.weight'] = ckpt_sd.pop('norm.weight')
            ckpt_sd['ln1.bias']   = ckpt_sd.pop('norm.bias')
            print("[MoCoV3ViT] remap: norm.* -> ln1.* (top-level)")

        # （可选）再打印一次 remap 后的匹配率 —— 强烈建议加，方便你确认是否对上
        self._print_match_stats(self.vit.state_dict(), ckpt_sd)
        
        missing, unexpected = self.vit.load_state_dict(ckpt_sd, strict=False)
        

        print(f"[MoCoV3ViT] Loaded ViT: missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")
        if len(missing) > 0:
            print(f"[MoCoV3ViT] missing (first 20): {missing[:20]}")
        if len(unexpected) > 0:
            print(f"[MoCoV3ViT] unexpected (first 20): {unexpected[:20]}")

        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f"[MoCoV3ViT] post-load weight abs-mean fingerprint: {wt_sum:.3f}")

        # init proj
        for m in self.proj.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        with autocast(enabled=self.fp16, dtype=torch.float16):
            feats = self.vit(x)

        if not isinstance(feats, (list, tuple)):
            feats = (feats,)

        if len(feats) != 4:
            raise RuntimeError(f"[MoCoV3ViT] Expect 4 feats, got {len(feats)}. out_indices={self.out_indices}")

        B, _, H, W = x.shape
        # stride targets [4,8,16,32]
        sizes = [(H // 4, W // 4), (H // 8, W // 8), (H // 16, W // 16), (H // 32, W // 32)]

        outs = []
        for i, f in enumerate(feats):
            f = f.float()
            f = F.interpolate(f, size=sizes[i], mode='bilinear', align_corners=False)
            f = self.proj[i](f)  # -> (B,256, ...)
            outs.append(f)

        if self.frozen:
            outs = [o.detach() for o in outs]

        return tuple(outs)


if __name__ == "__main__":
    bb = MoCoV3ViTFPNBackbone(
        arch='base',
        patch_size=16,
        out_indices=(3, 5, 7, 11),
        out_channels=256,
        fp16=False,
        pretrained="/NAS/tangkun/dinoOfficial/mocov3/mocov3_vitb16_mmpretrain.pth",
    )
    bb.init_weights()
    y = bb(torch.randn(1, 3, 1024, 1024))
    print([t.shape for t in y])

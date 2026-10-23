import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.runner.checkpoint import _load_checkpoint
from mmengine.model import BaseModule
from mmdet.registry import MODELS
import sys

# -------------------------
# 使用你给的 DINOv2 本地 repo
# -------------------------
DINOV2_PATH = "/NAS/tangkun/dinoOfficial/dinov2/dinov2/"
if DINOV2_PATH not in sys.path:
    sys.path.append(DINOV2_PATH)


@MODELS.register_module()
class DINOv2Backbone(BaseModule):

    """
    完整支持本地 DINOv2 hub 加载
    repo 路径：/NAS/tangkun/dinoOfficial/dinov2/dinov2/

    支持模型：
        dinov2_vits14
        dinov2_vitb14
        dinov2_vitl14
        dinov2_vitg14
        dinov2_vits14_reg
        dinov2_vitb14_reg
    """

    def __init__(
        self,
        *,
        repo_or_dir=DINOV2_PATH,
        model_name: str = "dinov2_vitb14",
        out_indices=(3, 6, 9, 11),
        frozen=False,
        fp16=False,
        out_channels=256,
        pretrained="",
        init_cfg=None,
    ):
        if init_cfg is None and pretrained:
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)

        super().__init__(init_cfg=init_cfg)

        self.repo_or_dir = repo_or_dir
        self.model_name = model_name
        self.out_indices = tuple(out_indices)
        self.frozen = frozen
        self.fp16 = fp16
        self.out_channels = out_channels

        # ====================================================
        # ★★ 使用 DINOv2 的本地 repo 加载 ★★
        # ====================================================
          # 如果你没传 pretrained，就直接用 hub 自带的预训练权重
        hub_pretrained = pretrained is None or pretrained == ""

        try:
            # 这里严格对齐官方：
            # torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=True/False)
            self.vit = torch.hub.load(
                self.repo_or_dir,
                self.model_name,
                source='local',
                weights=hub_pretrained,
            )
        except Exception as e:
            raise RuntimeError(
                f"[ERROR] torch.hub.load failed! repo={self.repo_or_dir}, model={self.model_name}\n{e}"
            )

        # 推断 embed_dim
        self.embed_dim = getattr(self.vit, "embed_dim", None)
        if self.embed_dim is None:
            self.embed_dim = self.vit.num_features

        # 输出 256 通道给 FPN
        self.in_out_convs = nn.ModuleList([
            nn.Conv2d(self.embed_dim, out_channels, 1)
            for _ in self.out_indices
        ])

        if frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)

    # ================================================================
    # 预训练权重加载
    # ================================================================
    def init_weights(self):
        if not self.init_cfg:
            return

        ckpt_path = self.init_cfg.get('checkpoint')
        print(f"[DINOv2Backbone] Loading checkpoint: {ckpt_path}")

        ckpt = _load_checkpoint(ckpt_path, map_location='cpu')
        sd = ckpt.get('state_dict', ckpt)
        
        # 直接加载
        missing, unexpected = self.vit.load_state_dict(sd, strict=False)
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f'[DINOv3] post-load weight abs-mean fingerprint: {wt_sum:.3f}')
        print(f"[DINOv2Backbone] missing={len(missing)}, unexpected={len(unexpected)}")

    # ================================================================
    # Forward
    # ================================================================
    def forward(self, x):

        try:
            feats = self.vit.get_intermediate_layers(
                x,
                n=self.out_indices,
                reshape=True,
                norm=True,
                return_class_token=False,
            )
        except Exception:
            out = self.vit(x)
            if isinstance(out, (tuple, list)):
                feats = out
            else:
                raise RuntimeError("DINOv2 model has no get_intermediate_layers")

        outputs = []
        N, C, H, W = x.shape

        for idx, feat in enumerate(feats):
            feat = feat.float()
            feat = self.in_out_convs[idx](feat)

            # 手动插值到 stride 4/8/16/32
            target_stride = 2 ** (idx + 2)
            target_h = H // target_stride
            target_w = W // target_stride

            feat = F.interpolate(
                feat,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
            outputs.append(feat)

        return tuple(outputs)
if __name__ == "__main__":
    model = DINOv2Backbone(
    model_name="dinov2_vits14",
    repo_or_dir="/NAS/tangkun/dinoOfficial/dinov2/dinov2/",
    pretrained="/NAS/tangkun/dinoOfficial/dinov2/dinov2_vits14_pretrain.pth"
)

    print([x.shape for x in model(torch.randn(1,3,1120, 1120))])
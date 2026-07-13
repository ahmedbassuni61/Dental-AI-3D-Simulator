import sys
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from mmengine.runner.checkpoint import _load_checkpoint
from mmengine.model import BaseModule
from mmdet.registry import MODELS

DINOV3_PATH = "/data/tangkun/project/DEIMv2/dinov3/"
if DINOV3_PATH not in sys.path:
    sys.path.append(DINOV3_PATH)


class Norm2d(nn.Module):
    """LayerNorm on (N, C, H, W), 用于局部卷积后做归一化，适合小 batch."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (N, C, H, W) -> (N, H, W, C) -> LN -> (N, C, H, W)
        n, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.ln(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x


def make_local_refine_block(channels: int) -> nn.Module:
    """局部细化模块：DWConv + LN + GELU + PWConv。
    给上采样后的特征一点卷积感知，提升边缘与小目标表现。
    """
    return nn.Sequential(
        # depthwise conv
        nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
        Norm2d(channels),
        nn.GELU(),
        # pointwise conv
        nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        Norm2d(channels),
    )


@MODELS.register_module()
class DINOv3STAs1(BaseModule):
    """
    DINOv3 backbone for detection/segmentation (牙科小目标友好版).

    主要特性：
    - 使用 torch.hub 从本地 DINOv3 仓库加载 ViT 结构；
    - 通过 init_cfg / pretrained 显式加载权重；
    - 自动推断 embed_dim；
    - 输出 4 个特征层，对应 FPN strides = [4, 8, 16, 32]；
    - 每层先 1x1 Conv 降维到 out_channels（默认 256），再插值到目标分辨率；
    - 对高分辨率输出做局部卷积细化（更适合牙科小目标与边界）。

    backbone=dict(
        _delete_=True,
        type='DINOv3STAs',
        repo_or_dir='/data/tangkun/project/dinov3',
        model_name='dinov3_vitl16',
        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
        out_indices=(3, 6, 9, 11),
        out_channels=256,
        frozen=False,    # 牙科建议全量微调
        fp16=True,       # 显存吃紧可以开
    )
    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],
        out_channels=256,
        num_outs=5,
        # 其他保持默认即可
    )
    """

    def __init__(
        self,
        *,
        repo_or_dir: str = "/data/tangkun/project/dinov3",
        model_name: str,
        out_indices=(3, 6, 9, 11),
        patch_size: int = 16,
        frozen: bool = False,   # 默认不冻结，更适合检测微调
        fp16: bool = False,
        out_channels: int = 256,
        use_local_refine: bool = True,  # 是否启用局部卷积细化
        pretrained: Optional[str] = None,
        init_cfg=None,
    ):
        # 如果外部没传 init_cfg，但传了 pretrained，则让 BaseModule 走 init_weights
        if init_cfg is None and pretrained:
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        super().__init__(init_cfg=init_cfg)

        self.repo_or_dir = repo_or_dir
        self.model_name = model_name
        self.out_indices = tuple(out_indices)
        self.patch_size = patch_size
        self.frozen = frozen
        self.fp16 = fp16
        self.out_channels = out_channels
        self.use_local_refine = use_local_refine

        # 仅加载结构，权重后面统一走 init_weights
        repo = self.repo_or_dir if self.repo_or_dir is not None else "."
        try:
            # 不再把 ckpt 路径塞进 weights；保持结构 + 默认权重，然后再覆写
            self.vit = torch.hub.load(repo, self.model_name, source="local")
        except Exception as e:
            raise RuntimeError(
                f"Failed to torch.hub.load(repo={repo!r}, model_name={self.model_name!r}). "
                f"Make sure `repo_or_dir` points to the local repo and that the model exists. "
                f"Original error: {e}"
            )

        # 推断 embed_dim
        self.embed_dim = getattr(self.vit, "embed_dim", None)
        if self.embed_dim is None:
            if hasattr(self.vit, "hidden_dim"):
                self.embed_dim = getattr(self.vit, "hidden_dim")
            else:
                pe = getattr(self.vit, "patch_embed", None)
                if pe is not None and hasattr(pe, "proj"):
                    proj = getattr(pe, "proj")
                    if hasattr(proj, "out_channels"):
                        self.embed_dim = proj.out_channels
                    elif hasattr(proj, "weight"):
                        self.embed_dim = proj.weight.shape[0]
        if self.embed_dim is None:
            self.embed_dim = 768
            print("[DINOv3STAs] WARNING: could not infer embed_dim, defaulting to 768")

        # FPN 目标 strides（相对于输入分辨率）
        self.fpn_strides = [4, 8, 16, 32]

        # 1x1 conv: embed_dim -> out_channels
        self.in_out_convs = nn.ModuleList()
        for _ in range(len(self.out_indices)):
            self.in_out_convs.append(
                nn.Conv2d(self.embed_dim, self.out_channels, kernel_size=1, bias=False)
            )

        # 局部细化模块（对高分辨率特征特别有用，牙科小目标推荐打开）
        if self.use_local_refine:
            self.refine_blocks = nn.ModuleList(
                [make_local_refine_block(self.out_channels) for _ in range(len(self.out_indices))]
            )
        else:
            self.refine_blocks = None

        # 预留：如果 FPN 要更多层，可以用这个继续下采样
        self.extra_downsample = nn.Conv2d(
            self.out_channels, self.out_channels, kernel_size=3, stride=2, padding=1
        )

        # 可选：完全冻结 backbone
        if self.frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)

    # ------------------------------------------------------------------ #
    # 权重加载
    # ------------------------------------------------------------------ #
    def init_weights(self):
        """从 init_cfg 加载 checkpoint 到 vit 里."""
        if not self.init_cfg:
            return

        ckpt_path = self.init_cfg.get("checkpoint")
        if not ckpt_path:
            return

        print(f"[DINOv3STAs] Loading checkpoint from: {ckpt_path}")
        ckpt = _load_checkpoint(ckpt_path, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)

        # 用 strict=False，避免因为少量 key 不匹配直接报错
        def try_load(state_dict):
            return self.vit.load_state_dict(state_dict, strict=False)

        missing, unexpected = try_load(sd)

        if len(missing) > 0 and len(unexpected) > 0:
            # 尝试去掉常见前缀
            sd_stripped = {
                k.removeprefix("model.").removeprefix("module."): v for k, v in sd.items()
            }
            missing2, unexpected2 = try_load(sd_stripped)
            if len(missing2) + len(unexpected2) < len(missing) + len(unexpected):
                missing, unexpected = missing2, unexpected2
            else:
                sd_stripped2 = {
                    k.removeprefix("backbone.")
                     .removeprefix("model.")
                     .removeprefix("module."): v
                    for k, v in sd.items()
                }
                missing3, unexpected3 = try_load(sd_stripped2)
                missing, unexpected = missing3, unexpected3

        print(
            f"[DINOv3STAs] load_state_dict result: "
            f"missing_keys={len(missing)}, unexpected_keys={len(unexpected)}"
        )
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f"[DINOv3STAs] post-load weight abs-mean fingerprint: {wt_sum:.3f}")

        if len(missing) > 0:
            print("[DINOv3STAs] example missing keys:", missing[:10])
        if len(unexpected) > 0:
            print("[DINOv3STAs] example unexpected keys:", unexpected[:10])

    # ------------------------------------------------------------------ #
    # 前向：输出 4 个 FPN 对齐的特征 (stride 4/8/16/32)
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor):
        assert x.dim() == 4, "Input must be (N, C, H, W)"
        n, c, h, w = x.shape

        # ViT 前向 + 中间层输出
        # 这里假设 self.vit 实现了 get_intermediate_layers，且支持 n = tuple(indices)
        with autocast(enabled=self.fp16 and x.is_cuda, dtype=torch.float16):
            try:
                feats = self.vit.get_intermediate_layers(
                    x,
                    n=self.out_indices,
                    reshape=True,
                    norm=True,
                    return_class_token=False,
                )
            except AttributeError:
                out = self.vit(x)
                if isinstance(out, (list, tuple)):
                    feats = list(out)
                else:
                    raise RuntimeError(
                        "Could not obtain intermediate features from vit; "
                        "ensure it provides get_intermediate_layers or returns a list/tuple."
                    )

        # 对齐长度
        if len(feats) != len(self.out_indices):
            if len(feats) > len(self.out_indices):
                feats = feats[: len(self.out_indices)]
            else:
                feats = feats + [feats[-1]] * (len(self.out_indices) - len(feats))

        # 统一转成 fp32，后面 conv / 插值更稳定
        feats = [f.float() for f in feats]

        processed = []
        for i, f in enumerate(feats):
            # f: (N, Cf, Hf, Wf)
            proj = self.in_out_convs[i](f)

            # 目标 stride / 目标大小
            target_stride = self.fpn_strides[i]
            target_h = h // target_stride
            target_w = w // target_stride

            if proj.shape[2] != target_h or proj.shape[3] != target_w:
                proj = F.interpolate(
                    proj, size=(target_h, target_w), mode="bilinear", align_corners=False
                )

            # 局部细化（牙科推荐开启）
            if self.use_local_refine and self.refine_blocks is not None:
                proj = self.refine_blocks[i](proj)

            processed.append(proj)

        # 返回 (c2, c3, c4, c5) 对应 stride [4, 8, 16, 32]
        return tuple(processed)


if __name__ == "__main__":
    dinov3 = DINOv3STAs(
        repo_or_dir="/data/tangkun/project/dinov3",
        model_name="dinov3_vitl16",
        pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
        out_indices=(3, 6, 9, 11),
        out_channels=256,
        fp16=False,
        frozen=False,
        use_local_refine=True,
    )
    x = torch.randn(1, 3, 1024, 1024)
    feats = dinov3(x)
    print([f.shape for f in feats])
    # 期望类似：
    # [torch.Size([1, 256, 256, 256]),
    #  torch.Size([1, 256, 128, 128]),
    #  torch.Size([1, 256,  64,  64]),
    #  torch.Size([1, 256,  32,  32])]

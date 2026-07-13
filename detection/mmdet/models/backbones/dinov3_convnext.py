# # mmdetection/mmdet/models/backbones/dinov3_convnext_fpn.py
# import torch
# import torch.nn as nn
# from mmengine.runner.checkpoint import _load_checkpoint
# from mmengine.model import BaseModule
# from mmdet.registry import MODELS

# repo_dir_default = "/data/tangkun/project/dinov3"
# model_default = "dinov3_convnext_small"
# weight_path_default = "/NAS/tangkun/dinoOfficial/weights/dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth"


# @MODELS.register_module()
# class DinoV3ConvNeXt(BaseModule):
#     """DINOv3 ConvNeXt backbone wrapper, 输出给 FPN 的 4 个 level 都是 out_channels."""

#     def __init__(
#         self,
#         repo_dir: str = repo_dir_default,
#         model: str = model_default,
#         weight_path: str = weight_path_default,
#         out_indices=(0, 1, 2, 3),
#         out_channels: int = 256,
#         freeze: bool = False,
#         init_cfg=None,
#     ):
#         # 如果 cfg 里传了 init_cfg 就按 cfg 的来，否则用 weight_path
#         if init_cfg is None and weight_path:
#             init_cfg = dict(type="Pretrained", checkpoint=weight_path)
#         super().__init__(init_cfg=init_cfg)

#         self.repo_dir = repo_dir
#         self.model = model
#         self.out_indices = tuple(out_indices)
#         self.out_channels = out_channels

#         # 加载 dinov3 convnext 主干
#         self.backbone = torch.hub.load(
#             self.repo_dir,
#             self.model,
#             source="local",
#             weights=weight_path,
#         )

#         # 用一次 dummy forward 推断每层 in_channels
#         with torch.no_grad():
#             dummy = torch.randn(1, 3, 224, 224)
#             feats = self.backbone.get_intermediate_layers(
#                 dummy,
#                 self.out_indices,
#                 reshape=True,
#             )
#         in_channels_list = [f.shape[1] for f in feats]

#         # 1x1 conv 把每层通道统一成 out_channels
#         self.lateral_convs = nn.ModuleList()
#         for c in in_channels_list:
#             self.lateral_convs.append(
#                 nn.Conv2d(c, self.out_channels, kernel_size=1)
#             )

#         # 可选：冻结主干参数
#         if freeze:
#             for p in self.backbone.parameters():
#                 p.requires_grad_(False)

#     def init_weights(self):
#         """可选：用 init_cfg 的 checkpoint 重新加载一次权重。"""
#         if not self.init_cfg:
#             return
#         ckpt_path = self.init_cfg.get("checkpoint")
#         if not ckpt_path:
#             return

#         print(f"[DinoV3ConvNeXt] Loading checkpoint from: {ckpt_path}")
#         ckpt = _load_checkpoint(ckpt_path, map_location="cpu")
#         sd = ckpt.get("state_dict", ckpt)

#         missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
#         print(
#             f"[DinoV3ConvNeXt] load_state_dict: "
#             f"missing={len(missing)}, unexpected={len(unexpected)}"
#         )
#         wt_sum = sum(p.detach().abs().mean() for p in self.backbone.parameters())
#         print(f'[DINOv3] post-load weight abs-mean fingerprint: {wt_sum:.3f}')
#         if missing:
#             print("  example missing:", missing[:10])
#         if unexpected:
#             print("  example unexpected:", unexpected[:10])

#     def forward(self, x):
#         # 1) 取中间层特征
#         feats = self.backbone.get_intermediate_layers(
#             x,
#             self.out_indices,
#             reshape=True,
#             return_class_token=False,
#         )  # list of (N, C_i, H_i, W_i)

#         # 2) 映射到统一通道数
#         outs = []
#         for conv, f in zip(self.lateral_convs, feats):
#             outs.append(conv(f))

#         # # 3) 返回 tuple 给 FPN 使用
#         # for feat, cls_token in feats:
#         #     outs.append(feat)   # 真正的 (N, C, H, W)
#         return tuple(outs)


# if __name__ == "__main__":
#     dinov3 = DinoV3ConvNeXt(
#         model="dinov3_convnext_base",
#         weight_path="/NAS/tangkun/dinoOfficial/weights/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth",
#         out_indices=(0, 1, 2, 3),
#         out_channels=256,
#         freeze=False,
#     )
#     print([y.shape for y in dinov3(torch.randn(1, 3, 1024, 1024))])
import torch
import torch.nn as nn
from mmengine.runner.checkpoint import _load_checkpoint
from mmengine.model import BaseModule
from mmengine.logging import print_log
from mmdet.registry import MODELS

# 默认路径保持不变
repo_dir_default = "/data/tangkun/project/dinov3/dinov3/"
model_default = "dinov3_convnext_small"
weight_path_default = "/NAS/tangkun/dinoOfficial/weights/dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth"


@MODELS.register_module()
class DinoV3ConvNeXt(BaseModule):
    """
    DINOv3 ConvNeXt backbone wrapper.
    输出原始的多尺度特征，不进行通道映射。
    """

    def __init__(
        self,
        repo_dir: str = repo_dir_default,
        model: str = model_default,
        weight_path: str = weight_path_default,
        out_indices=(0, 1, 2, 3),
        freeze: bool = False,
        init_cfg=None,
        **kwargs,
    ):
        # 1. 如果没有传 init_cfg，且有 weight_path，自动构建 init_cfg
        # 这样能触发 MMEngine 调用 init_weights
        if init_cfg is None and weight_path:
            init_cfg = dict(type="Pretrained", checkpoint=weight_path)
        
        super().__init__(init_cfg=init_cfg)

        self.repo_dir = repo_dir
        self.model = model
        self.weight_path = weight_path  # 保存下来，用于在 init_weights 做对比
        self.out_indices = tuple(out_indices)

        # 2. 加载 dinov3 convnext 主干 (这里已经发生了第一次权重加载)
        # source="local" 表示从本地 repo_dir 加载 hubconf.py
        self.backbone = torch.hub.load(
            self.repo_dir,
            self.model,
            source="local",
            weights=weight_path,
            **kwargs
        )

        # 3. 可选：冻结主干参数
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def init_weights(self):
        """
        重写 init_weights 以确保安全，并输出验证日志。
        """
        # 如果没有配置 init_cfg，说明不需要加载额外权重
        if not self.init_cfg:
            return

        ckpt_path = self.init_cfg.get("checkpoint")
        if not ckpt_path:
            return

        # --- 核心优化逻辑 ---
        # 如果 init_cfg 指定的路径与 __init__ 中 torch.hub 加载的路径一致
        # 我们就跳过第二次加载，只打印“指纹”进行验证
        if ckpt_path == self.weight_path:
            print_log(f"\n[DinoV3] Checkpoint match detected: {ckpt_path}", logger='current')
            
            # 计算权重的绝对值均值作为“指纹”，用于肉眼验证权重是否加载成功
            with torch.no_grad():
                wt_sum = sum(p.detach().abs().mean() for p in self.backbone.parameters())
            
            print_log(f" -> [Skipping Reload] Weights already loaded via torch.hub in __init__.", logger='current')
            print_log(f" -> [Verification] Model weight fingerprint (abs-mean): {wt_sum:.4f}\n", logger='current')
            return

        # --- 如果路径不一致（例如换了新的微调权重），则强制重新加载 ---
        print_log(f"\n[DinoV3] Loading CUSTOM checkpoint from: {ckpt_path}", logger='current')
        ckpt = _load_checkpoint(ckpt_path, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)

        # 加载权重，允许非严格匹配（因为分类头等部分可能不匹配）
        missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        
        print_log(
            f"[DinoV3] load_state_dict result: "
            f"missing={len(missing)}, unexpected={len(unexpected)}", 
            logger='current'
        )
        if missing:
            print_log(f"  example missing: {missing[:5]}", logger='current')
        if unexpected:
            print_log(f"  example unexpected: {unexpected[:5]}", logger='current')

    def forward(self, x):
        # 1) 取中间层特征
        feats = self.backbone.get_intermediate_layers(
            x,
            self.out_indices,
            reshape=True,
            return_class_token=False,
        )  # 返回的是 list of (N, C_i, H_i, W_i)

        # 2) MMDetection 要求 Backbone 返回 tuple
        return tuple(feats)


if __name__ == "__main__":
    # 测试代码
    # 注意：这里不需要传 out_channels 了
    dinov3 = DinoV3ConvNeXt(
        model="dinov3_convnext_base",
        weight_path="/NAS/tangkun/dinoOfficial/weights/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth",
        out_indices=(0, 1, 2, 3),
        freeze=False,
    )
    
    # 模拟一次初始化调用，查看打印输出
    dinov3.init_weights()
    
    # 打印输出形状，验证是否为原始通道数
    x = torch.randn(1, 3, 512, 512)
    outs = dinov3(x)
    print("\nOutput Shapes (should be raw backbone channels):")
    for i, out in enumerate(outs):
        print(f"Level {i}: {out.shape}")
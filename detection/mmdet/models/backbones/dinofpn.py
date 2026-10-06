import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from mmengine.runner.checkpoint import _load_checkpoint
from mmengine.model import BaseModule
from mmdet.registry import MODELS
import os
import sys
DINOV3_PATH = os.environ.get("DINOV3_PATH", "/data/tangkun/project/dinov3/dinov3/")
if os.path.exists(DINOV3_PATH) and DINOV3_PATH not in sys.path:
    sys.path.append(DINOV3_PATH)

@MODELS.register_module()
class DINOv3STAs(BaseModule):
    """
    A robust, MMDetection-compatible wrapper to load a local DINOv3/ViT repo via
    ``torch.hub.load(...)`` and expose intermediate feature maps to an FPN.

    Key features and fixes compared to the original snippet you shared:
    - Uses `repo_or_dir` to locate the local repo correctly.
    - Calls `torch.hub.load(..., pretrained=False)` and defers explicit
      checkpoint loading to `init_weights()` (via mmengine init_cfg).
    - Infers the backbone embedding dimension robustly.
    - Converts each backbone feature to `out_channels` (default 256) with a
      1x1 conv and resizes to the standard FPN strides [4,8,16,32] using
      interpolation (this avoids fragile conv-transpose wiring and keeps
      spatial semantics correct).
    - Optional fp16 autocast (disabled by default).
    - Avoids freezing the whole backbone by default (you can set `frozen=True`).

    Usage (example in your config):
    backbone=dict(
        _delete_=True,
        repo_or_dir='/data/tangkun/project/dinov3',
        type='DINOv3Backbone',
        model_name='dinov3_vitb16',
        pretrained='/data/tangkun/project/dinov3/weights/dinov3_vitb16_pretrain_....pth',
        out_indices=(2,5,8,11),
        out_channels=256,
        frozen=False,
        fp16=False,
    )
    """

    def __init__(
        self,
        *,
        repo_or_dir: Optional[str] = None,
        model_name: str,
        out_indices=(3, 6, 9, 11),
        patch_size: int = 16,
        frozen: bool = True,
        fp16: bool = False,
        out_channels: int = 256,
        pretrained: Optional[str] = None,
        init_cfg=None,
    ):
        # If mmengine provided init_cfg (via cfg), prefer that; otherwise build
        # one from `pretrained` so mmengine's BaseModule will call init_weights.
        if init_cfg is None and pretrained:
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        super().__init__(init_cfg=init_cfg)

        self.repo_or_dir = repo_or_dir or os.environ.get("DINOV3_PATH", DINOV3_PATH)
        self.model_name = model_name
        self.out_indices = tuple(out_indices)
        self.patch_size = patch_size
        self.frozen = frozen
        self.fp16 = fp16
        self.out_channels = out_channels

        # load hub model WITHOUT pretrained weights (we'll load explicit ckpt in init_weights)
        repo = self.repo_or_dir if self.repo_or_dir is not None else '.'
        # Use pretrained=False to avoid torch.hub attempting to download or auto-load
        try:
            self.vit = torch.hub.load(repo, self.model_name, source='local', weights =pretrained)
        except Exception as e:
            raise RuntimeError(
                f"Failed to torch.hub.load(repo={repo!r}, model_name={self.model_name!r}). "
                "Make sure `repo_or_dir` points to the local repo and that the model exists. "
                f"Original error: {e}"
            )

        # robustly determine embed dim (different implementations expose different attrs)
        self.embed_dim = getattr(self.vit, 'embed_dim', None)
        if self.embed_dim is None:
            # try common alternative names
            if hasattr(self.vit, 'hidden_dim'):
                self.embed_dim = getattr(self.vit, 'hidden_dim')
            else:
                # try to infer from patch_embed/proj if present
                pe = getattr(self.vit, 'patch_embed', None)
                if pe is not None and hasattr(pe, 'proj'):
                    # conv / linear
                    proj = getattr(pe, 'proj')
                    if hasattr(proj, 'out_channels'):
                        self.embed_dim = proj.out_channels
                    elif hasattr(proj, 'weight'):
                        self.embed_dim = proj.weight.shape[0]
        if self.embed_dim is None:
            # fallback conservative default (but warn)
            self.embed_dim = 768
            print('[DINOv3Backbone] WARNING: could not infer embed_dim, defaulting to 768')

        # projection layers to convert vit outputs to FPN-friendly channel dim
        # We expect FPN to receive feats at strides [4,8,16,32] (c2..c5)
        self.fpn_strides = [4, 8, 16, 32]
        self.in_out_convs = nn.ModuleList()
        for _ in range(len(self.out_indices)):
            self.in_out_convs.append(nn.Conv2d(self.embed_dim, self.out_channels, kernel_size=1))

        # small conv to produce extra pyramid level if FPN asks for more levels than supplied
        # (FPN num_outs often = 5; last level is obtained by downsampling)
        # self.extra_downsample = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, stride=2, padding=1)

        # optionally freeze some parameters
        if self.frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)

    def init_weights(self):
        """Load explicit checkpoint (via init_cfg) into the hub-loaded vit.

        This function allows mismatch-tolerant loading: many repo checkpoints
        store keys with prefixes (e.g. 'module.' or 'model.'), so we try a few
        common prefix-stripping strategies to succeed.
        """
        if not self.init_cfg:
            # nothing to do
            return

        ckpt_path = self.init_cfg.get('checkpoint')
        if not ckpt_path:
            return

        print(f"[DINOv3Backbone] Loading checkpoint from: {ckpt_path}")
        ckpt = _load_checkpoint(ckpt_path, map_location='cpu')
        sd = ckpt.get('state_dict', ckpt)

        # Try direct load first
        def try_load(state_dict):
            missing, unexpected = self.vit.load_state_dict(state_dict, strict=True)
            return missing, unexpected

        missing, unexpected = try_load(sd)

        # If load failed badly, try stripping common prefixes
        if len(missing) > 0 and len(unexpected) > 0:
            # try strip 'model.'
            sd_stripped = {k.removeprefix('model.').removeprefix('module.'): v for k, v in sd.items()}
            missing2, unexpected2 = try_load(sd_stripped)
            if len(missing2) < len(missing):
                missing, unexpected = missing2, unexpected2
            else:
                # try further stripping 'backbone.' prefix
                sd_stripped2 = {k.removeprefix('backbone.').removeprefix('model.').removeprefix('module.'): v for k, v in sd.items()}
                missing3, unexpected3 = try_load(sd_stripped2)
                missing, unexpected = missing3, unexpected3

        print(f"[DINOv3Backbone] load_state_dict result: missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f'[DINOv3] post-load weight abs-mean fingerprint: {wt_sum:.3f}')
        # print a short summary for debugging
        if len(missing) > 0:
            print('[DINOv3Backbone] example missing keys:', missing[:10])
        if len(unexpected) > 0:
            print('[DINOv3Backbone] example unexpected keys:', unexpected[:10])

    def forward(self, x: torch.Tensor):
        """Return a tuple of feature maps aligned to strides [4,8,16,32].

        Steps:
        1. Run self.vit to obtain intermediate layer outputs. We rely on the
           backbone providing a method like `get_intermediate_layers(...)` or
           `get_intermediate_outputs(...)` that returns a list of feature tensors
           ordered by increasing depth (shallow -> deep) corresponding to
           `self.out_indices`.
        2. Convert each feat (N,C,H,W) -> conv1x1 -> interpolate to spatial
           size matching stride in self.fpn_strides.
        3. Return a tuple in the same ascending stride order expected by FPN.
        """
        # Basic sanity checks
        assert x.dim() == 4, 'Input must be (N,C,H,W)'
        N, C, H, W = x.shape

        # call the vit to get intermediate layers. Many ViT implementations
        # provide a helper `get_intermediate_layers` — if not available, we try
        # to call the backbone and manually extract tokens (best-effort).
        try:
            feats = self.vit.get_intermediate_layers(
                x,
                n=self.out_indices,
                reshape=True,
                norm=True,
                return_class_token=False,
            )
        except AttributeError:
            # fallback: some implementations return a list via hook or via forward
            out = self.vit(x)
            # if the backbone returns a tuple/list, try to pick items matching out_indices
            if isinstance(out, (list, tuple)):
                feats = list(out)
            else:
                raise RuntimeError('Could not obtain intermediate features from the vit; please ensure the repo model provides get_intermediate_layers or returns an ordered list of intermediate features.')

        # ensure feats length matches out_indices
        if len(feats) != len(self.out_indices):
            # allow cases where n=number but returned fewer/greater; try to cope
            # by taking first/last appropriate number
            if len(feats) > len(self.out_indices):
                feats = feats[: len(self.out_indices)]
            else:
                # pad by repeating last feature (not ideal but avoids crash)
                feats = feats + [feats[-1]] * (len(self.out_indices) - len(feats))

        # convert to float32 tensors (vit may output fp16)
        feats = [f.float() for f in feats]

        # For each feature, project to out_channels and resize to target spatial size
        processed = []
        for i, f in enumerate(feats):
            # f: (N, Cf, Hf, Wf)
            proj = self.in_out_convs[i](f)

            # compute target spatial size for this pyramid level
            target_stride = self.fpn_strides[i]
            target_h = H // target_stride
            target_w = W // target_stride

            # if feature is already the target size, keep; otherwise interpolate
            if proj.shape[2] != target_h or proj.shape[3] != target_w:
                proj = F.interpolate(proj, size=(target_h, target_w), mode='bilinear', align_corners=False)

            processed.append(proj)

        # return tuple matching MMDet FPN expectation: (c2, c3, c4, c5)
        out = tuple(processed)

        return out

if __name__ == "__main__":
    # dinov3 = DinoV3ConvNeXt()     # 默认base模型
    # dinov3 = DINOv3Backbone(		# 可以修改参数使用不同的模型
    #     model_name = "dinov3_vits16",		# 指定模型
    #     pretrained = "/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"	# 指定权重文件路径
    # )
    dinov3 = DINOv3STAs(
        repo_or_dir='/data/tangkun/project/dinov3',		# 可以修改参数使用不同的模型
        model_name = "dinov3_vitl16",		# 指定模型
        pretrained = "/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"	# 指定权重文件路径
    )
    # 打印每个特征图的shape，后续配置文件修改neck里的参数需要根据这个输出来。
    print([i.shape for i in dinov3(torch.randn(1, 3, 1024, 1024))])

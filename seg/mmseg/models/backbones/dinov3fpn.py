import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmengine.runner.checkpoint import _load_checkpoint
from mmseg.registry import MODELS

# Optional local repo hint; keep it for backward compatibility
DINOV3_PATH = "/data/tangkun/project/dinov3/"
if DINOV3_PATH not in sys.path:
    sys.path.append(DINOV3_PATH)


@MODELS.register_module()
class DINOv3STAs(BaseModule):
    """DINOv3 ViT wrapper that exposes multi-scale features for FPN/segmentation.

    - Loads a local dinov3 repo via torch.hub (no implicit download).
    - Uses init_cfg/pretrained to load weights in init_weights.
    - Projects intermediate ViT features to FPN-friendly channels.
    - Returns a tuple aligned to strides ~[4, 8, 16, 32].
    """

    def __init__(
        self,
        *,
        repo_or_dir: str = "/data/tangkun/project/dinov3",
        model_name: str = "dinov3_vitb16",
        out_indices=(3, 6, 9, 11),
        patch_size: int = 16,
        frozen: bool = True,
        fp16: bool = False,
        out_channels: int = 256,
        pretrained: str | None = None,
        init_cfg=None,
    ):
        # let mmengine load weights via init_cfg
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

        repo = self.repo_or_dir if self.repo_or_dir is not None else '.'
        try:
            # explicit pretrained=False avoids hub download; init_weights handles ckpt
            self.vit = torch.hub.load(repo, self.model_name, source='local', pretrained=False)
        except Exception as e:
            raise RuntimeError(
                f"Failed to torch.hub.load(repo={repo!r}, model_name={self.model_name!r}). "
                "Make sure `repo_or_dir` points to the local repo and that the model exists. "
                f"Original error: {e}"
            )

        # determine embed dim
        self.embed_dim = getattr(self.vit, 'embed_dim', None)
        if self.embed_dim is None:
            if hasattr(self.vit, 'hidden_dim'):
                self.embed_dim = getattr(self.vit, 'hidden_dim')
            else:
                pe = getattr(self.vit, 'patch_embed', None)
                if pe is not None and hasattr(pe, 'proj'):
                    proj = getattr(pe, 'proj')
                    if hasattr(proj, 'out_channels'):
                        self.embed_dim = proj.out_channels
                    elif hasattr(proj, 'weight'):
                        self.embed_dim = proj.weight.shape[0]
        if self.embed_dim is None:
            self.embed_dim = 768
            print('[DINOv3Backbone] WARNING: could not infer embed_dim, defaulting to 768')

        # build 1x1 projections for each requested feature
        base_stride = 4
        self.fpn_strides = [base_stride * (2 ** i) for i in range(len(self.out_indices))]
        self.in_out_convs = nn.ModuleList()
        for _ in range(len(self.out_indices)):
            self.in_out_convs.append(nn.Conv2d(self.embed_dim, self.out_channels, kernel_size=1))

        if self.frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)

    def init_weights(self):
        """Load explicit checkpoint (via init_cfg) into the hub-loaded vit."""
        if not self.init_cfg:
            return

        ckpt_path = self.init_cfg.get('checkpoint')
        if not ckpt_path:
            return

        print(f"[DINOv3Backbone] Loading checkpoint from: {ckpt_path}")
        ckpt = _load_checkpoint(ckpt_path, map_location='cpu')
        sd = ckpt.get('state_dict', ckpt)

        def try_load(state_dict):
            missing, unexpected = self.vit.load_state_dict(state_dict, strict=True)
            return missing, unexpected

        missing, unexpected = try_load(sd)

        if len(missing) > 0 and len(unexpected) > 0:
            sd_stripped = {k.removeprefix('model.').removeprefix('module.'): v for k, v in sd.items()}
            missing2, unexpected2 = try_load(sd_stripped)
            if len(missing2) < len(missing):
                missing, unexpected = missing2, unexpected2
            else:
                sd_stripped2 = {k.removeprefix('backbone.').removeprefix('model.').removeprefix('module.'): v for k, v in sd.items()}
                missing3, unexpected3 = try_load(sd_stripped2)
                missing, unexpected = missing3, unexpected3

        print(f"[DINOv3Backbone] load_state_dict result: missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f'[DINOv3] post-load weight abs-mean fingerprint: {wt_sum:.3f}')
        if len(missing) > 0:
            print('[DINOv3Backbone] example missing keys:', missing[:10])
        if len(unexpected) > 0:
            print('[DINOv3Backbone] example unexpected keys:', unexpected[:10])

    def forward(self, x: torch.Tensor):
        """Return a tuple of feature maps aligned to strides ~[4, 8, 16, 32]."""
        assert x.dim() == 4, 'Input must be (N,C,H,W)'
        N, C, H, W = x.shape

        try:
            # Some impls accept n=len(out_indices), some accept list for n
            try_n = self.out_indices if isinstance(self.out_indices, int) else len(self.out_indices)
            feats = self.vit.get_intermediate_layers(
                x,
                n=try_n,
                reshape=True,
                norm=True,
                return_class_token=False,
            )
        except TypeError:
            # fallback: pass indices directly if signature differs
            feats = self.vit.get_intermediate_layers(
                x,
                self.out_indices,
                reshape=True,
                norm=True,
                return_class_token=False,
            )
        except AttributeError:
            out = self.vit(x)
            if isinstance(out, (list, tuple)):
                feats = list(out)
            else:
                raise RuntimeError('Backbone must expose get_intermediate_layers or return a list/tuple of features')

        if len(feats) != len(self.out_indices):
            if len(feats) > len(self.out_indices):
                feats = feats[: len(self.out_indices)]
            else:
                feats = feats + [feats[-1]] * (len(self.out_indices) - len(feats))

        feats = [f.float() for f in feats]

        processed = []
        for i, f in enumerate(feats):
            proj = self.in_out_convs[i](f)
            target_stride = self.fpn_strides[i]
            target_h = H // target_stride
            target_w = W // target_stride
            if proj.shape[2] != target_h or proj.shape[3] != target_w:
                proj = F.interpolate(proj, size=(target_h, target_w), mode='bilinear', align_corners=False)
            processed.append(proj)

        return tuple(processed)


if __name__ == "__main__":
    # dinov3 = DINOv3STAs(
    #     repo_or_dir='/data/tangkun/project/dinov3',
    #     model_name='dinov3_vitl16',
    #     pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
    # )
    # print([i.shape for i in dinov3(torch.randn(1, 3, 1024, 1024))])
    # dinov3.init_weights()
    dinov3 = DINOv3STAs(
        repo_or_dir='/data/tangkun/project/dinov3',
        model_name='dinov3_vits16',
        out_indices=(3, 6, 9, 11),
        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    )
    print([i.shape for i in dinov3(torch.randn(1, 3, 1024, 1024))])
    dinov3.init_weights()
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast  # 替代 torch.cuda.amp.autocast（不改也行）

from mmengine.model import BaseModule
from mmengine.runner.checkpoint import _load_checkpoint

# 你工程里可能在 mmseg 或 mmdet 里用这个 backbone：
# - mmseg：from mmseg.registry import MODELS
# - mmdet：from mmdet.registry import MODELS
# 为了“不改名字且通用”，这里做兼容导入（名字不变）。
try:
    from mmseg.registry import MODELS
except Exception:
    from mmdet.registry import MODELS


# Optional local repo hint; keep it for backward compatibility
DINOV3_PATH = "/data/tangkun/project/dinov3/"
if DINOV3_PATH not in sys.path:
    sys.path.append(DINOV3_PATH)


# -------------------------
# LoRA
# -------------------------
class LoRALinear(nn.Linear):
    """
    Drop-in replacement for nn.Linear:
    - 保持原有 weight/bias 名称不变（兼容预训练权重键）
    - 新增 lora_A / lora_B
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


def inject_lora_by_name(model: nn.Module, target_keywords, r=8, alpha=16, dropout=0.0):
    """
    非递归遍历，按 module full_name 命中关键词替换 Linear -> LoRALinear。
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
                    new.load_from_linear(child)

                    # 冻结 base weight/bias，只训练 LoRA
                    new.weight.requires_grad_(False)
                    if new.bias is not None:
                        new.bias.requires_grad_(False)

                    parent._modules[child_name] = new
                    replaced += 1
                    continue

            stack.append((full_name, child))

    return replaced


def mark_only_lora_trainable(model: nn.Module):
    """把 lora_A/lora_B 打开训练。"""
    for m in model.modules():
        if isinstance(m, LoRALinear):
            if m.lora_A is not None:
                m.lora_A.requires_grad_(True)
            if m.lora_B is not None:
                m.lora_B.requires_grad_(True)


# -------------------------
#  Backbone (名字不变：DINOv3STAsLoRA)
#  仅修改：去掉 embed_dim -> out_channels 的投影降维
# -------------------------
@MODELS.register_module()
class DINOv3STAsLoRA(BaseModule):
    """
    DINOv3 ViT wrapper (LoRA) that exposes multi-scale features for FPN/seg/det.

    与你原 LoRA 版本保持一致，只改一点：
    - 不再用 1x1 conv 把 embed_dim 投影到 out_channels（不降维）
    - 输出通道保持 embed_dim（vitl=1024 / vitb=768）
    - 仍然对齐 stride ~ [4, 8, 16, 32]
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
        out_channels: int = 256,  # 为了不改签名保留，但本版本不会用于降维
        pretrained: str | None = None,
        lora: dict | None = None,
        init_cfg=None,
    ):
        if init_cfg is None and pretrained:
            init_cfg = dict(type="Pretrained", checkpoint=pretrained)
        super().__init__(init_cfg=init_cfg)

        self.repo_or_dir = repo_or_dir
        self.model_name = model_name
        self.out_indices = tuple(out_indices)
        self.patch_size = patch_size
        self.frozen = frozen
        self.fp16 = fp16

        # 保留参数但不用于降维（不改你的旧 config）
        self.user_out_channels = out_channels

        self.lora_cfg = lora or None
        self._lora_injected = False

        repo = self.repo_or_dir if self.repo_or_dir is not None else "."
        try:
            self.vit = torch.hub.load(repo, self.model_name, source="local", pretrained=pretrained)
        except Exception as e:
            raise RuntimeError(
                f"Failed to torch.hub.load(repo={repo!r}, model_name={self.model_name!r}). "
                f"Original error: {e}"
            )

        # infer embed dim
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
            print("[DINOv3STAsLoRA] WARNING: could not infer embed_dim, defaulting to 768")

        # 关键：不降维 → 输出通道就是 embed_dim
        # 为了兼容 mmdet FPN 读取 in_channels，这里提供 out_channels 列表
        self.out_channels = [self.embed_dim] * len(self.out_indices)

        # stride 对齐
        base_stride = 4
        self.fpn_strides = [base_stride * (2 ** i) for i in range(len(self.out_indices))]

        # 1) LoRA 注入（必须在 init_weights 前）
        self._inject_lora_if_needed()

        # 2) 冻结策略：冻结 base 后，打开 LoRA
        self._apply_freeze_policy()

    def _inject_lora_if_needed(self):
        if self._lora_injected or (self.lora_cfg is None):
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

    def _apply_freeze_policy(self):
        if self.frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)

        # reopen LoRA
        if self.lora_cfg is not None:
            mark_only_lora_trainable(self.vit)

    def init_weights(self):
        """加载 checkpoint（strict=False 兼容新增 lora_* keys）。"""
        if not self.init_cfg:
            self._apply_freeze_policy()
            return

        ckpt_path = self.init_cfg.get("checkpoint", None)
        if not ckpt_path:
            self._apply_freeze_policy()
            return

        print(f"[DINOv3STAsLoRA] Loading checkpoint from: {ckpt_path}")
        ckpt = _load_checkpoint(ckpt_path, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
        
        candidates = [sd]
        candidates.append({k.removeprefix("model.").removeprefix("module."): v for k, v in sd.items()})
        candidates.append({k.removeprefix("backbone.").removeprefix("model.").removeprefix("module."): v for k, v in sd.items()})

        best_missing = None
        best_unexpected = None
        for cand in candidates:
            missing, unexpected = self.vit.load_state_dict(cand, strict=False)
            if best_missing is None or len(missing) < len(best_missing):
                best_missing, best_unexpected = missing, unexpected

        print(f"[DINOv3STAsLoRA] load_state_dict(strict=False): "
              f"missing={len(best_missing)}, unexpected={len(best_unexpected)}")
        if len(best_missing) > 0:
            print("[DINOv3STAsLoRA] example missing keys:", best_missing[:10])
        if len(best_unexpected) > 0:
            print("[DINOv3STAsLoRA] example unexpected keys:", best_unexpected[:10])
        wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
        print(f'[DINOv3] post-load weight abs-mean fingerprint: {wt_sum:.3f}')
        self._apply_freeze_policy()

    def forward(self, x: torch.Tensor):
        """Return a tuple of feature maps aligned to strides ~[4, 8, 16, 32]. 通道=embed_dim（不降维）"""
        assert x.dim() == 4, "Input must be (N,C,H,W)"
        N, C, H, W = x.shape

        with autocast("cuda", enabled=self.fp16, dtype=torch.float16):
            try:
                try_n = self.out_indices if isinstance(self.out_indices, int) else len(self.out_indices)
                feats = self.vit.get_intermediate_layers(
                    x,
                    n=try_n,
                    reshape=True,
                    norm=True,
                    return_class_token=False,
                )
            except TypeError:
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
                    raise RuntimeError("Backbone must expose get_intermediate_layers or return a list/tuple of features")

        if len(feats) != len(self.out_indices):
            if len(feats) > len(self.out_indices):
                feats = feats[: len(self.out_indices)]
            else:
                feats = feats + [feats[-1]] * (len(self.out_indices) - len(feats))

        feats = [f.float() for f in feats]

        processed = []
        for i, f in enumerate(feats):
            # 关键：不做通道投影，直接用 embed_dim
            target_stride = self.fpn_strides[i]
            target_h = H // target_stride
            target_w = W // target_stride
            if f.shape[2] != target_h or f.shape[3] != target_w:
                f = F.interpolate(f, size=(target_h, target_w), mode="bilinear", align_corners=False)
            processed.append(f)

        return tuple(processed)


if __name__ == "__main__":
    # dinov3 = DINOv3STAsLoRA(
    #     repo_or_dir="/data/tangkun/project/dinov3",
    #     model_name="dinov3_vitl16",
    #     pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    #     out_indices=(7, 11, 15, 23),
    #     frozen=True,
    #     fp16=False,
    #     out_channels=256,  # 仍可传，但此版本不用于降维
    #     lora=dict(r=8, alpha=16, dropout=0.05, target_keywords=["qkv", "proj", "fc1", "fc2"]),
    # )
    dinov3 = DINOv3STAsLoRA(
        repo_or_dir="/data/tangkun/project/dinov3",
        model_name="dinov3_vits16",
        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
        out_indices=(3, 6, 9, 11),
        frozen=True,
        fp16=False,
        out_channels=256,  # 仍可传，但此版本不用于降维
        lora=dict(r=8, alpha=16, dropout=0.05, target_keywords=["qkv", "proj", "fc1", "fc2"]),
    )
    dinov3.init_weights()
    x = torch.randn(1, 3, 1024, 1024)
    y = dinov3(x)
    print([t.shape for t in y], "embed_dim=", dinov3.embed_dim)
    trainable = [n for n, p in dinov3.named_parameters() if p.requires_grad]
    print("Trainable tensors:", len(trainable))
    print("First 30 trainable:", trainable[:30])

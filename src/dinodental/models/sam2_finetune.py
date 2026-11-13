"""SAM 2.1 Tiny (Ultralytics SAM2Model) fine-tuning, LoRA, loss, and checkpoint utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

SAM2_PIXEL_MEAN: tuple[float, float, float] = (123.675, 116.28, 103.53)
SAM2_PIXEL_STD: tuple[float, float, float] = (58.395, 57.12, 57.375)

_KNOWN_SAM_SUFFIXES = (
    "sam_h.pt",
    "sam_l.pt",
    "sam_b.pt",
    "mobile_sam.pt",
    "sam2_t.pt",
    "sam2_s.pt",
    "sam2_b.pt",
    "sam2_l.pt",
    "sam2.1_t.pt",
    "sam2.1_s.pt",
    "sam2.1_b.pt",
    "sam2.1_l.pt",
)


class LoRALinear(nn.Module):
    """Pure-PyTorch low-rank adapter wrapping an existing frozen nn.Linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {r}")
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + delta

    def merged_weight(self) -> torch.Tensor:
        with torch.no_grad():
            delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            return self.base_layer.weight.detach().float() + delta

    def merge(self) -> nn.Linear:
        """Collapse LoRA update back into a standalone nn.Linear."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.base_layer.bias is not None),
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.merged_weight().to(dtype=merged.weight.dtype))
            if self.base_layer.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base_layer.bias.detach())
        return merged


def inject_hiera_lora(
    sam2_model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_attrs: tuple[str, ...] = ("qkv", "proj"),
) -> list[str]:
    """Inject LoRALinear into MultiScaleAttention projections inside Hiera image_encoder.trunk."""
    trunk = sam2_model.image_encoder.trunk
    replaced: list[str] = []
    for mod_name, mod in trunk.named_modules():
        if type(mod).__name__ != "MultiScaleAttention":
            continue
        for attr in target_attrs:
            child = getattr(mod, attr, None)
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                setattr(mod, attr, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced.append(f"image_encoder.trunk.{mod_name}.{attr}")
    return replaced


def merge_hiera_lora(sam2_model: nn.Module) -> int:
    """Merge all LoRALinear modules in-place back into plain nn.Linear layers."""
    count = 0
    for parent in sam2_model.modules():
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge())
                count += 1
    return count


def export_merged_state_dict(sam2_model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a clean CPU state_dict with any LoRALinear folded into standard Linear keys."""
    lora_prefixes: dict[str, LoRALinear] = {
        name: mod for name, mod in sam2_model.named_modules() if isinstance(mod, LoRALinear)
    }
    raw_sd = sam2_model.state_dict()
    if not lora_prefixes:
        return {k: v.detach().cpu().clone() for k, v in raw_sd.items()}

    out: dict[str, torch.Tensor] = {}
    handled: set[str] = set()
    for prefix, lora_mod in lora_prefixes.items():
        w_key = f"{prefix}.base_layer.weight"
        b_key = f"{prefix}.base_layer.bias"
        a_key = f"{prefix}.lora_A"
        b_lora_key = f"{prefix}.lora_B"
        handled.update({w_key, b_key, a_key, b_lora_key})
        out[f"{prefix}.weight"] = lora_mod.merged_weight().to(dtype=lora_mod.base_layer.weight.dtype).cpu()
        if lora_mod.base_layer.bias is not None:
            out[f"{prefix}.bias"] = lora_mod.base_layer.bias.detach().cpu().clone()

    for k, v in raw_sd.items():
        if k not in handled:
            out[k] = v.detach().cpu().clone()
    return out


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    lower = name.lower()
    return param.ndim < 2 or lower.endswith(".bias") or "norm" in lower or "embed" in lower


def configure_sam2_trainable_params(
    sam2_model: nn.Module,
    encoder_mode: str = "lora",
    base_lr: float = 1e-4,
    encoder_lr_scale: float | None = None,
    weight_decay: float = 1e-4,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
) -> dict[str, Any]:
    """Configure SAM2Model trainable sub-modules and optimizer parameter groups.

    Video memory modules remain frozen; FpnNeck, sam_prompt_encoder, and sam_mask_decoder
    are always trained; image_encoder.trunk is either frozen, LoRA-adapted, or low-LR.
    """
    if encoder_mode not in {"freeze", "lora", "full_low_lr"}:
        raise ValueError(f"Unsupported encoder_mode={encoder_mode!r}; expected 'freeze', 'lora', or 'full_low_lr'")

    if encoder_lr_scale is None:
        encoder_lr_scale = 0.5 if encoder_mode == "lora" else 0.1

    lora_layers: list[str] = []
    if encoder_mode == "lora":
        lora_layers = inject_hiera_lora(sam2_model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

    for p in sam2_model.parameters():
        p.requires_grad_(False)

    # Always unfreeze image-segmentation prompt/mask heads and FPN neck
    trainable_roots = [
        ("image_encoder.neck", sam2_model.image_encoder.neck),
        ("sam_prompt_encoder", sam2_model.sam_prompt_encoder),
        ("sam_mask_decoder", sam2_model.sam_mask_decoder),
    ]
    for _, root_mod in trainable_roots:
        for p in root_mod.parameters():
            p.requires_grad_(True)

    enc_params: list[tuple[str, nn.Parameter]] = []
    if encoder_mode == "lora":
        for name, mod in sam2_model.named_modules():
            if isinstance(mod, LoRALinear):
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
                enc_params.append((f"{name}.lora_A", mod.lora_A))
                enc_params.append((f"{name}.lora_B", mod.lora_B))
    elif encoder_mode == "full_low_lr":
        for name, p in sam2_model.image_encoder.trunk.named_parameters():
            p.requires_grad_(True)
            enc_params.append((f"image_encoder.trunk.{name}", p))

    dec_decay, dec_no_decay = [], []
    seen_ids: set[int] = set()
    for root_name, root_mod in trainable_roots:
        for name, p in root_mod.named_parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            full_name = f"{root_name}.{name}"
            if _is_no_decay_param(full_name, p):
                dec_no_decay.append(p)
            else:
                dec_decay.append(p)

    enc_decay, enc_no_decay = [], []
    for name, p in enc_params:
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if _is_no_decay_param(name, p):
            enc_no_decay.append(p)
        else:
            enc_decay.append(p)

    param_groups = []
    if dec_decay:
        param_groups.append({"params": dec_decay, "lr": base_lr, "weight_decay": weight_decay})
    if dec_no_decay:
        param_groups.append({"params": dec_no_decay, "lr": base_lr, "weight_decay": 0.0})
    enc_lr = base_lr * float(encoder_lr_scale)
    if enc_decay:
        param_groups.append({"params": enc_decay, "lr": enc_lr, "weight_decay": weight_decay})
    if enc_no_decay:
        param_groups.append({"params": enc_no_decay, "lr": enc_lr, "weight_decay": 0.0})

    trainable_params = sum(p.numel() for p in sam2_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in sam2_model.parameters())
    return {
        "param_groups": param_groups,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "lora_layers": lora_layers,
        "encoder_lr": enc_lr,
    }


def forward_sam2_train_batch(
    sam2_model: nn.Module,
    images_bchw: torch.Tensor,
    boxes_list_1024: Sequence[torch.Tensor],
    mask_out_size: int | None = 512,
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """Differentiable single-image SAM2 forward pass over a batch of images and box prompts.

    Args:
        sam2_model: Ultralytics SAM2Model operating on normalized BCHW images.
        images_bchw: Normalized float tensor ``(B, 3, H, W)`` (typically ``1024x1024``).
        boxes_list_1024: Sequence of length ``B``; each item is ``(N_b, 4)`` XYXY boxes
            in ``images_bchw`` pixel space.
        mask_out_size: Target spatial size to bilinearly upsample mask logits to (``None``
            keeps native decoder stride-4 resolution, e.g. ``256x256``).

    Returns:
        List of length ``B`` containing ``(mask_logits_multi, iou_preds_multi)`` with shapes
        ``(N_b, 4, H_out, W_out)`` and ``(N_b, 4)``, or ``None`` when ``N_b == 0``.
    """
    bs, _, img_h, img_w = images_bchw.shape
    backbone_out = sam2_model.forward_image(images_bchw)
    _, vision_feats, _, _ = sam2_model._prepare_backbone_features(backbone_out)
    if getattr(sam2_model, "directly_add_no_mem_embed", False):
        vision_feats[-1] = vision_feats[-1] + sam2_model.no_mem_embed

    stride = getattr(sam2_model, "backbone_stride", 16)
    num_levels = getattr(sam2_model, "num_feature_levels", len(vision_feats))
    all_feat_sizes = [
        (img_h // int(stride * s), img_w // int(stride * s)) for s in (0.25, 0.5, 1.0)
    ]
    feat_sizes = all_feat_sizes[-num_levels:]
    feats = [
        feat.permute(1, 2, 0).view(bs, -1, *fsize)
        for feat, fsize in zip(vision_feats, feat_sizes)
    ]

    dense_pe = sam2_model.sam_prompt_encoder.get_dense_pe()
    use_high_res = bool(getattr(sam2_model, "use_high_res_features_in_sam", False)) and len(feats) >= 3
    outputs: list[tuple[torch.Tensor, torch.Tensor] | None] = []

    for b in range(bs):
        boxes_b = boxes_list_1024[b]
        if boxes_b is None or boxes_b.numel() == 0:
            outputs.append(None)
            continue

        n_inst = boxes_b.shape[0]
        box_pts = boxes_b.to(device=images_bchw.device, dtype=images_bchw.dtype).reshape(n_inst, 2, 2)
        box_labels = (
            torch.tensor([[2, 3]], dtype=torch.int32, device=images_bchw.device)
            .expand(n_inst, -1)
        )
        sparse_emb, dense_emb = sam2_model.sam_prompt_encoder(
            points=(box_pts, box_labels),
            boxes=None,
            masks=None,
        )
        high_res = [f[b : b + 1] for f in feats[:-1]] if use_high_res else None
        img_embed = feats[-1][b : b + 1]

        low_res_multi, iou_pred, _, _ = sam2_model.sam_mask_decoder.predict_masks(
            image_embeddings=img_embed,
            image_pe=dense_pe,
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            repeat_image=(n_inst > 1),
            high_res_features=high_res,
        )
        if mask_out_size is not None and low_res_multi.shape[-1] != mask_out_size:
            low_res_multi = F.interpolate(
                low_res_multi,
                size=(mask_out_size, mask_out_size),
                mode="bilinear",
                align_corners=False,
            )
        outputs.append((low_res_multi, iou_pred))

    return outputs


def _sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    focal_weight = alpha_t * ((1.0 - p_t).clamp(min=0.0, max=1.0) ** gamma)
    return (focal_weight * bce).flatten(1).mean(dim=1)


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits).flatten(1)
    tgt = targets.flatten(1)
    inter = 2.0 * (probs * tgt).sum(dim=1)
    denom = probs.sum(dim=1) + tgt.sum(dim=1)
    return 1.0 - (inter + eps) / (denom + eps)


def _boundary_bce_loss(logits: torch.Tensor, targets: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    pad = kernel_size // 2
    gt_4d = targets.unsqueeze(1)
    dilated = F.max_pool2d(gt_4d, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-gt_4d, kernel_size=kernel_size, stride=1, padding=pad)
    band = (dilated - eroded).squeeze(1).clamp(min=0.0, max=1.0)
    weights = 1.0 + 2.0 * band  # 3x emphasis on boundary pixels, 1x elsewhere
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (bce * weights).flatten(1).mean(dim=1)


def compute_sam2_loss(
    mask_logits_multi: torch.Tensor,
    iou_preds_multi: torch.Tensor,
    target_masks_01: torch.Tensor,
    focal_weight: float = 20.0,
    dice_weight: float = 1.0,
    boundary_weight: float = 0.5,
    iou_weight: float = 1.0,
    aux_multimask_weight: float = 0.25,
    iou_pred_already_sigmoid: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite SAM 2.1 segmentation loss across primary token 0 and auxiliary tokens 1..3."""
    if target_masks_01.shape[-2:] != mask_logits_multi.shape[-2:]:
        target = F.interpolate(
            target_masks_01.unsqueeze(1).float(),
            size=mask_logits_multi.shape[-2:],
            mode="nearest",
        ).squeeze(1)
    else:
        target = target_masks_01.float()

    # Primary mask token 0
    logits_0 = mask_logits_multi[:, 0].float()
    iou_0 = iou_preds_multi[:, 0].float()
    if not iou_pred_already_sigmoid:
        iou_0 = torch.sigmoid(iou_0)

    l_focal = _sigmoid_focal_loss(logits_0, target)
    l_dice = _soft_dice_loss(logits_0, target)
    l_bound = _boundary_bce_loss(logits_0, target)
    primary_seg = focal_weight * l_focal + dice_weight * l_dice + boundary_weight * l_bound

    with torch.no_grad():
        pred_bin = logits_0.detach() > 0.0
        tgt_bin = target > 0.5
        inter = (pred_bin & tgt_bin).flatten(1).sum(dim=1).float()
        union = (pred_bin | tgt_bin).flatten(1).sum(dim=1).float().clamp(min=1.0)
        actual_iou = inter / union
    l_iou = F.mse_loss(iou_0, actual_iou, reduction="none")

    total_per_inst = primary_seg + iou_weight * l_iou

    # Auxiliary oracle supervision on fallback multimask tokens (1..3) used by stability check
    aux_val = 0.0
    if aux_multimask_weight > 0.0 and mask_logits_multi.shape[1] > 1:
        n_multi = mask_logits_multi.shape[1] - 1
        cand_losses = []
        for k in range(1, mask_logits_multi.shape[1]):
            lk = mask_logits_multi[:, k].float()
            cand_losses.append(focal_weight * _sigmoid_focal_loss(lk, target) + dice_weight * _soft_dice_loss(lk, target))
        oracle_multi, best_idx = torch.stack(cand_losses, dim=1).min(dim=1)
        aux_term = aux_multimask_weight * oracle_multi
        total_per_inst = total_per_inst + aux_term
        aux_val = float(aux_term.mean().item())
        _ = n_multi, best_idx

    loss = total_per_inst.mean()
    stats = {
        "loss": float(loss.item()),
        "focal": float(l_focal.mean().item()),
        "dice": float(l_dice.mean().item()),
        "boundary": float(l_bound.mean().item()),
        "iou_mse": float(l_iou.mean().item()),
        "aux": aux_val,
        "mean_pred_iou": float(iou_0.mean().item()),
        "mean_actual_iou": float(actual_iou.mean().item()),
    }
    return loss, stats


def save_ultralytics_sam2_checkpoint(
    sam2_model: nn.Module,
    out_path: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Export LoRA-merged pure-tensor checkpoint loadable via Ultralytics weights_only=True."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_sd = export_merged_state_dict(sam2_model)
    torch.save({"model": merged_sd}, out_path)
    if meta is not None:
        meta_path = out_path.with_name(f"{out_path.stem}_meta.json")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path


def load_ultralytics_sam(weights: str | Path, base_sam2_weights: str = "sam2.1_t.pt"):
    """Load stock or fine-tuned Ultralytics SAM/SAM2 checkpoints safely by any filename."""
    from ultralytics import SAM

    w_str = str(weights)
    if w_str.endswith(_KNOWN_SAM_SUFFIXES):
        return SAM(w_str)

    w_path = Path(w_str)
    if not w_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {w_path}")

    meta_path = w_path.with_name(f"{w_path.stem}_meta.json")
    meta_arch = ""
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            arch = str(meta.get("arch", ""))
            if arch:
                meta_arch = f"{arch}.pt" if not arch.endswith(".pt") else arch
        except Exception:
            pass

    is_sam2 = ("sam2" in w_path.stem.lower()) or ("sam2" in meta_arch.lower())
    if not is_sam2:
        return SAM(w_str)

    arch_hint = meta_arch or base_sam2_weights
    sam = SAM(arch_hint)
    payload = torch.load(w_str, map_location="cpu", weights_only=True)
    state_dict = payload["model"] if isinstance(payload, dict) and isinstance(payload.get("model"), dict) else payload
    sam.model.load_state_dict(state_dict, strict=True)
    return sam

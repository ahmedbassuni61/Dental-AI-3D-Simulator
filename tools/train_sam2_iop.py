#!/usr/bin/env python3
"""Fine-tune Ultralytics SAM 2.1 Tiny (sam2.1_t.pt) on cached IOP-Compass splits.

Trains on cached <=1024 top-left letterboxed RGB images + tooth polygon masks
across up to all 5 intraoral views, validates on disjoint val patients across the
3 primary views, exports LoRA-merged Ultralytics-compatible checkpoints, and logs
live curves & summary metrics to Weights & Biases (when enabled).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dinodental.models.sam2_finetune import (
    SAM2_PIXEL_MEAN,
    SAM2_PIXEL_STD,
    compute_sam2_loss,
    configure_sam2_trainable_params,
    forward_sam2_train_batch,
    load_ultralytics_sam,
    save_ultralytics_sam2_checkpoint,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_photometric_aug(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle intraoral-safe brightness/contrast, gamma, HSV, and noise jitter."""
    out = rgb.astype(np.float32)

    # Brightness / contrast jitter
    if rng.random() < 0.7:
        alpha = rng.uniform(0.88, 1.12)
        beta = rng.uniform(-14.0, 14.0)
        out = out * alpha + beta

    # Gamma jitter
    if rng.random() < 0.35:
        gamma = rng.uniform(0.88, 1.14)
        out_01 = np.clip(out / 255.0, 0.0, 1.0)
        out = (out_01 ** gamma) * 255.0

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Mild HSV saturation / value / tiny hue shift
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-4.0, 4.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.88, 1.12), 0.0, 255.0)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.92, 1.08), 0.0, 255.0)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # Mild sensor noise
    if rng.random() < 0.25:
        sigma = rng.uniform(1.5, 5.0)
        noise = np.random.normal(0.0, sigma, size=out_u8.shape).astype(np.float32)
        out_u8 = np.clip(out_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out_u8


def jitter_box_xyxy(
    box: list[float] | tuple[float, float, float, float],
    max_w: float,
    max_h: float,
    jitter_frac: float,
    rng: random.Random,
) -> list[float]:
    """Perturb box edges by up to +/- jitter_frac of box size to mimic YOLO box noise."""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    if jitter_frac > 0.0:
        x1 += rng.uniform(-jitter_frac, jitter_frac) * bw
        x2 += rng.uniform(-jitter_frac, jitter_frac) * bw
        y1 += rng.uniform(-jitter_frac, jitter_frac) * bh
        y2 += rng.uniform(-jitter_frac, jitter_frac) * bh

    x1 = max(0.0, min(max_w - 2.0, x1))
    y1 = max(0.0, min(max_h - 2.0, y1))
    x2 = max(x1 + 2.0, min(max_w, x2))
    y2 = max(y1 + 2.0, min(max_h, y2))
    return [x1, y1, x2, y2]


def prepare_top_left_canvas(
    rgb: np.ndarray,
    imgsz: int = 1024,
    pad_value: int = 114,
) -> torch.Tensor:
    """Place top-left resized RGB onto 114-padded imgsz x imgsz tensor and normalize for SAM2."""
    nh, nw = rgb.shape[:2]
    canvas = np.full((imgsz, imgsz, 3), pad_value, dtype=np.uint8)
    canvas[:nh, :nw] = rgb
    mean = np.asarray(SAM2_PIXEL_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(SAM2_PIXEL_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (canvas.astype(np.float32) - mean) / std
    return torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1)))


def rasterize_scaled_polygons(
    instances: list[dict[str, Any]],
    imgsz: int = 1024,
    mask_out_size: int = 512,
    flip_w: float | None = None,
) -> torch.Tensor:
    """Rasterize polygon lists directly into (N, mask_out_size, mask_out_size) float32 0/1 masks."""
    scale = float(mask_out_size) / float(imgsz)
    n = len(instances)
    masks = np.zeros((n, mask_out_size, mask_out_size), dtype=np.uint8)
    for idx, inst in enumerate(instances):
        cv_polys = []
        for poly in inst["polygons"]:
            arr = np.asarray(poly, dtype=np.float32)
            if len(arr) < 3:
                continue
            if flip_w is not None:
                arr[:, 0] = float(flip_w) - arr[:, 0]
            arr[:, 0] = np.clip(np.round(arr[:, 0] * scale), 0, mask_out_size - 1)
            arr[:, 1] = np.clip(np.round(arr[:, 1] * scale), 0, mask_out_size - 1)
            cv_polys.append(arr.astype(np.int32).reshape(-1, 1, 2))
        if cv_polys:
            cv2.fillPoly(masks[idx], cv_polys, color=1)
    return torch.from_numpy(masks)


class Sam2IopDataset(Dataset):
    """Dataset over cached SAM2 IOP-Compass images and scaled tooth polygon masks."""

    def __init__(
        self,
        cache_dir: Path,
        split: str,
        views: list[str] | None = None,
        imgsz: int = 1024,
        mask_out_size: int = 512,
        augment: bool = False,
        hflip_prob: float = 0.5,
        box_jitter: float = 0.10,
        max_instances: int | None = 16,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.imgsz = int(imgsz)
        self.mask_out_size = int(mask_out_size)
        self.augment = bool(augment)
        self.hflip_prob = float(hflip_prob)
        self.box_jitter = float(box_jitter)
        self.max_instances = max_instances
        self.seed = int(seed)

        index_path = self.cache_dir / f"{split}_index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing cache index: {index_path}. Run build_sam2_cache.py first.")
        rows = json.loads(index_path.read_text(encoding="utf-8"))
        if views:
            vset = set(views)
            rows = [r for r in rows if r["view"] in vset]
        if max_samples is not None:
            rows = rows[:max_samples]
        if not rows:
            raise ValueError(f"No samples matched split={split!r}, views={views} in {index_path}")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img_path = self.cache_dir / row["image_rel"]
        lbl_path = self.cache_dir / row["label_rel"]

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read cached image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        nh, nw = rgb.shape[:2]

        lbl = json.loads(lbl_path.read_text(encoding="utf-8"))
        instances = list(lbl["instances"])

        # Deterministic rng on eval, worker-unique entropy on train
        rng = random.Random(self.seed + idx) if not self.augment else random.Random()

        do_hflip = self.augment and (rng.random() < self.hflip_prob)
        if do_hflip:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        if self.augment:
            rgb = apply_photometric_aug(rgb, rng)

        if self.max_instances is not None and len(instances) > self.max_instances:
            if self.augment:
                chosen = rng.sample(range(len(instances)), self.max_instances)
                chosen.sort()
                instances = [instances[i] for i in chosen]
            else:
                instances = instances[: self.max_instances]

        boxes: list[list[float]] = []
        for inst in instances:
            x1, y1, x2, y2 = inst["bbox_xyxy"]
            if do_hflip:
                x1, x2 = float(nw) - float(x2), float(nw) - float(x1)
            box = jitter_box_xyxy(
                (x1, y1, x2, y2),
                max_w=float(nw),
                max_h=float(nh),
                jitter_frac=(self.box_jitter if self.augment else 0.0),
                rng=rng,
            )
            boxes.append(box)

        img_tensor = prepare_top_left_canvas(rgb, imgsz=self.imgsz, pad_value=114)
        masks_u8 = rasterize_scaled_polygons(
            instances,
            imgsz=self.imgsz,
            mask_out_size=self.mask_out_size,
            flip_w=(float(nw) if do_hflip else None),
        )
        return {
            "image": img_tensor,
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "masks": masks_u8,
            "view": row["view"],
            "patient_id": row["patient_id"],
            "sample_id": row["sample_id"],
            "resized_hw": (nh, nw),
        }


def collate_sam2_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "boxes": [item["boxes"] for item in batch],
        "masks": [item["masks"] for item in batch],
        "views": [item["view"] for item in batch],
        "patient_ids": [item["patient_id"] for item in batch],
        "sample_ids": [item["sample_id"] for item in batch],
        "resized_hws": [item["resized_hw"] for item in batch],
    }


def compute_binary_dice_batch(pred_logits: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
    """Return per-instance Dice scalar tensor of shape (N,) at logits > 0."""
    pred_bin = (pred_logits > 0.0).flatten(1).float()
    tgt_bin = (target_01 > 0.5).flatten(1).float()
    inter = 2.0 * (pred_bin * tgt_bin).sum(dim=1)
    denom = pred_bin.sum(dim=1) + tgt_bin.sum(dim=1)
    return torch.where(denom > 0.0, inter / denom.clamp(min=1e-6), torch.ones_like(denom))


@torch.no_grad()
def evaluate_validation(
    sam2_model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    mask_out_size: int,
) -> dict[str, float]:
    """Evaluate zero-jitter per-view mean DSC, IoU prediction calibration, and loss."""
    was_training = sam2_model.training
    sam2_model.eval()

    view_scores: dict[str, list[float]] = {}
    loss_vals: list[float] = []
    pred_ious: list[float] = []
    actual_ious: list[float] = []

    use_amp = device.type == "cuda" and amp_dtype is not None
    for batch in val_loader:
        images = batch["images"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype or torch.float16):
            outs = forward_sam2_train_batch(sam2_model, images, batch["boxes"], mask_out_size=mask_out_size)

        for out, tgt_u8, view in zip(outs, batch["masks"], batch["views"]):
            if out is None or tgt_u8.numel() == 0:
                continue
            mask_logits_multi, iou_preds_multi = out
            tgt = tgt_u8.to(device=device, dtype=torch.float32)
            loss, stats = compute_sam2_loss(mask_logits_multi, iou_preds_multi, tgt)
            dsc_per_inst = compute_binary_dice_batch(mask_logits_multi[:, 0].float(), tgt)
            view_scores.setdefault(view, []).append(float(dsc_per_inst.mean().item()))
            loss_vals.append(float(loss.item()))
            pred_ious.append(stats["mean_pred_iou"])
            actual_ious.append(stats["mean_actual_iou"])

    if was_training:
        sam2_model.train()

    per_view = {v: float(np.mean(vals)) for v, vals in sorted(view_scores.items()) if vals}
    mean_dsc = float(np.mean(list(per_view.values()))) if per_view else 0.0
    metrics = {
        "val/mean_dsc": mean_dsc,
        "val/loss": float(np.mean(loss_vals)) if loss_vals else 0.0,
        "val/mean_pred_iou": float(np.mean(pred_ious)) if pred_ious else 0.0,
        "val/mean_actual_iou": float(np.mean(actual_ious)) if actual_ious else 0.0,
        "val/num_images": sum(len(v) for v in view_scores.values()),
    }
    for v, score in per_view.items():
        metrics[f"val/{v}_dsc"] = score
    return metrics


def update_early_stopping(
    curr_score: float,
    best_es_score: float,
    epochs_without_improve: int,
    patience: int,
    min_delta: float = 0.0,
) -> tuple[bool, float, int, bool]:
    """Update early stopping state and return (improved, best_score, no_improve_count, should_stop)."""
    if curr_score > (best_es_score + min_delta):
        return True, curr_score, 0, False
    next_count = epochs_without_improve + 1
    should_stop = patience > 0 and next_count >= patience
    return False, best_es_score, next_count, should_stop


def _build_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.05):
    def lr_lambda(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def _init_wandb(args: argparse.Namespace) -> Any | None:
    if not args.wandb or args.wandb_mode == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        print("[!] wandb package not installed; continuing without Weights & Biases logging.")
        return None

    try:
        if args.wandb_mode == "online":
            ok = wandb.login(prompt=False)
            if not ok:
                print("[!] W&B credentials not found cleanly; attempting init anyway or falling back if needed.")
        tags = list(args.wandb_tags) if args.wandb_tags else ["sam2.1_t", "iop_compass", args.encoder_mode, "lora"]
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=args.wandb_name or None,
            group=args.wandb_group,
            tags=tags,
            mode=args.wandb_mode,
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            reinit="finish_previous",
        )
        if run is not None:
            wandb.define_metric("opt_step")
            wandb.define_metric("epoch")
            wandb.define_metric("train_step/*", step_metric="opt_step")
            wandb.define_metric("train_epoch/*", step_metric="epoch")
            wandb.define_metric("val/*", step_metric="epoch")
            wb_url = getattr(run, "url", None)
            print(f"[+] Weights & Biases connected! Project={args.wandb_project} Run={run.name} URL={wb_url}")
        return run
    except Exception as exc:
        print(f"[!] W&B init warning (continuing without W&B): {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SAM 2.1 Tiny on IOP-Compass.")
    parser.add_argument("--cache-dir", type=Path, default=Path("/scratch/alexgp008/sam2_cache_1024"))
    parser.add_argument("--base-weights", type=str, default="sam2.1_t.pt")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "sam2_iop_t")
    parser.add_argument("--train-views", nargs="+", default=["front", "upper", "lower", "left", "right"])
    parser.add_argument("--val-views", nargs="+", default=["upper", "lower", "front"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5, help="Stop after N epochs without val/mean_dsc improvement (<=0 disables)")
    parser.add_argument("--min-delta", type=float, default=0.0, help="Minimum val/mean_dsc gain to reset early stopping patience")
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-mode", choices=["freeze", "lora", "full_low_lr"], default="lora")
    parser.add_argument("--encoder-lr-scale", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--mask-out-size", type=int, default=512)
    parser.add_argument("--max-instances", type=int, default=16)
    parser.add_argument("--box-jitter", type=float, default=0.10)
    parser.add_argument("--hflip-prob", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-epoch0-eval", action="store_true")
    parser.add_argument("--verify-export", action="store_true", default=True)
    parser.add_argument("--no-verify-export", dest="verify_export", action="store_false")

    # Weights & Biases arguments
    parser.add_argument("--wandb", dest="wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="wandb", action="store_false")
    parser.add_argument("--wandb-project", type=str, default="DinoDental")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-group", type=str, default="sam2_1_t_iop")
    parser.add_argument("--wandb-name", type=str, default="")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--wandb-tags", nargs="*", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = Sam2IopDataset(
        cache_dir=args.cache_dir,
        split="train",
        views=args.train_views,
        imgsz=args.imgsz,
        mask_out_size=args.mask_out_size,
        augment=True,
        hflip_prob=args.hflip_prob,
        box_jitter=args.box_jitter,
        max_instances=args.max_instances,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )
    val_ds = Sam2IopDataset(
        cache_dir=args.cache_dir,
        split="val",
        views=args.val_views,
        imgsz=args.imgsz,
        mask_out_size=args.mask_out_size,
        augment=False,
        hflip_prob=0.0,
        box_jitter=0.0,
        max_instances=None,
        max_samples=args.max_val_samples,
        seed=args.seed,
    )

    # Assert disjoint patient sets between train & val
    train_pids = {r["patient_id"] for r in train_ds.rows}
    val_pids = {r["patient_id"] for r in val_ds.rows}
    assert len(train_pids & val_pids) == 0, "Train/Val patient overlap detected!"

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        collate_fn=collate_sam2_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2) if args.num_workers > 0 else 0,
        pin_memory=pin,
        collate_fn=collate_sam2_batch,
        drop_last=False,
    )

    print(
        f"[*] Loading {args.base_weights} on {device} | train={len(train_ds)} imgs ({len(train_pids)} patients), "
        f"val={len(val_ds)} imgs ({len(val_pids)} patients)"
    )
    sam_wrapper = load_ultralytics_sam(args.base_weights)
    sam2_model = sam_wrapper.model.to(device)

    param_cfg = configure_sam2_trainable_params(
        sam2_model,
        encoder_mode=args.encoder_mode,
        base_lr=args.lr,
        encoder_lr_scale=args.encoder_lr_scale,
        weight_decay=args.weight_decay,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    print(
        f"[+] SAM2 configured: encoder_mode={args.encoder_mode}, lora_layers={len(param_cfg['lora_layers'])}, "
        f"trainable={param_cfg['trainable_params']:,} / {param_cfg['total_params']:,} "
        f"({100.0 * param_cfg['trainable_params'] / max(1, param_cfg['total_params']):.2f}%)"
    )

    amp_dtype: torch.dtype | None = None
    if device.type == "cuda":
        if args.amp == "bf16":
            amp_dtype = torch.bfloat16
        elif args.amp == "fp16":
            amp_dtype = torch.float16
    use_amp = device.type == "cuda" and amp_dtype is not None
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and args.amp == "fp16"))

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    total_opt_steps = max(1, args.epochs * steps_per_epoch)
    warmup_opt_steps = int(round(args.warmup_epochs * steps_per_epoch))

    optimizer = torch.optim.AdamW(param_cfg["param_groups"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_build_lr_lambda(warmup_opt_steps, total_opt_steps, min_lr_ratio=0.05),
    )

    wb_run = _init_wandb(args)
    if wb_run is not None:
        import wandb
        wandb.run.summary["trainable_params"] = param_cfg["trainable_params"]
        wandb.run.summary["total_params"] = param_cfg["total_params"]
        wandb.run.summary["train_images"] = len(train_ds)
        wandb.run.summary["val_images"] = len(val_ds)

    history: list[dict[str, Any]] = []
    best_dsc = -1.0
    best_es_dsc = -1.0
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    epochs_without_improve = 0
    early_stopped = False
    stopped_epoch = args.epochs
    opt_step = 0

    best_ckpt = args.out_dir / "iop_best_sam2.1_t.pt"
    last_ckpt = args.out_dir / "iop_last_sam2.1_t.pt"

    try:
        if not args.skip_epoch0_eval:
            ep0_val = evaluate_validation(sam2_model, val_loader, device, amp_dtype, args.mask_out_size)
            ep0_row = {"epoch": 0, **ep0_val, "val/epochs_without_improve": 0}
            history.append(ep0_row)
            best_dsc = ep0_val["val/mean_dsc"]
            best_es_dsc = best_dsc
            best_epoch = 0
            best_metrics = dict(ep0_val)
            ep0_meta = {
                "arch": "sam2.1_t",
                "base_weights": str(args.base_weights),
                "epoch": 0,
                "val_mean_dsc": round(best_dsc, 6),
                "val_upper_dsc": round(ep0_val.get("val/upper_dsc", 0.0), 6),
                "val_lower_dsc": round(ep0_val.get("val/lower_dsc", 0.0), 6),
                "val_front_dsc": round(ep0_val.get("val/front_dsc", 0.0), 6),
                "encoder_mode": args.encoder_mode,
                "lora_r": args.lora_r,
                "train_views": args.train_views,
            }
            save_ultralytics_sam2_checkpoint(sam2_model, best_ckpt, meta=ep0_meta)
            print(
                f"[Epoch 00 Baseline] val/mean_dsc={ep0_val['val/mean_dsc']:.4f} "
                f"(upper={ep0_val.get('val/upper_dsc', 0.0):.4f}, "
                f"lower={ep0_val.get('val/lower_dsc', 0.0):.4f}, "
                f"front={ep0_val.get('val/front_dsc', 0.0):.4f})"
            )
            if wb_run is not None:
                import wandb
                wandb.log({"epoch": 0, **ep0_val})

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            sam2_model.train()
            optimizer.zero_grad(set_to_none=True)

            ep_loss = 0.0
            ep_focal = 0.0
            ep_dice = 0.0
            ep_bound = 0.0
            ep_iou = 0.0
            ep_aux = 0.0
            ep_inst = 0
            ep_steps = 0

            for batch_idx, batch in enumerate(train_loader, 1):
                images = batch["images"].to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype or torch.float16):
                    outs = forward_sam2_train_batch(
                        sam2_model,
                        images,
                        batch["boxes"],
                        mask_out_size=args.mask_out_size,
                    )

                img_losses: list[torch.Tensor] = []
                batch_stats = {"focal": 0.0, "dice": 0.0, "boundary": 0.0, "iou_mse": 0.0, "aux": 0.0}
                valid_imgs = 0
                for out, tgt_u8 in zip(outs, batch["masks"]):
                    if out is None or tgt_u8.numel() == 0:
                        continue
                    logits_multi, iou_multi = out
                    tgt = tgt_u8.to(device=device, dtype=torch.float32)
                    loss_i, st = compute_sam2_loss(logits_multi, iou_multi, tgt)
                    img_losses.append(loss_i)
                    valid_imgs += 1
                    ep_inst += int(tgt.shape[0])
                    for k in batch_stats:
                        batch_stats[k] += st[k]

                if not img_losses:
                    continue

                raw_loss = torch.stack(img_losses).mean()
                scaled_loss = raw_loss / float(args.grad_accum)
                scaler.scale(scaled_loss).backward()

                ep_loss += float(raw_loss.item())
                for k, tgt_acc in (("focal", "ep_focal"), ("dice", "ep_dice"), ("boundary", "ep_bound"), ("iou_mse", "ep_iou"), ("aux", "ep_aux")):
                    batch_stats[k] /= float(valid_imgs)
                ep_focal += batch_stats["focal"]
                ep_dice += batch_stats["dice"]
                ep_bound += batch_stats["boundary"]
                ep_iou += batch_stats["iou_mse"]
                ep_aux += batch_stats["aux"]
                ep_steps += 1

                is_accum_boundary = (batch_idx % args.grad_accum == 0) or (batch_idx == len(train_loader))
                if is_accum_boundary:
                    if args.grad_clip > 0.0:
                        scaler.unscale_(optimizer)
                        trainable = [p for p in sam2_model.parameters() if p.requires_grad]
                        torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    opt_step += 1

                    if wb_run is not None and (opt_step % args.log_interval == 0 or opt_step == 1):
                        import wandb
                        lrs = [pg["lr"] for pg in optimizer.param_groups]
                        wandb.log(
                            {
                                "opt_step": opt_step,
                                "train_step/loss": float(raw_loss.item()),
                                "train_step/focal": batch_stats["focal"],
                                "train_step/dice": batch_stats["dice"],
                                "train_step/boundary": batch_stats["boundary"],
                                "train_step/iou_mse": batch_stats["iou_mse"],
                                "train_step/lr_decoder": float(lrs[0]),
                                "train_step/lr_encoder": float(lrs[-1]),
                            }
                        )

            denom = max(1, ep_steps)
            train_metrics = {
                "train_epoch/loss": ep_loss / denom,
                "train_epoch/focal": ep_focal / denom,
                "train_epoch/dice": ep_dice / denom,
                "train_epoch/boundary": ep_bound / denom,
                "train_epoch/iou_mse": ep_iou / denom,
                "train_epoch/aux": ep_aux / denom,
                "train_epoch/instances": ep_inst,
                "train_epoch/lr_decoder": float(optimizer.param_groups[0]["lr"]),
                "train_epoch/lr_encoder": float(optimizer.param_groups[-1]["lr"]),
                "train_epoch/sec": round(time.time() - t_ep, 2),
            }
            if device.type == "cuda":
                train_metrics["train_epoch/peak_vram_gb"] = round(
                    torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3
                )

            val_metrics = evaluate_validation(sam2_model, val_loader, device, amp_dtype, args.mask_out_size)
            curr_dsc = val_metrics["val/mean_dsc"]
            improved = curr_dsc > best_dsc
            _, best_es_dsc, epochs_without_improve, should_stop = update_early_stopping(
                curr_score=curr_dsc,
                best_es_score=best_es_dsc,
                epochs_without_improve=epochs_without_improve,
                patience=args.patience,
                min_delta=args.min_delta,
            )

            row = {"epoch": epoch, **train_metrics, **val_metrics, "val/epochs_without_improve": epochs_without_improve}
            history.append(row)

            meta = {
                "arch": "sam2.1_t",
                "base_weights": str(args.base_weights),
                "epoch": epoch,
                "val_mean_dsc": round(curr_dsc, 6),
                "val_upper_dsc": round(val_metrics.get("val/upper_dsc", 0.0), 6),
                "val_lower_dsc": round(val_metrics.get("val/lower_dsc", 0.0), 6),
                "val_front_dsc": round(val_metrics.get("val/front_dsc", 0.0), 6),
                "encoder_mode": args.encoder_mode,
                "lora_r": args.lora_r,
                "train_views": args.train_views,
            }
            save_ultralytics_sam2_checkpoint(sam2_model, last_ckpt, meta=meta)
            if improved:
                best_dsc = curr_dsc
                best_epoch = epoch
                best_metrics = dict(val_metrics)
                save_ultralytics_sam2_checkpoint(sam2_model, best_ckpt, meta=meta)

            mark = " *BEST*" if improved else ""
            es_str = f" | no_improve={epochs_without_improve}/{args.patience}" if args.patience > 0 else ""
            print(
                f"[Epoch {epoch:02d}/{args.epochs:02d}] loss={train_metrics['train_epoch/loss']:.4f} "
                f"dice_l={train_metrics['train_epoch/dice']:.4f} | "
                f"val/mean_dsc={curr_dsc:.4f} (U={val_metrics.get('val/upper_dsc', 0.0):.4f}, "
                f"L={val_metrics.get('val/lower_dsc', 0.0):.4f}, F={val_metrics.get('val/front_dsc', 0.0):.4f}) "
                f"| {train_metrics['train_epoch/sec']:.1f}s{es_str}{mark}"
            )

            if wb_run is not None:
                import wandb
                wandb.log(
                    {
                        "epoch": epoch,
                        **train_metrics,
                        **val_metrics,
                        "val/best_dsc": best_dsc,
                        "val/epochs_without_improve": epochs_without_improve,
                    }
                )

            # Persist rolling history every epoch
            (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            keys = sorted({k for h in history for k in h.keys()})
            with open(args.out_dir / "train_history.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=keys)
                writer.writeheader()
                for h in history:
                    writer.writerow(h)

            if should_stop:
                early_stopped = True
                stopped_epoch = epoch
                print(
                    f"[!] Early stopping triggered at epoch {epoch}: val/mean_dsc did not improve "
                    f"for {args.patience} consecutive epochs (best={best_dsc:.4f} at epoch {best_epoch})."
                )
                break

        # If epoch 0 beat all trained epochs, still ensure best_ckpt exists on disk
        if not best_ckpt.exists() and last_ckpt.exists():
            save_ultralytics_sam2_checkpoint(sam2_model, best_ckpt, meta={"arch": "sam2.1_t", "epoch": best_epoch})

        if args.verify_export and best_ckpt.exists():
            from ultralytics import SAM
            ver_vanilla = SAM(str(best_ckpt))
            ver_helper = load_ultralytics_sam(best_ckpt, base_sam2_weights=args.base_weights)
            dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
            dummy_img[48:208, 48:208] = 220
            ver_res = ver_vanilla.predict(dummy_img, bboxes=[[44, 44, 212, 212]], device=str(device), verbose=False)
            if not ver_res or ver_res[0].masks is None or len(ver_res[0].masks.data) == 0:
                raise RuntimeError(f"Exported checkpoint verification produced empty mask: {best_ckpt}")
            del ver_vanilla, ver_helper
            print(f"[+] Verified exported SAM2 checkpoint loads and predicts via Ultralytics SAM & helper: {best_ckpt.name}")

        if wb_run is not None:
            import wandb
            wandb.run.summary["best_epoch"] = best_epoch
            wandb.run.summary["best_val_dsc"] = best_dsc
            wandb.run.summary["early_stopped"] = early_stopped
            wandb.run.summary["stopped_epoch"] = stopped_epoch
            for k, v in best_metrics.items():
                wandb.run.summary[f"best_{k}"] = v
            wandb.run.summary["best_checkpoint"] = str(best_ckpt)
            if device.type == "cuda":
                wandb.run.summary["peak_vram_gb"] = round(
                    torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3
                )

        print(f"[+] Done! Best val/mean_dsc={best_dsc:.4f} at epoch {best_epoch} -> {best_ckpt}")
    finally:
        if wb_run is not None:
            import wandb
            wandb.finish()


if __name__ == "__main__":
    main()

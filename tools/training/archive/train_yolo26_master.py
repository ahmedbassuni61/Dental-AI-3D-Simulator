#!/usr/bin/env python3
"""Train YOLO26-Master (ES-MoE) on DinoDental intraoral images.

Features:
- Native A2C2fMoE registration into Ultralytics engine
- Real-time Weights & Biases telemetry (project: DinoDental)
- Dynamic Wisdom-Weighted Focal Loss (w=2.5, gamma=1.5)
- MoE Load Balancing supervision (lambda_LB=1.5) & Router Z-Loss (lambda_z=0.001)
- Support for Option A (Single-View Warm-Start) and Option B (Multi-View Expert Fusion)
- Strict FDI anatomical preservation: fliplr=0.0, flipud=0.0
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import threading
import time

import torch
import torch.nn as nn
import torch.optim as optim

# Patch AdamW to disable fused kernel, avoiding PyTorch AMP multi-dtype optimizer conflict
_orig_adamw = optim.AdamW
def _safe_adamw(*args, **kwargs):
    kwargs["fused"] = False
    return _orig_adamw(*args, **kwargs)
optim.AdamW = _safe_adamw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dinodental.models.moe import register_moe_modules
register_moe_modules()

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

DATA_CONFIGS = {
    "lower": Path("/scratch/alexgp008/yolo_views/lower/data.yaml"),
    "front": Path("/scratch/alexgp008/yolo_views/front/data.yaml"),
    "upper": Path("/scratch/alexgp008/yolo_views/upper/data.yaml"),
    "unified": Path("/scratch/alexgp008/data/yolo_unified/data.yaml"),
}

LOCAL_FALLBACK_CONFIGS = {
    "lower": REPO_ROOT / "configs/yolo_views/lower.yaml",
    "front": REPO_ROOT / "configs/yolo_views/front.yaml",
    "upper": REPO_ROOT / "configs/yolo_views/upper.yaml",
    "unified": REPO_ROOT / "configs/yolo_unified_32class.yaml",
}


class WisdomWeightedFocalBCE(nn.Module):
    """Focal Loss with per-class positive weighting for wisdom teeth."""
    def __init__(self, nc: int, wisdom_indices: list[int], wisdom_weight: float = 2.5, gamma: float = 1.5):
        super().__init__()
        self.nc = nc
        self.gamma = gamma
        weights = torch.ones(nc, dtype=torch.float32)
        for idx in wisdom_indices:
            if idx < nc:
                weights[idx] = float(wisdom_weight)
        self.register_buffer("class_weights", weights)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(pred_scores, target_scores)
        p = torch.sigmoid(pred_scores)
        p_t = p * target_scores + (1.0 - p) * (1.0 - target_scores)
        focal_factor = (1.0 - p_t).clamp_(min=0.0, max=1.0) ** self.gamma
        cw = self.class_weights.view(1, 1, -1).to(pred_scores.device)
        return bce_loss * focal_factor * cw


def inject_wisdom_loss(view: str = "front", wisdom_weight: float = 2.5, gamma: float = 1.5):
    """Patch Ultralytics DetectionModel to use WisdomWeightedFocalBCE."""
    wisdom_map = {
        "lower": [0, 15],          # FDI 48 (idx 0), FDI 38 (idx 15)
        "upper": [0, 15],          # FDI 18 (idx 0), FDI 28 (idx 15)
        "front": [0, 15, 16, 31],  # FDI 18 (idx 0), 28 (idx 15), 38 (idx 16), 48 (idx 31)
        "unified": [0, 15, 16, 31],
    }
    indices = wisdom_map.get(view.lower(), [0, 15, 16, 31])
    orig_init_criterion = DetectionModel.init_criterion

    def custom_init_criterion(self):
        crit = orig_init_criterion(self)
        if isinstance(crit, E2ELoss):
            nc = getattr(crit.one2many, "nc", 32)
            custom_bce = WisdomWeightedFocalBCE(nc, indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.one2many.bce = custom_bce
            crit.one2one.bce = custom_bce
            print(f"[+] Active Loss: E2ELoss with WisdomWeightedFocalBCE (nc={nc}, wisdom={indices}, weight={wisdom_weight}x, gamma={gamma})")
        elif isinstance(crit, v8DetectionLoss):
            nc = getattr(crit, "nc", 32)
            custom_bce = WisdomWeightedFocalBCE(nc, indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.bce = custom_bce
            print(f"[+] Active Loss: v8DetectionLoss with WisdomWeightedFocalBCE (nc={nc}, wisdom={indices}, weight={wisdom_weight}x, gamma={gamma})")
        return crit

    DetectionModel.init_criterion = custom_init_criterion
    print(f"[+] Injected Wisdom-Weighted Focal Loss patch for view: [{view.upper()}] (wisdom_teeth={indices})")


class WandbLiveSync:
    """Streams epoch loss curves and validation metrics to Weights & Biases."""
    def __init__(self, run_dir: Path, poll_interval: float = 3.0):
        self.run_dir = Path(run_dir)
        self.poll_interval = poll_interval
        self._last_line = 0
        self._running = False
        self._thread = None

    def start(self) -> WandbLiveSync:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self.sync_once()

    def sync_once(self):
        csv_path = self.run_dir / "results.csv"
        if not csv_path.exists():
            return
        try:
            with open(csv_path, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            if not rows or len(rows) <= self._last_line:
                return
            for i in range(self._last_line, len(rows)):
                row = rows[i]
                metrics = {}
                for k, v in row.items():
                    k_clean = k.strip()
                    try:
                        metrics[k_clean] = float(v.strip())
                    except (ValueError, AttributeError):
                        pass
                epoch = int(metrics.get("epoch", i + 1))
                if HAS_WANDB and wandb.run is not None:
                    wandb.log(metrics, step=epoch)
            self._last_line = len(rows)
        except Exception:
            pass

    def _loop(self):
        while self._running:
            self.sync_once()
            time.sleep(self.poll_interval)


def main():
    parser = argparse.ArgumentParser(description="Train YOLO26-Master (ES-MoE) on DinoDental")
    parser.add_argument("--view", type=str, default="front", choices=["front", "upper", "lower", "unified"], help="Dental view")
    parser.add_argument("--option", type=str, default="optA", choices=["optA", "optB"], help="Option A (single warm-start) or Option B (fused multi-source)")
    parser.add_argument("--cfg", type=str, default="configs/yolo_views/yolo26m_master_moe.yaml", help="Model YAML config")
    parser.add_argument("--weights", type=str, required=True, help="Path to initialized MoE weights (.pt)")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input image resolution")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--amp", action="store_true", default=True, help="Enable mixed precision AMP")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable AMP")
    parser.add_argument("--cos-lr", action="store_true", default=True, help="Cosine LR decay")
    parser.add_argument("--wisdom-boost", action="store_true", default=True, help="Enable wisdom tooth focal loss")
    parser.add_argument("--wisdom-weight", type=float, default=2.5, help="Wisdom class weighting")
    parser.add_argument("--focal-gamma", type=float, default=1.5, help="Focal loss gamma")
    parser.add_argument("--mosaic", type=float, default=0.2, help="Gentle mosaic prob")
    parser.add_argument("--close-mosaic", type=int, default=50, help="Epochs to disable mosaic before finish")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup prob")
    parser.add_argument("--erasing", type=float, default=0.20, help="Random erasing for missing teeth simulation")
    parser.add_argument("--degrees", type=float, default=12.0, help="Rotation degrees")
    parser.add_argument("--scale", type=float, default=0.20, help="Scale gain")
    parser.add_argument("--translate", type=float, default=0.15, help="Translation gain")
    parser.add_argument("--project-dir", type=str, default=None, help="Output runs directory")
    parser.add_argument("--run-name", type=str, default=None, help="Name of experiment run")
    args = parser.parse_args()

    view = args.view.lower()
    data_yaml = DATA_CONFIGS.get(view)
    if data_yaml is None or not data_yaml.exists():
        fallback = LOCAL_FALLBACK_CONFIGS.get(view)
        if fallback and fallback.exists():
            data_yaml = fallback
        else:
            raise FileNotFoundError(f"Cannot locate dataset YAML for view '{view}'. Checked HPC: {data_yaml} and Local: {fallback}")

    run_name = args.run_name or f"yolo26m_master_{args.option}_{view}"
    project_dir = Path(args.project_dir) if args.project_dir else REPO_ROOT / f"runs/train_moe/{args.option}_{view}"
    project_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print(f"   DinoDental YOLO26-Master (ES-MoE) Training | View: [{view.upper()}] | Option: [{args.option}]")
    print(f"   Model Config: {args.cfg} | Checkpoint: {args.weights}")
    print(f"   Dataset: {data_yaml} | Output Dir: {project_dir}")
    print(f"   Resolution: {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Epochs: {args.epochs}")
    print("=" * 85)

    if args.wisdom_boost:
        inject_wisdom_loss(view=view, wisdom_weight=args.wisdom_weight, gamma=args.focal_gamma)

    wb_sync = None
    if HAS_WANDB:
        try:
            wb_run = wandb.init(
                project="DinoDental",
                name=run_name,
                group="yolo26m_master_moe",
                tags=[view, "yolo26-master", "es-moe", args.option, "wisdom_focal"],
                config={
                    "view": view,
                    "option": args.option,
                    "model_config": args.cfg,
                    "init_weights": str(args.weights),
                    "epochs": args.epochs,
                    "batch": args.batch,
                    "imgsz": args.imgsz,
                    "wisdom_weight": args.wisdom_weight,
                    "focal_gamma": args.focal_gamma,
                    "cos_lr": args.cos_lr,
                    "fliplr": 0.0,
                    "flipud": 0.0,
                    "mosaic": args.mosaic,
                    "close_mosaic": args.close_mosaic,
                    "erasing": args.erasing,
                },
                reinit=True,
            )
            wb_url = getattr(wb_run, "url", getattr(wb_run, "get_url", lambda: "")())
            print(f"\n[+] [Weights & Biases] Live Dashboard Active!")
            print(f"    --> URL: {wb_url}\n")
            wb_sync = WandbLiveSync(run_dir=project_dir, poll_interval=2.0).start()
        except Exception as e:
            print(f"[!] W&B init notice: {e}")

    # Build model using YOLO-Master config and pretrained weights
    cfg_path = REPO_ROOT / args.cfg if not Path(args.cfg).is_absolute() else Path(args.cfg)
    model = YOLO(str(cfg_path))

    # Load converted weights
    weights_path = Path(args.weights) if Path(args.weights).is_absolute() else REPO_ROOT / args.weights
    print(f"[+] Loading MoE warm-start weights from: {weights_path}")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    if hasattr(state_dict, "state_dict"):
        state_dict = state_dict.state_dict()
    
    # Load state dict safely with shape compatibility verification
    target_sd = model.model.state_dict()
    safe_sd = {}
    matched = 0
    skipped = 0
    for k, v in target_sd.items():
        if k in state_dict and state_dict[k].shape == v.shape:
            safe_sd[k] = state_dict[k]
            matched += 1
        else:
            safe_sd[k] = v
            skipped += 1

    model.model.load_state_dict(safe_sd, strict=True)
    print(f"[+] Warm-start weights loaded: {matched} tensors transferred, {skipped} initialized natively.")

    def on_fit_epoch_end_callback(trainer):
        if wb_sync is not None:
            if hasattr(trainer, "save_dir") and trainer.save_dir:
                wb_sync.run_dir = Path(trainer.save_dir)
            wb_sync.sync_once()

    def on_train_epoch_end_callback(trainer):
        if wb_sync is not None:
            if hasattr(trainer, "save_dir") and trainer.save_dir:
                wb_sync.run_dir = Path(trainer.save_dir)
            wb_sync.sync_once()

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end_callback)
    model.add_callback("on_train_epoch_end", on_train_epoch_end_callback)

    print("\n[+] Starting training execution...")
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        workers=2,
        imgsz=args.imgsz,
        device=args.device,
        project=str(project_dir.parent),
        name=project_dir.name,
        exist_ok=True,
        amp=args.amp,
        cos_lr=args.cos_lr,
        lr0=0.0003,
        lrf=0.01,
        optimizer="AdamW",
        weight_decay=0.0005,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        mixup=args.mixup,
        erasing=args.erasing,
        degrees=args.degrees,
        scale=args.scale,
        translate=args.translate,
        fliplr=0.0,  # CRITICAL: Preserve quadrant anatomical geometry
        flipud=0.0,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

    if wb_sync:
        wb_sync.stop()
    if HAS_WANDB and wandb.run is not None:
        wandb.finish()

    print("\n" + "=" * 85)
    print(f"[+] YOLO26-Master [{args.option}] Training Complete! Results saved to: {project_dir}")
    print("=" * 85)


if __name__ == "__main__":
    main()

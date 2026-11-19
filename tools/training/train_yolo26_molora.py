#!/usr/bin/env python3
"""Train YOLO26 with MoLoRA (Mixture of LoRA Experts) on Unified Multi-View Intraoral Dataset.

Features:
- Dense YOLO26 base weights frozen (zero forgetting)
- 3 LoRA Experts (Upper=0, Lower=1, Front=2) with Top-2 spatial routing
- Zero-initialized B matrices: Starts at 100% baseline accuracy on Step 0
- Trained on unified multi-view dataset (2,400 train, 300 val images)
- WisdomWeightedFocalBCE active on rare 3rd molars
- Real-time Weights & Biases telemetry
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dinodental.models.moe.molora import inject_molora_to_yolo
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


class WisdomWeightedFocalBCE(nn.Module):
    """Focal Loss with per-class positive weighting for wisdom teeth."""
    def __init__(self, nc: int = 32, wisdom_indices: list[int] = [0, 15, 16, 31], wisdom_weight: float = 2.5, gamma: float = 1.5):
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


def inject_wisdom_loss(wisdom_weight: float = 2.5, gamma: float = 1.5):
    """Patch DetectionModel to use WisdomWeightedFocalBCE for all 4 wisdom teeth."""
    indices = [0, 15, 16, 31]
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


def main():
    parser = argparse.ArgumentParser(description="Train YOLO26-MoLoRA on Unified Multi-View DinoDental")
    parser.add_argument("--base-weights", type=str, default="weights/yolo_views/front/best.pt", help="Pretrained dense YOLO weights")
    parser.add_argument("--data", type=str, default="/scratch/alexgp008/yolo_unified/data.yaml", help="Path to unified data.yaml")
    parser.add_argument("--num-experts", type=int, default=3, help="Number of LoRA experts (Upper=0, Lower=1, Front=2)")
    parser.add_argument("--top-k", type=int, default=2, help="Active experts per forward pass")
    parser.add_argument("--r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha scaling")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=4, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image resolution")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--lr", type=float, default=0.001, help="LoRA adapter learning rate")
    parser.add_argument("--wisdom-boost", action="store_true", default=True, help="Enable wisdom tooth focal loss")
    parser.add_argument("--project-dir", type=str, default="runs/train_molora/unified_3expert", help="Output project directory")
    parser.add_argument("--run-name", type=str, default=None, help="W&B run name")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        fallback = REPO_ROOT / "configs/yolo_unified_32class.yaml"
        if fallback.exists():
            data_path = fallback
        else:
            raise FileNotFoundError(f"Cannot locate dataset YAML: {data_path}")

    project_dir = Path(args.project_dir) if Path(args.project_dir).is_absolute() else REPO_ROOT / args.project_dir
    project_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"yolo26m_molora_unified_{args.num_experts}exp"

    print("=" * 80)
    print("      DinoDental YOLO26-MoLoRA Multi-View Training (3 View Specialists)")
    print(f"      Base Model:  {args.base_weights}")
    print(f"      Dataset:     {data_path}")
    print(f"      MoLoRA:      {args.num_experts} experts, top-{args.top_k}, rank={args.r}, alpha={args.alpha}")
    print(f"      Resolution:  {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Epochs: {args.epochs}")
    print("=" * 80)

    if args.wisdom_boost:
        inject_wisdom_loss(wisdom_weight=2.5, gamma=1.5)

    if HAS_WANDB:
        try:
            wb_run = wandb.init(
                project="DinoDental",
                name=run_name,
                group="yolo26m_molora",
                tags=["unified", "multi-view", "molora", "3-experts", "wisdom_focal"],
                config={
                    "architecture": "YOLO26m-MoLoRA",
                    "num_experts": args.num_experts,
                    "top_k": args.top_k,
                    "r": args.r,
                    "alpha": args.alpha,
                    "base_weights": args.base_weights,
                    "dataset": str(data_path),
                    "epochs": args.epochs,
                    "batch": args.batch,
                    "imgsz": args.imgsz,
                },
                reinit=True,
            )
            print(f"\n[+] [W&B] Live Telemetry: {getattr(wb_run, 'url', '')}\n")
        except Exception as e:
            print(f"[!] W&B notice: {e}")

    # 1. Load base dense model
    weights_path = Path(args.base_weights) if Path(args.base_weights).is_absolute() else REPO_ROOT / args.base_weights
    print(f"[+] Loading dense pretrained base model from: {weights_path}")

    # If base weights are from 16-class champion (e.g. Upper with 98.6% mAP), transplant backbone/neck into 32-class template
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    base_m = ckpt.get("model", None)
    m_nc = getattr(base_m, "nc", 32)
    if m_nc != 32:
        print(f"[+] Base weights have nc={m_nc} (Upper champion). Transplanting backbone into 32-class FDI template...")
        front_template = REPO_ROOT / "weights/yolo_views/front/best.pt"
        model = YOLO(str(front_template))
        u_sd = base_m.state_dict() if hasattr(base_m, "state_dict") else base_m
        f_sd = model.model.state_dict()
        transferred = 0
        for k, v in u_sd.items():
            if not k.startswith("model.22") and k in f_sd and f_sd[k].shape == v.shape:
                f_sd[k] = v
                transferred += 1
        model.model.load_state_dict(f_sd)
        print(f"[+] Successfully transplanted {transferred} backbone/neck tensors into 32-class model!")
    else:
        model = YOLO(str(weights_path))

    # 2. Inject MoLoRA into backbone blocks (P3, P4, P5)
    inject_molora_to_yolo(
        model=model.model,
        r=args.r,
        alpha=args.alpha,
        num_experts=args.num_experts,
        top_k=args.top_k,
        target_layers=(4, 6, 8),
    )

    # 3. Train only adapters + router with high stability
    print("\n[+] Starting MoLoRA multi-view training...")
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        patience=30,
        batch=args.batch,
        workers=2,
        imgsz=args.imgsz,
        device=args.device,
        project=str(project_dir.parent),
        name=project_dir.name,
        exist_ok=True,
        amp=True,
        cos_lr=True,
        lr0=args.lr,
        lrf=0.01,
        optimizer="AdamW",
        weight_decay=0.0001,
        mosaic=0.2,
        close_mosaic=30,
        mixup=0.0,
        erasing=0.20,
        degrees=12.0,
        scale=0.20,
        translate=0.15,
        fliplr=0.0,  # Anatomical integrity preserved
        flipud=0.0,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

    if HAS_WANDB and wandb.run is not None:
        wandb.finish()

    print(f"\n[+] MoLoRA Training Complete! Saved to: {project_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 2: Differential Fine-Tuning of YOLO26-MoLoRA with Unfrozen Backbone.

Unfreezes backbone feature layers (P3, P4, P5) at a differential learning rate
(1e-4 decaying to 1e-6) while fine-tuning the 3 view adapters and incorporating
Asymmetric Positive Focal Loss for wisdom teeth (especially Tooth 48).
"""

import argparse
import os
from pathlib import Path
import sys
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dinodental.models.moe.molora import MoLoRAConv2d, MoLoRALinear

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


class AsymmetricWisdomFocalBCE(nn.Module):
    """Asymmetric Focal Loss with selective positive weighting for wisdom teeth.
    
    Applies positive weight > 1.0 ONLY to positive targets (target_scores > 0) to boost
    recall for wisdom teeth (especially Tooth 48) without penalizing negative background anchors.
    """
    def __init__(
        self,
        nc: int = 32,
        wisdom_pos_weights: dict = None,
        gamma: float = 1.5,
    ):
        super().__init__()
        self.nc = nc
        self.gamma = gamma
        if wisdom_pos_weights is None:
            # 18: idx 0, 28: idx 15, 38: idx 16, 48: idx 31
            wisdom_pos_weights = {0: 2.5, 15: 2.5, 16: 2.5, 31: 3.0}

        pos_w = torch.ones(nc, dtype=torch.float32)
        for idx, w in wisdom_pos_weights.items():
            if idx < nc:
                pos_w[idx] = float(w)
        self.register_buffer("pos_weight", pos_w)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(pred_scores, target_scores)
        p = torch.sigmoid(pred_scores)
        p_t = p * target_scores + (1.0 - p) * (1.0 - target_scores)
        focal_factor = (1.0 - p_t).clamp_(min=0.0, max=1.0) ** self.gamma
        
        # Asymmetric weighting:
        # If target_scores > 0: scales by pos_weight (2.5x - 3.0x)
        # If target_scores == 0 (background): weight is strictly 1.0 (prevents over-suppression)
        pw = self.pos_weight.view(1, 1, -1).to(pred_scores.device)
        effective_weight = 1.0 + (pw - 1.0) * target_scores
        
        return bce_loss * focal_factor * effective_weight


def inject_asymmetric_wisdom_loss(gamma: float = 1.5):
    """Patch DetectionModel to use AsymmetricWisdomFocalBCE for Stage 2."""
    orig_init_criterion = DetectionModel.init_criterion

    def custom_init_criterion(self):
        crit = orig_init_criterion(self)
        wisdom_weights = {0: 2.5, 15: 2.5, 16: 2.5, 31: 3.0}
        if isinstance(crit, E2ELoss):
            nc = getattr(crit.one2many, "nc", 32)
            custom_bce = AsymmetricWisdomFocalBCE(nc=nc, wisdom_pos_weights=wisdom_weights, gamma=gamma)
            crit.one2many.bce = custom_bce
            crit.one2one.bce = custom_bce
            print(f"[+] Active Loss: E2ELoss with AsymmetricWisdomFocalBCE (nc={nc}, weights={wisdom_weights}, gamma={gamma})")
        elif isinstance(crit, v8DetectionLoss):
            nc = getattr(crit, "nc", 32)
            custom_bce = AsymmetricWisdomFocalBCE(nc=nc, wisdom_pos_weights=wisdom_weights, gamma=gamma)
            crit.bce = custom_bce
            print(f"[+] Active Loss: v8DetectionLoss with AsymmetricWisdomFocalBCE (nc={nc}, weights={wisdom_weights}, gamma={gamma})")
        return crit

    DetectionModel.init_criterion = custom_init_criterion


def unfreeze_backbone_for_stage2(model: nn.Module, unfreeze_from_layer: int = 4):
    """Unfreeze backbone layers starting from unfreeze_from_layer (P3/P4/P5) including base convs."""
    trainable_count = 0
    total_count = 0
    for name, param in model.named_parameters():
        total_count += param.numel()
        # Always train adapters and router
        if any(k in name for k in ("lora_A", "lora_B", "router", "molora")):
            param.requires_grad = True
            trainable_count += param.numel()
        elif "model." in name:
            parts = name.split(".")
            try:
                layer_idx = int(parts[1])
                if layer_idx >= unfreeze_from_layer:
                    param.requires_grad = True
                    trainable_count += param.numel()
                else:
                    param.requires_grad = False
            except (ValueError, IndexError):
                param.requires_grad = False
        else:
            param.requires_grad = False

    pct = (trainable_count / total_count) * 100.0 if total_count else 0.0
    print("=" * 75)
    print(f"[+] Stage 2 Backbone Unfreezing: Layers >= {unfreeze_from_layer} (P3, P4, P5, Neck, Head)")
    print(f"    - Total Parameters:     {total_count:,}")
    print(f"    - Trainable Parameters: {trainable_count:,} ({pct:.2f}% of total)")
    print(f"    - Frozen Early Layers:  {total_count - trainable_count:,} (Layers 0..{unfreeze_from_layer-1})")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Unfrozen Backbone Differential Fine-Tuning")
    parser.add_argument("--weights", type=str, required=True, help="Path to Stage 1 best.pt")
    parser.add_argument("--data", type=str, default="/scratch/alexgp008/yolo_unified/data.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.0001, help="Differential learning rate (default: 1e-4)")
    parser.add_argument("--unfreeze-from", type=int, default=4, help="Layer index to unfreeze from (default: 4 for P3+)")
    parser.add_argument("--project-dir", type=str, default="runs/train_molora/stage2_unfrozen")
    parser.add_argument("--run-name", type=str, default="yolo26m_molora_stage2_unfrozen")
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    inject_asymmetric_wisdom_loss(gamma=1.5)

    if HAS_WANDB:
        try:
            wb_run = wandb.init(
                project="DinoDental",
                name=args.run_name,
                group="yolo26m_molora",
                tags=["stage2", "unfrozen_backbone", "molora", "asymmetric_focal", "differential_lr"],
                config={
                    "stage": 2,
                    "unfreeze_from": args.unfreeze_from,
                    "lr": args.lr,
                    "epochs": args.epochs,
                    "batch": args.batch,
                    "imgsz": args.imgsz,
                    "weights": args.weights,
                },
                reinit=True,
            )
            print(f"[+] [W&B] Stage 2 Live Telemetry: {getattr(wb_run, 'url', '')}")
        except Exception as e:
            print(f"[!] W&B notice: {e}")

    print("=" * 80)
    print("      DinoDental Stage 2: Unfrozen Backbone + MoLoRA Differential Fine-Tuning")
    print(f"      Stage 1 Base Checkpoint: {args.weights}")
    print(f"      Unfreezing from Layer:   {args.unfreeze_from} (P3/P4/P5)")
    print(f"      Differential LR:         {args.lr} (Cosine Decay to {args.lr * 0.01})")
    print(f"      Resolution:              {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Epochs: {args.epochs}")
    print("=" * 80)

    model = YOLO(args.weights)
    unfreeze_backbone_for_stage2(model.model, unfreeze_from_layer=args.unfreeze_from)

    project_dir = Path(args.project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        patience=15,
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
        weight_decay=0.0005,
        freeze=args.unfreeze_from,
        mosaic=0.1,
        close_mosaic=10,
        mixup=0.0,
        erasing=0.10,
        degrees=8.0,
        scale=0.15,
        translate=0.10,
        fliplr=0.0,  # Strict anatomical integrity
        flipud=0.0,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

    if HAS_WANDB and wandb.run is not None:
        wandb.finish()

    print("\n[+] Stage 2 Fine-Tuning Successfully Completed!")


if __name__ == "__main__":
    main()

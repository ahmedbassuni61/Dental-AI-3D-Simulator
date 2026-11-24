#!/usr/bin/env python3
"""Stage 2: Differential Fine-Tuning of YOLO26-MoLoRA with Unfrozen Backbone.

Unfreezes intermediate and deep backbone feature layers (P3, P4, P5, Neck, Head)
at a differential learning rate (1e-4 decaying to 1e-6) while continuing to train
the 3 perspective-specialized MoLoRA adapters.

Key features:
- AsymmetricWisdomFocalBCE: Selectively scales positive loss for third molars (especially FDI 48)
  without inflating background anchor penalties.
- Preserves early feature extractors (Layers 0..3: P1, P2) frozen to retain high-frequency edge filters.
- Strict bilateral anatomical preservation: fliplr=0.0, flipud=0.0.
- Automatic verification of dataset 32-class FDI taxonomy.
- Standardized compact model export for production deployment in DinoDentalPipeline.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import yaml

def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return p.parents[4]

REPO_ROOT = get_repo_root()
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

# Canonical 32 permanent FDI tooth names (0-indexed)
FDI_NAMES_32: Dict[int, str] = {
    0: "18", 1: "17", 2: "16", 3: "15", 4: "14", 5: "13", 6: "12", 7: "11",
    8: "21", 9: "22", 10: "23", 11: "24", 12: "25", 13: "26", 14: "27", 15: "28",
    16: "38", 17: "37", 18: "36", 19: "35", 20: "34", 21: "33", 22: "32", 23: "31",
    24: "41", 25: "42", 26: "43", 27: "44", 28: "45", 29: "46", 30: "47", 31: "48",
}


class AsymmetricWisdomFocalBCE(nn.Module):
    """Asymmetric Focal Loss with selective positive weighting for wisdom teeth.

    Applies positive weight > 1.0 ONLY to positive targets (target_scores > 0) to boost
    recall for rare third molars (especially FDI 48) without penalizing negative background anchors.
    """

    def __init__(
        self,
        nc: int = 32,
        wisdom_pos_weights: Optional[Dict[int, float]] = None,
        gamma: float = 1.5,
    ):
        super().__init__()
        self.nc = nc
        self.gamma = gamma
        if wisdom_pos_weights is None:
            # FDI 18: idx 0, FDI 28: idx 15, FDI 38: idx 16, FDI 48: idx 31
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


def inject_asymmetric_wisdom_loss(
    wisdom_weights: Optional[Dict[int, float]] = None,
    gamma: float = 1.5,
):
    """Patch DetectionModel.init_criterion to activate AsymmetricWisdomFocalBCE."""
    orig_init_criterion = DetectionModel.init_criterion
    if wisdom_weights is None:
        wisdom_weights = {0: 2.5, 15: 2.5, 16: 2.5, 31: 3.0}

    def custom_init_criterion(self):
        crit = orig_init_criterion(self)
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


def resolve_stage1_checkpoint(path_str: Optional[str]) -> Path:
    """Resolve Stage 1 base checkpoint path across common locations."""
    if path_str:
        p = Path(path_str)
        if p.is_absolute() and p.exists():
            return p
        repo_p = REPO_ROOT / path_str
        if repo_p.exists():
            return repo_p
        if p.exists():
            return p.resolve()

    candidates = [
        REPO_ROOT / "runs" / "train_molora" / "stage1_frozen" / "weights" / "best.pt",
        REPO_ROOT / "weights" / "yolo_molora_stage1" / "best.pt",
        REPO_ROOT / "weights" / "molora" / "best.pt",
        REPO_ROOT / "weights" / "yolo" / "best.pt",
        Path("/nfs/slurm/alexgp008/DinoDental/runs/train_molora/stage1_frozen/weights/best.pt"),
        REPO_ROOT / "weights" / "yolo_views" / "front" / "best.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not locate Stage 1 checkpoint. Checked: {candidates}")


def resolve_dataset_config(data_str: Optional[str]) -> Path:
    """Resolve dataset YAML path with fallback candidates."""
    if data_str:
        p = Path(data_str)
        if p.is_absolute() and p.exists():
            return p
        repo_p = REPO_ROOT / data_str
        if repo_p.exists():
            return repo_p
        if p.exists():
            return p.resolve()

    candidates = [
        Path("/scratch/alexgp008/yolo_unified/data.yaml"),
        REPO_ROOT / "src" / "dinodental" / "models" / "yolo" / "configs" / "yolo_unified_32class.yaml",
        REPO_ROOT / "data" / "yolo_unified" / "data.yaml",
        REPO_ROOT / "configs" / "yolo_unified_32class.yaml",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not locate dataset configuration. Checked: {candidates}")


def verify_dataset_labels(data_yaml_path: Path) -> bool:
    """Verify that dataset YAML points to valid 32-class FDI taxonomy."""
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", {})
    nc = cfg.get("nc", len(names))
    if nc != 32:
        print(f"[!] Warning: Dataset YAML has nc={nc}, expected 32 FDI classes.")
        return False

    print(f"[+] Dataset YAML verified: {data_yaml_path} (32 FDI classes confirmed) ✅")
    return True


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


def export_inference_checkpoint(
    source_ckpt: Path,
    output_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Strip training optimizer states and export compact deployment checkpoint."""
    if not source_ckpt.exists():
        print(f"[!] Export source does not exist: {source_ckpt}")
        return output_path

    print(f"[+] Exporting clean deployment checkpoint from: {source_ckpt}")
    ckpt = torch.load(str(source_ckpt), map_location="cpu", weights_only=False)

    model = ckpt.get("ema") or ckpt.get("model")
    if hasattr(model, "eval"):
        model.eval()

    export_data = {
        "model": model,
        "date": ckpt.get("date"),
        "version": ckpt.get("version"),
        "nc": 32,
        "names": FDI_NAMES_32,
        "imgsz": 1024,
        "architecture": "YOLO26m-MoLoRA",
        "stage": 2,
        "metadata": metadata or {},
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export_data, str(output_path))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[+] Successfully exported compact champion checkpoint: {output_path} ({size_mb:.2f} MB) ✅")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Differential Fine-Tuning of YOLO26-MoLoRA")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to Stage 1 best.pt checkpoint",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to unified 32-class dataset data.yaml",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Stage 2 training epochs (default: 40)")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input resolution (default: 1024)")
    parser.add_argument("--lr", type=float, default=0.0001, help="Differential learning rate (default: 1e-4)")
    parser.add_argument("--unfreeze-from", type=int, default=4, help="Layer index to unfreeze from (default: 4 for P3+)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default: 15)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device or 'cpu'")
    parser.add_argument("--gamma", type=float, default=1.5, help="Focal loss gamma exponent (default: 1.5)")
    parser.add_argument("--w-18-28-38", type=float, default=2.5, help="Positive weight for teeth 18, 28, 38")
    parser.add_argument("--w-48", type=float, default=3.0, help="Positive weight for tooth 48")
    parser.add_argument(
        "--project-dir",
        type=str,
        default="runs/train_molora/stage2_unfrozen",
        help="Output project directory",
    )
    parser.add_argument("--run-name", type=str, default="yolo26m_molora_stage2_unfrozen", help="Run identifier")
    parser.add_argument(
        "--export-dir",
        type=str,
        default="weights/yolo_molora_32class",
        help="Directory to save deployment checkpoint",
    )
    args = parser.parse_args()

    weights_path = resolve_stage1_checkpoint(args.weights)
    data_path = resolve_dataset_config(args.data)
    verify_dataset_labels(data_path)

    wisdom_weights = {
        0: float(args.w_18_28_38),   # FDI 18
        15: float(args.w_18_28_38),  # FDI 28
        16: float(args.w_18_28_38),  # FDI 38
        31: float(args.w_48),        # FDI 48
    }

    inject_asymmetric_wisdom_loss(wisdom_weights=wisdom_weights, gamma=args.gamma)

    project_dir = Path(args.project_dir) if Path(args.project_dir).is_absolute() else REPO_ROOT / args.project_dir
    project_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("      DinoDental YOLO26-MoLoRA: Stage 2 Differential Fine-Tuning")
    print(f"      Stage 1 Base:   {weights_path}")
    print(f"      Dataset:        {data_path}")
    print(f"      Unfreeze From:  Layer {args.unfreeze_from} (P3/P4/P5, Neck, Head)")
    print(f"      Differential LR:{args.lr} (Cosine Decay to {args.lr * 0.01})")
    print(f"      Resolution:     {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Epochs: {args.epochs}")
    print(f"      Wisdom Weights: 18/28/38={args.w_18_28_38}x, 48={args.w_48}x (gamma={args.gamma})")
    print("=" * 80)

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
                    "weights": str(weights_path),
                    "wisdom_weights": wisdom_weights,
                },
                reinit=True,
            )
            print(f"[+] [W&B] Stage 2 Live Telemetry: {getattr(wb_run, 'url', '')}\n")
        except Exception as e:
            print(f"[!] Notice: W&B initialization skipped: {e}")

    # 1. Load model and unfreeze target layers
    model = YOLO(str(weights_path))
    unfreeze_backbone_for_stage2(model.model, unfreeze_from_layer=args.unfreeze_from)

    # 2. Run Stage 2 training
    print("\n[+] Commencing Stage 2 differential fine-tuning...")
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        patience=args.patience,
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
        fliplr=0.0,  # Strict anatomical bilateral preservation
        flipud=0.0,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

    if HAS_WANDB and wandb.run is not None:
        wandb.finish()

    # 3. Standardized Model Export
    best_train_ckpt = project_dir / "weights" / "best.pt"
    if best_train_ckpt.exists():
        export_dir = Path(args.export_dir) if Path(args.export_dir).is_absolute() else REPO_ROOT / args.export_dir
        exported_path = export_dir / "best.pt"
        export_inference_checkpoint(
            source_ckpt=best_train_ckpt,
            output_path=exported_path,
            metadata={
                "unfreeze_from": args.unfreeze_from,
                "wisdom_weights": wisdom_weights,
                "stage1_weights": str(weights_path),
            },
        )

    print(f"\n[+] Stage 2 Fine-Tuning Successfully Completed! Artifacts at: {project_dir}")


if __name__ == "__main__":
    main()

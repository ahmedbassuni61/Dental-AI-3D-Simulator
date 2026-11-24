#!/usr/bin/env python3
"""Stage 1: Train YOLO26 with MoLoRA (Mixture of LoRA Experts) with Frozen Backbone.

Freezes dense YOLO26 base weights to prevent catastrophic forgetting of sharp enamel
features, and injects 3 perspective-specialized LoRA experts (Upper=0, Lower=1, Front=2)
with Top-2 spatial routing into the bottleneck layers of backbone stages P3, P4, and P5.

Key architectural properties:
- Zero-initialized LoRA B matrices guarantee exact mathematical identity at Step 0.
- WisdomWeightedFocalBCE boosts under-represented third molars (<1.2% ground-truth support).
- Strict bilateral preservation (fliplr=0.0, flipud=0.0) maintains FDI quadrant integrity.
- Automatic 32-class template transplanting for 16-class view checkpoints.
- Production-grade deployment checkpoint export with complete FDI metadata.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from dinodental.models.yolo.moe.molora import inject_molora_to_yolo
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

# 3rd Molars (Wisdom Teeth) across the 4 quadrants
WISDOM_INDICES_32 = [0, 15, 16, 31]  # FDI 18, 28, 38, 48


class WisdomWeightedFocalBCE(nn.Module):
    """Focal Loss with positive class weighting tailored for wisdom teeth."""

    def __init__(
        self,
        nc: int = 32,
        wisdom_indices: Sequence[int] = WISDOM_INDICES_32,
        wisdom_weight: float = 2.5,
        gamma: float = 1.5,
    ):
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


def inject_wisdom_loss(
    wisdom_indices: Sequence[int] = WISDOM_INDICES_32,
    wisdom_weight: float = 2.5,
    gamma: float = 1.5,
):
    """Patch DetectionModel.init_criterion to activate WisdomWeightedFocalBCE."""
    orig_init_criterion = DetectionModel.init_criterion

    def custom_init_criterion(self):
        crit = orig_init_criterion(self)
        if isinstance(crit, E2ELoss):
            nc = getattr(crit.one2many, "nc", 32)
            custom_bce = WisdomWeightedFocalBCE(nc, wisdom_indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.one2many.bce = custom_bce
            crit.one2one.bce = custom_bce
            print(f"[+] Active Loss: E2ELoss with WisdomWeightedFocalBCE (nc={nc}, wisdom={wisdom_indices}, weight={wisdom_weight}x, gamma={gamma})")
        elif isinstance(crit, v8DetectionLoss):
            nc = getattr(crit, "nc", 32)
            custom_bce = WisdomWeightedFocalBCE(nc, wisdom_indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.bce = custom_bce
            print(f"[+] Active Loss: v8DetectionLoss with WisdomWeightedFocalBCE (nc={nc}, wisdom={wisdom_indices}, weight={wisdom_weight}x, gamma={gamma})")
        return crit

    DetectionModel.init_criterion = custom_init_criterion


def resolve_checkpoint_path(path_str: Optional[str]) -> Path:
    """Robustly resolve model checkpoint path across repository directories."""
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
        REPO_ROOT / "weights" / "yolo_views" / "front" / "best.pt",
        REPO_ROOT / "weights" / "yolo_views" / "upper" / "best.pt",
        REPO_ROOT / "weights" / "molora" / "best.pt",
        REPO_ROOT / "weights" / "yolo" / "best.pt",
        Path("/nfs/slurm/alexgp008/DinoDental/weights/yolo_views/front/best.pt"),
        REPO_ROOT / "yolo26m.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not resolve base weights checkpoint. Checked: {candidates}")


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


def load_and_transplant_model(weights_path: Path) -> YOLO:
    """Load base model, transplanting backbone into 32-class template if nc != 32."""
    print(f"[+] Loading base model weights: {weights_path}")
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    base_m = ckpt.get("model", None)
    m_nc = getattr(base_m, "nc", 32)

    if m_nc != 32:
        print(f"[+] Base checkpoint has nc={m_nc}. Transplanting backbone/neck into 32-class template...")
        front_template = REPO_ROOT / "weights" / "yolo_views" / "front" / "best.pt"
        if not front_template.exists():
            raise FileNotFoundError(f"Template required for 32-class transplant not found: {front_template}")

        model = YOLO(str(front_template))
        u_sd = base_m.state_dict() if hasattr(base_m, "state_dict") else base_m
        f_sd = model.model.state_dict()
        transferred = 0
        for k, v in u_sd.items():
            # Transfer all layers except final detection head classification convolution
            if not k.startswith("model.22") and k in f_sd and f_sd[k].shape == v.shape:
                f_sd[k] = v
                transferred += 1
        model.model.load_state_dict(f_sd)
        print(f"[+] Successfully transplanted {transferred} backbone/neck tensors into 32-class template! ✅")
        return model

    return YOLO(str(weights_path))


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
        "stage": 1,
        "metadata": metadata or {},
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export_data, str(output_path))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[+] Successfully exported compact checkpoint: {output_path} ({size_mb:.2f} MB) ✅")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Train YOLO26-MoLoRA with Frozen Backbone")
    parser.add_argument(
        "--base-weights",
        type=str,
        default=None,
        help="Path to pretrained dense YOLO26 base checkpoint",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to unified 32-class dataset data.yaml",
    )
    parser.add_argument("--num-experts", type=int, default=3, help="Number of LoRA experts (default: 3)")
    parser.add_argument("--top-k", type=int, default=2, help="Active experts per forward pass (default: 2)")
    parser.add_argument("--r", type=int, default=16, help="LoRA rank dimension (default: 16)")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA scaling factor (default: 32)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100)")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input resolution (default: 1024)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device or 'cpu'")
    parser.add_argument("--lr", type=float, default=0.001, help="Adapter learning rate (default: 1e-3)")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience (default: 30)")
    parser.add_argument("--no-wisdom-boost", action="store_true", help="Disable wisdom tooth focal weighting")
    parser.add_argument("--wisdom-weight", type=float, default=2.5, help="Wisdom positive weight (default: 2.5)")
    parser.add_argument("--gamma", type=float, default=1.5, help="Focal loss gamma exponent (default: 1.5)")
    parser.add_argument(
        "--project-dir",
        type=str,
        default="runs/train_molora/stage1_frozen",
        help="Output project directory",
    )
    parser.add_argument("--run-name", type=str, default="yolo26m_molora_stage1_frozen", help="Run identifier")
    parser.add_argument(
        "--export-dir",
        type=str,
        default="weights/yolo_molora_stage1",
        help="Directory to save deployment checkpoint",
    )
    args = parser.parse_args()

    weights_path = resolve_checkpoint_path(args.base_weights)
    data_path = resolve_dataset_config(args.data)
    verify_dataset_labels(data_path)

    project_dir = Path(args.project_dir) if Path(args.project_dir).is_absolute() else REPO_ROOT / args.project_dir
    project_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("      DinoDental YOLO26-MoLoRA: Stage 1 Training (Frozen Backbone)")
    print(f"      Base Weights: {weights_path}")
    print(f"      Dataset:      {data_path}")
    print(f"      MoLoRA Setup: {args.num_experts} experts, top-{args.top_k}, rank={args.r}, alpha={args.alpha}")
    print(f"      Resolution:   {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Epochs: {args.epochs}")
    print(f"      Wisdom Boost: {not args.no_wisdom_boost} (weight={args.wisdom_weight}x, gamma={args.gamma})")
    print("=" * 80)

    if not args.no_wisdom_boost:
        inject_wisdom_loss(
            wisdom_indices=WISDOM_INDICES_32,
            wisdom_weight=args.wisdom_weight,
            gamma=args.gamma,
        )

    if HAS_WANDB:
        try:
            wb_run = wandb.init(
                project="DinoDental",
                name=args.run_name,
                group="yolo26m_molora",
                tags=["stage1", "frozen_backbone", "molora", "3_experts", "wisdom_focal"],
                config={
                    "stage": 1,
                    "num_experts": args.num_experts,
                    "top_k": args.top_k,
                    "r": args.r,
                    "alpha": args.alpha,
                    "base_weights": str(weights_path),
                    "dataset": str(data_path),
                    "epochs": args.epochs,
                    "batch": args.batch,
                    "imgsz": args.imgsz,
                    "lr": args.lr,
                },
                reinit=True,
            )
            print(f"[+] [W&B] Live Telemetry: {getattr(wb_run, 'url', '')}\n")
        except Exception as e:
            print(f"[!] Notice: W&B initialization skipped: {e}")

    # 1. Load base model and transplant if needed
    model = load_and_transplant_model(weights_path)

    # 2. Inject MoLoRA adapters into backbone stages P3, P4, P5
    inject_molora_to_yolo(
        model=model.model,
        r=args.r,
        alpha=args.alpha,
        num_experts=args.num_experts,
        top_k=args.top_k,
        target_layers=(4, 6, 8),
    )

    # 3. Train only adapters + router with high stability
    print("\n[+] Commencing Stage 1 MoLoRA training...")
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
        weight_decay=0.0001,
        mosaic=0.2,
        close_mosaic=30,
        mixup=0.0,
        erasing=0.20,
        degrees=12.0,
        scale=0.20,
        translate=0.15,
        fliplr=0.0,  # Strict anatomical bilateral preservation
        flipud=0.0,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

    if HAS_WANDB and wandb.run is not None:
        wandb.finish()

    # 4. Standardized Model Export
    best_train_ckpt = project_dir / "weights" / "best.pt"
    if best_train_ckpt.exists():
        export_dir = Path(args.export_dir) if Path(args.export_dir).is_absolute() else REPO_ROOT / args.export_dir
        exported_path = export_dir / "best.pt"
        export_inference_checkpoint(
            source_ckpt=best_train_ckpt,
            output_path=exported_path,
            metadata={
                "r": args.r,
                "alpha": args.alpha,
                "num_experts": args.num_experts,
                "top_k": args.top_k,
                "base_weights": str(weights_path),
            },
        )

    print(f"\n[+] Stage 1 MoLoRA Training Successfully Completed! Artifacts at: {project_dir}")


if __name__ == "__main__":
    main()

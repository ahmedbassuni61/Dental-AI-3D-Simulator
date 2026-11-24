#!/usr/bin/env python3
"""Stage 3: 5-View Expansion & Fine-Tuning of YOLO26-MoLoRA with Unfrozen Backbone.

Warm-starts from Stage 2 champion checkpoint (Upper, Lower, Front specialists)
and surgically expands to 5 perspective experts (+Right Buccal, +Left Buccal)
while training intermediate and deep backbone feature layers (P3, P4, P5, Neck, Head)
at differential learning rate (1e-4 decaying to 1e-6).

Key features:
- Surgery expansion: Preserves trained weights of experts 0..2, warm-starts experts 3 and 4.
- AsymmetricWisdomFocalBCE: Boosts recall on impacted 3rd molars (FDI 18, 28, 38, 48).
- Strict bilateral anatomical preservation: fliplr=0.0, flipud=0.0.
- Top-2 active routing across 5 clinical domain specialists.
- Standardized compact model export for DinoDentalPipeline.
"""

from __future__ import annotations

import argparse
import os
import re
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

from dinodental.models.yolo.moe.molora import expand_molora_model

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
    """Asymmetric Focal Loss with selective positive weighting for wisdom teeth."""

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
            custom_bce = AsymmetricWisdomFocalBCE(nc, wisdom_weights, gamma=gamma)
            crit.one2many.bce = custom_bce
            crit.one2one.bce = custom_bce
            print(f"[+] Active Loss: E2ELoss with AsymmetricWisdomFocalBCE (nc={nc}, wisdom_weights={wisdom_weights}, gamma={gamma})")
        elif isinstance(crit, v8DetectionLoss):
            nc = getattr(crit, "nc", 32)
            custom_bce = AsymmetricWisdomFocalBCE(nc, wisdom_weights, gamma=gamma)
            crit.bce = custom_bce
            print(f"[+] Active Loss: v8DetectionLoss with AsymmetricWisdomFocalBCE (nc={nc}, wisdom_weights={wisdom_weights}, gamma={gamma})")
        return crit

    DetectionModel.init_criterion = custom_init_criterion


def resolve_checkpoint(path_str: Optional[str]) -> Path:
    """Resolve Stage 2 champion checkpoint."""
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
        Path("/nfs/slurm/alexgp008/DinoDental/runs/train_molora/stage2_unfrozen/weights/best.pt"),
        REPO_ROOT / "runs" / "train_molora" / "stage2_unfrozen" / "weights" / "best.pt",
        REPO_ROOT / "weights" / "molora" / "best.pt",
        REPO_ROOT / "weights" / "yolo" / "best.pt",
        REPO_ROOT / "weights" / "yolo_molora_32class" / "best.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not resolve Stage 2 checkpoint. Checked: {candidates}")


def resolve_dataset_config(data_str: Optional[str]) -> Path:
    """Resolve 5-view dataset configuration YAML path."""
    if data_str:
        p = Path(data_str)
        if p.is_absolute() and p.exists():
            return p
        repo_p = REPO_ROOT / data_str
        if repo_p.exists():
            return repo_p

    candidates = [
        Path("/scratch/alexgp008/yolo_unified_5views/data.yaml"),
        Path("/scratch/alexgp008/yolo_unified/data.yaml"),
        REPO_ROOT / "data" / "yolo_unified_5views" / "data.yaml",
        REPO_ROOT / "src" / "dinodental" / "models" / "yolo" / "configs" / "yolo_unified_32class.yaml",
        REPO_ROOT / "configs" / "yolo_unified_32class.yaml",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not resolve dataset YAML. Checked: {candidates}")


def verify_dataset_labels(data_yaml_path: Path) -> int:
    """Verify data.yaml matches 32 FDI classes."""
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    nc = data_cfg.get("nc", len(data_cfg.get("names", [])))
    print(f"[+] Dataset Config Verified: {data_yaml_path} (nc={nc})")
    assert nc == 32, f"Expected nc=32 for full clinical FDI taxonomy, found nc={nc}"
    return nc


def unfreeze_backbone_for_5views(model: nn.Module, unfreeze_from_layer: int = 4):
    """Unfreeze backbone layers >= 4, all 5 experts, and 5-way routers."""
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
    print(f"[+] 5-View Backbone Unfreezing: Layers >= {unfreeze_from_layer} (P3, P4, P5, Neck, Head)")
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
        "architecture": "YOLO26m-MoLoRA-5View",
        "stage": 3,
        "metadata": metadata or {},
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export_data, str(output_path))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[+] Successfully exported compact 5-view checkpoint: {output_path} ({size_mb:.2f} MB) ✅")
    return output_path


def resolve_api_key() -> Optional[str]:
    """Resolve W&B API key from environment or ~/.secrets.env."""
    for env_var in ("WANDB_API_KEY", "WANDB_KEY"):
        val = os.environ.get(env_var)
        if val:
            return val

    secrets_file = Path.home() / ".secrets.env"
    if secrets_file.exists():
        try:
            content = secrets_file.read_text(encoding="utf-8")
            for line in content.splitlines():
                m = re.match(r'^\s*(?:export\s+)?WANDB_API_KEY\s*=\s*["\']?([^"\'\s]+)', line)
                if m and m.group(1):
                    return m.group(1)
        except Exception:
            pass
    return None


def main():
    parser = argparse.ArgumentParser(description="Stage 3: 5-View Expansion of YOLO26-MoLoRA")
    parser.add_argument("--weights", type=str, default=None, help="Path to Stage 2 champion best.pt")
    parser.add_argument("--data", type=str, default=None, help="Path to 5-view data.yaml")
    parser.add_argument("--num-experts", type=int, default=5, help="Total experts (default: 5)")
    parser.add_argument("--top-k", type=int, default=2, help="Active experts per forward pass (default: 2)")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs (default: 40)")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input resolution (default: 1024)")
    parser.add_argument("--lr", type=float, default=0.0001, help="Differential learning rate (default: 1e-4)")
    parser.add_argument("--unfreeze-from", type=int, default=4, help="Layer index to unfreeze from (default: 4)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default: 15)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device or 'cpu'")
    parser.add_argument("--gamma", type=float, default=1.5, help="Focal loss gamma exponent (default: 1.5)")
    parser.add_argument("--w-18-28-38", type=float, default=2.5, help="Positive weight for teeth 18, 28, 38")
    parser.add_argument("--w-48", type=float, default=3.0, help="Positive weight for tooth 48")
    parser.add_argument(
        "--project-dir",
        type=str,
        default="runs/train_molora/stage3_5views_unfrozen",
        help="Output project directory",
    )
    parser.add_argument("--run-name", type=str, default="yolo26m_molora_stage3_5views", help="Run identifier")
    parser.add_argument(
        "--export-dir",
        type=str,
        default="weights/yolo_molora_5views_32class",
        help="Directory to save deployment checkpoint",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export compact deployment checkpoint from existing trained weights without training",
    )
    args = parser.parse_args()

    project_dir = Path(args.project_dir) if Path(args.project_dir).is_absolute() else REPO_ROOT / args.project_dir
    if args.export_only:
        source_ckpt = project_dir / "weights" / "best.pt"
        if not source_ckpt.exists() and args.weights:
            source_ckpt = Path(args.weights)
        export_dir = Path(args.export_dir) if Path(args.export_dir).is_absolute() else REPO_ROOT / args.export_dir
        exported_path = export_dir / "best.pt"
        export_inference_checkpoint(
            source_ckpt=source_ckpt,
            output_path=exported_path,
            metadata={
                "num_experts": args.num_experts,
                "top_k": args.top_k,
                "unfreeze_from": args.unfreeze_from,
            },
        )
        print(f"[+] Exported compact deployment model: {exported_path}")
        return

    weights_path = resolve_checkpoint(args.weights)
    data_path = resolve_dataset_config(args.data)
    verify_dataset_labels(data_path)

    wisdom_weights = {
        0: float(args.w_18_28_38),   # FDI 18
        15: float(args.w_18_28_38),  # FDI 28
        16: float(args.w_18_28_38),  # FDI 38
        31: float(args.w_48),        # FDI 48
    }

    project_dir = Path(args.project_dir) if Path(args.project_dir).is_absolute() else REPO_ROOT / args.project_dir
    project_dir.mkdir(parents=True, exist_ok=True)

    inject_asymmetric_wisdom_loss(wisdom_weights=wisdom_weights, gamma=args.gamma)

    if HAS_WANDB:
        base_url = os.environ.get("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        os.environ["WANDB_BASE_URL"] = base_url
        api_key = resolve_api_key()
        if api_key:
            try:
                wandb.login(host=base_url, key=api_key)
            except Exception as e:
                print(f"[*] W&B login notice: {e}")

        try:
            wb_run = wandb.init(
                project="DinoDental",
                entity=os.environ.get("WANDB_ENTITY", "Shanicer"),
                name=args.run_name,
                group="yolo26m_molora",
                tags=["stage3", "5views", "lateral_expansion", "unfrozen_backbone", "wisdom_focal"],
                config={
                    "stage": 3,
                    "num_experts": args.num_experts,
                    "top_k": args.top_k,
                    "base_weights": str(weights_path),
                    "dataset": str(data_path),
                    "epochs": args.epochs,
                    "batch": args.batch,
                    "imgsz": args.imgsz,
                    "lr": args.lr,
                    "unfreeze_from": args.unfreeze_from,
                },
                reinit=True,
            )
            print(f"[+] [W&B] Clean Telemetry Run: {getattr(wb_run, 'url', '')}\n")
        except Exception as e:
            print(f"[!] Notice: W&B initialization skipped: {e}")

    # 1. Load model and apply warm-start surgery to expand to 5 experts
    print(f"\n[+] Loading Stage 2 checkpoint from: {weights_path}")
    model = YOLO(str(weights_path))

    print(f"[+] Applying warm-start surgery: expanding MoLoRA to {args.num_experts} experts (top_k={args.top_k})...")
    expand_molora_model(model.model, target_experts=args.num_experts, top_k=args.top_k)

    # 2. Unfreeze backbone layers >= 4, all 5 experts, and 5-way router
    unfreeze_backbone_for_5views(model.model, unfreeze_from_layer=args.unfreeze_from)

    # 3. Disable Ultralytics native wandb plots/media logger to match custom telemetry schema
    try:
        from ultralytics.utils import SETTINGS
        SETTINGS["wandb"] = False
        print("[+] Ultralytics default SETTINGS['wandb'] set to False (bypassing raw media uploads) ✅")
    except Exception as e:
        print(f"[!] Notice: Could not update Ultralytics SETTINGS: {e}")

    # Custom W&B telemetry callback: clean metric names without '(B)', adds fitness, zero batch images
    def custom_wandb_callback(trainer):
        if not HAS_WANDB or wandb.run is None:
            return

        epoch = trainer.epoch + 1

        # Standardize metric keys (remove '(B)', ensure exact names)
        p = float(trainer.metrics.get("metrics/precision(B)", trainer.metrics.get("metrics/precision", 0.0)))
        r = float(trainer.metrics.get("metrics/recall(B)", trainer.metrics.get("metrics/recall", 0.0)))
        m50 = float(trainer.metrics.get("metrics/mAP50(B)", trainer.metrics.get("metrics/mAP50", 0.0)))
        m50_95 = float(trainer.metrics.get("metrics/mAP50-95(B)", trainer.metrics.get("metrics/mAP50-95", 0.0)))

        fit = getattr(trainer, "fitness", None)
        if fit is None or not isinstance(fit, (int, float)):
            fit = 0.1 * m50 + 0.9 * m50_95
        else:
            fit = float(fit)

        payload = {
            "epoch": epoch,
            "metrics/recall": r,
            "metrics/precision": p,
            "metrics/mAP50": m50,
            "metrics/mAP50-95": m50_95,
            "fitness": fit,
            "val/box_loss": float(trainer.metrics.get("val/box_loss", 0.0)),
            "val/cls_loss": float(trainer.metrics.get("val/cls_loss", 0.0)),
            "val/dfl_loss": float(trainer.metrics.get("val/dfl_loss", trainer.metrics.get("val/l1_loss", 0.0))),
        }

        if hasattr(trainer, "tloss") and trainer.tloss is not None:
            try:
                train_losses = trainer.label_loss_items(trainer.tloss, prefix="train")
                for k, v in train_losses.items():
                    clean_k = "train/dfl_loss" if k == "train/l1_loss" else k
                    payload[clean_k] = float(v)
            except Exception:
                pass

        if hasattr(trainer, "lr") and trainer.lr:
            for k, v in trainer.lr.items():
                payload[k] = float(v)

        wandb.log(payload, step=epoch)
        print(
            f"[+] [W&B Epoch {epoch:02d}] "
            f"recall={r:.4f} | precision={p:.4f} | mAP50={m50:.4f} | mAP50-95={m50_95:.4f} | fitness={fit:.4f}"
        )

    model.add_callback("on_fit_epoch_end", custom_wandb_callback)

    # 4. Launch training
    print("\n[+] Commencing Stage 3 (5-View) differential fine-tuning...")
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
        fliplr=0.0,  # Strict bilateral anatomical preservation
        flipud=0.0,
        val=True,
        plots=False,  # Do not output batch image mosaics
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
                "num_experts": args.num_experts,
                "top_k": args.top_k,
                "dataset": str(data_path),
                "unfreeze_from": args.unfreeze_from,
                "wisdom_weights": wisdom_weights,
            },
        )
    print("\n[+] Stage 3 (5-View) Training & Export Finished Successfully! 🎉\n")


if __name__ == "__main__":
    main()

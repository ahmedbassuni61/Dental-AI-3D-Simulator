#!/usr/bin/env python3
"""Train YOLO26m on a single intraoral view matching the exact Kaggle champion recipe
with Wisdom-Weighted Focal Loss and real-time Weights & Biases telemetry.

- Architecture: YOLO26m (yolo26m.pt)
- Loss: WisdomWeightedFocalBCE (wisdom classes weighted 2.5x, gamma=1.5)
- Telemetry: Real-time dual-hook W&B sync streaming both train and val losses + metrics every epoch
- Strict FDI anatomy: fliplr=0.0, flipud=0.0
- Immediate post-training test set evaluation (split='test', imgsz=640)
"""

import argparse
import csv
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn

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

DATA_CONFIGS = {
    "lower": Path("/scratch/alexgp008/yolo_views/lower/data.yaml"),
    "front": Path("/scratch/alexgp008/yolo_views/front/data.yaml"),
    "upper": Path("/scratch/alexgp008/yolo_views/upper/data.yaml"),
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


def inject_wisdom_loss(view: str = "lower", wisdom_weight: float = 2.5, gamma: float = 1.5):
    """Patch Ultralytics DetectionModel to use WisdomWeightedFocalBCE.
    
    Correctly maps wisdom tooth classes in each clinical view:
    - lower: 48 (idx 0) and 38 (idx 15)
    - upper: 18 (idx 0) and 28 (idx 15)
    - front: 18 (idx 0), 28 (idx 15), 38 (idx 16), 48 (idx 31)
    """
    wisdom_map = {
        "lower": [0, 15],          # FDI 48 (idx 0), FDI 38 (idx 15)
        "upper": [0, 15],          # FDI 18 (idx 0), FDI 28 (idx 15)
        "front": [0, 15, 16, 31],  # FDI 18 (idx 0), 28 (idx 15), 38 (idx 16), 48 (idx 31)
    }
    indices = wisdom_map.get(view.lower(), [0, 15])
    orig_init_criterion = DetectionModel.init_criterion

    def custom_init_criterion(self):
        crit = orig_init_criterion(self)
        if isinstance(crit, E2ELoss):
            nc = getattr(crit.one2many, "nc", 16)
            custom_bce = WisdomWeightedFocalBCE(nc, indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.one2many.bce = custom_bce
            crit.one2one.bce = custom_bce
            print(f"[+] Active Loss: E2ELoss with WisdomWeightedFocalBCE (nc={nc}, wisdom={indices}, weight={wisdom_weight}x, gamma={gamma})")
        elif isinstance(crit, v8DetectionLoss):
            nc = getattr(crit, "nc", 16)
            custom_bce = WisdomWeightedFocalBCE(nc, indices, wisdom_weight=wisdom_weight, gamma=gamma)
            crit.bce = custom_bce
            print(f"[+] Active Loss: v8DetectionLoss with WisdomWeightedFocalBCE (nc={nc}, wisdom={indices}, weight={wisdom_weight}x, gamma={gamma})")
        return crit

    DetectionModel.init_criterion = custom_init_criterion
    print(f"[+] Injected Wisdom-Weighted Focal Loss patch for view: [{view.upper()}] (wisdom_teeth={indices}, weight={wisdom_weight}x, gamma={gamma})")


class WandbLiveSync:
    """Watches results.csv in real time and streams both train and validation losses/metrics to W&B."""
    def __init__(self, run_dir: Path, poll_interval: float = 2.0):
        self.run_dir = run_dir
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread = None
        self._logged_epochs = set()

    def sync_once(self):
        if not HAS_WANDB or not getattr(wandb, "run", None):
            return

        csv_candidates = list(self.run_dir.glob("**/results.csv"))
        if not csv_candidates and (self.run_dir / "results.csv").exists():
            csv_candidates = [self.run_dir / "results.csv"]
        if not csv_candidates:
            return
        csv_path = max(csv_candidates, key=lambda p: p.stat().st_mtime)

        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for raw_row in reader:
                    row = {k.strip(): v.strip() for k, v in raw_row.items() if k and v}
                    if "epoch" not in row:
                        continue
                    try:
                        epoch = int(row["epoch"])
                    except ValueError:
                        continue

                    if epoch in self._logged_epochs:
                        continue

                    log_dict = {"epoch": epoch}
                    for k, v in row.items():
                        if k == "epoch":
                            continue
                        try:
                            log_dict[k] = float(v)
                        except (ValueError, TypeError):
                            pass

                    # Standard clean capitalized aliases for W&B workspace dashboards
                    train_cls = log_dict.get("train/cls_loss")
                    val_cls = log_dict.get("val/cls_loss")
                    train_box = log_dict.get("train/box_loss")
                    val_box = log_dict.get("val/box_loss")
                    train_dfl = log_dict.get("train/dfl_loss")
                    val_dfl = log_dict.get("val/dfl_loss")
                    p = log_dict.get("metrics/precision(B)")
                    r = log_dict.get("metrics/recall(B)")
                    m50 = log_dict.get("metrics/mAP50(B)")
                    m95 = log_dict.get("metrics/mAP50-95(B)")

                    if train_cls is not None:
                        log_dict["Train/Classification_Loss"] = train_cls
                    if val_cls is not None:
                        log_dict["Val/Classification_Loss"] = val_cls
                    if train_box is not None:
                        log_dict["Train/Box_Loss"] = train_box
                    if val_box is not None:
                        log_dict["Val/Box_Loss"] = val_box
                    if train_dfl is not None:
                        log_dict["Train/DFL_Loss"] = train_dfl
                    if val_dfl is not None:
                        log_dict["Val/DFL_Loss"] = val_dfl

                    if p is not None:
                        log_dict["Metrics/Precision"] = p
                    if r is not None:
                        log_dict["Metrics/Recall"] = r
                    if m50 is not None:
                        log_dict["Metrics/mAP50"] = m50
                    if m95 is not None:
                        log_dict["Metrics/mAP50-95"] = m95
                    if m50 is not None and m95 is not None:
                        log_dict["Metrics/Fitness"] = 0.1 * m50 + 0.9 * m95

                    wandb.log(log_dict, step=epoch)
                    self._logged_epochs.add(epoch)
                    print(f"[+] W&B Synced Epoch {epoch}: Train Cls={train_cls:.4f}, Val Cls={val_cls:.4f}, Precision={p:.4f}, Recall={r:.4f}, mAP50-95={m95:.4f}")
        except Exception as e:
            pass

    def start(self):
        self._stop_event.clear()
        def _loop():
            while not self._stop_event.is_set():
                self.sync_once()
                self._stop_event.wait(self.poll_interval)
            self.sync_once()

        self._thread = threading.Thread(target=_loop, daemon=True, name="WandbLiveSync")
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self.sync_once()


def main():
    parser = argparse.ArgumentParser(description="Train YOLO26m matching Kaggle champion recipe with Wisdom Boost")
    parser.add_argument("--view", type=str, required=True, choices=["lower", "front", "upper"], help="View name")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input resolution")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index")
    parser.add_argument("--base-model", type=str, default="yolo26m.pt", help="Base model architecture / weights")
    parser.add_argument("--wisdom-boost", action="store_true", default=True, help="Enable Wisdom-Weighted Focal Loss")
    parser.add_argument("--no-wisdom-boost", dest="wisdom_boost", action="store_false", help="Disable Wisdom Boost")
    parser.add_argument("--wisdom-weight", type=float, default=2.5, help="Positive loss weight multiplier for wisdom teeth")
    parser.add_argument("--focal-gamma", type=float, default=1.5, help="Focal loss gamma focusing parameter")
    parser.add_argument("--cos-lr", action="store_true", default=True, help="Enable Cosine Learning Rate Decay")
    parser.add_argument("--no-cos-lr", dest="cos_lr", action="store_false", help="Disable Cosine Learning Rate Decay")
    parser.add_argument("--mosaic", type=float, default=0.2, help="Mosaic augmentation probability")
    parser.add_argument("--close-mosaic", type=int, default=50, help="Epochs before end to disable mosaic")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup augmentation probability")
    parser.add_argument("--erasing", type=float, default=0.2, help="Random erasing probability (simulates missing teeth)")
    parser.add_argument("--degrees", type=float, default=10.0, help="Rotation degrees augmentation")
    parser.add_argument("--translate", type=float, default=0.15, help="Translation augmentation fraction")
    parser.add_argument("--scale", type=float, default=0.20, help="Scale augmentation fraction")
    parser.add_argument("--run-name", type=str, default="yolo26m_run", help="Subdirectory name for run")
    parser.add_argument("--project-dir", type=str, default=None, help="Root project output directory")
    args = parser.parse_args()

    view = args.view.lower()
    data_yaml = DATA_CONFIGS[view]
    if not data_yaml.exists():
        print(f"[!] Dataset config not found: {data_yaml}")
        sys.exit(1)

    project_dir = Path(args.project_dir).resolve() if args.project_dir else (REPO_ROOT / "runs" / "train_scratch" / view).resolve()
    run_name = args.run_name
    target_run_dir = project_dir / run_name
    if target_run_dir.exists():
        try:
            shutil.rmtree(target_run_dir)
            print(f"[*] Cleared previous run directory for a clean start: {target_run_dir}")
        except Exception as e:
            print(f"[!] Warning clearing run dir: {e}")

    print("=" * 80)
    print(f"   Starting YOLO26m Training for View: [{view.upper()}] | Run: {run_name}")
    print(f"   Base Model: {args.base_model} | Dataset: {data_yaml}")
    print(f"   Resolution: {args.imgsz}x{args.imgsz} | Batch: {args.batch} | Epochs: {args.epochs} | Patience: {args.patience}")
    print(f"   Wisdom Boost: {args.wisdom_boost} (Weight={args.wisdom_weight}x, Gamma={args.focal_gamma})")
    print(f"   mosaic: {args.mosaic} | close_mosaic: {args.close_mosaic} | mixup: {args.mixup} | erasing: {args.erasing}")
    print(f"   degrees: {args.degrees} | scale: {args.scale} | translate: {args.translate}")
    print("=" * 80)

    # 1. Inject Wisdom-Weighted Focal Loss
    if args.wisdom_boost:
        inject_wisdom_loss(view=view, wisdom_weight=args.wisdom_weight, gamma=args.focal_gamma)

    # 2. Initialize Weights & Biases
    wb_sync = None
    if HAS_WANDB:
        try:
            wb_run = wandb.init(
                project="DinoDental",
                name=f"yolo26m_{view}_wisdom_boost",
                group="yolo26m_views",
                tags=[view, "yolo26m", "wisdom_boost", "focal_loss"],
                config={
                    "view": view,
                    "epochs": args.epochs,
                    "patience": args.patience,
                    "batch": args.batch,
                    "imgsz": args.imgsz,
                    "wisdom_boost": args.wisdom_boost,
                    "wisdom_weight": args.wisdom_weight,
                    "focal_gamma": args.focal_gamma,
                    "cos_lr": args.cos_lr,
                    "fliplr": 0.0,
                    "flipud": 0.0,
                    "mosaic": args.mosaic,
                    "close_mosaic": args.close_mosaic,
                    "mixup": args.mixup,
                    "erasing": args.erasing,
                },
                reinit=True,
            )
            wb_url = getattr(wb_run, "url", getattr(wb_run, "get_url", lambda: "")())
            print(f"[+] Weights & Biases Live Session Active! URL: {wb_url}")
            wb_sync = WandbLiveSync(run_dir=project_dir, poll_interval=2.0).start()
        except Exception as e:
            print(f"[!] W&B init notice: {e}")

    # 3. Load base model
    base_path = Path(args.base_model)
    if not base_path.is_absolute() and (REPO_ROOT / base_path).exists():
        base_path = REPO_ROOT / base_path

    model = YOLO(str(base_path))

    # 4. Attach epoch callback for instant validation metric logging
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

    # 5. Execute model training
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        save=True,
        save_period=10,
        plots=True,
        cos_lr=args.cos_lr,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        mixup=args.mixup,
        erasing=args.erasing,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=2.0,
        flipud=0.0,
        fliplr=0.0,  # CRITICAL: Strict 0.0 for bilateral FDI tooth anatomy
        hsv_h=0.015,
        hsv_s=0.2,
        hsv_v=0.2,
        workers=4,
    )

    # Finalize live telemetry
    if wb_sync is not None:
        wb_sync.stop()

    save_dir = getattr(results, "save_dir", None) or getattr(model.trainer, "save_dir", str(target_run_dir))
    best_weights = Path(save_dir) / "weights" / "best.pt"
    canonical_best = project_dir / "best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, canonical_best)
        eval_weight = canonical_best
        print(f"[+] Canonical best checkpoint saved at: {canonical_best}")
    else:
        eval_weight = Path(save_dir) / "weights" / "last.pt"
        if eval_weight.exists():
            shutil.copy2(eval_weight, canonical_best)
            print(f"[+] Fallback last checkpoint saved at: {canonical_best}")

    # 6. Immediate Hold-out Test Set Evaluation (Pure YOLO, no SAM, matching Kaggle test benchmark)
    print(f"\n{'='*80}")
    print(f"[*] Running YOLO-Only Evaluation on 100 Hold-out Test Patients (split='test', imgsz={args.imgsz})...")
    print(f"{'='*80}")
    best_model = YOLO(str(eval_weight))
    metrics = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=8,
        device=args.device,
        plots=False,
        project=str(project_dir),
        name="test_eval",
    )

    mp = float(metrics.box.mp)
    mr = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    fitness = 0.1 * map50 + 0.9 * map50_95

    test_record = {
        "Model": "YOLO26m",
        "View": view.upper(),
        "Classes": len(metrics.nt_per_class) if getattr(metrics, "nt_per_class", None) is not None else (32 if view == "front" else 16),
        "Precision": mp,
        "Recall": mr,
        "mAP50": map50,
        "mAP50_95": map50_95,
        "Fitness": fitness,
        "WisdomBoost": args.wisdom_boost,
        "WisdomWeight": args.wisdom_weight if args.wisdom_boost else 1.0,
        "FocalGamma": args.focal_gamma if args.wisdom_boost else 0.0,
    }

    test_json = project_dir / "yolo_test_metrics.json"
    with open(test_json, "w", encoding="utf-8") as f:
        json.dump(test_record, f, indent=2)

    print(f"\n[+] YOLO-Only Test Evaluation for [{view.upper()}]:")
    print(f"    Precision: {mp:.4f} | Recall: {mr:.4f} | mAP@50: {map50:.4f} | mAP@50-95: {map50_95:.4f} | Fitness: {fitness:.4f}")

    if HAS_WANDB and getattr(wandb, "run", None):
        try:
            # Upload summary metrics and plots
            wandb.run.summary["test/Precision"] = mp
            wandb.run.summary["test/Recall"] = mr
            wandb.run.summary["test/mAP50"] = map50
            wandb.run.summary["test/mAP50-95"] = map50_95
            wandb.run.summary["test/Fitness"] = fitness
            
            for plot_name in ["results.png", "confusion_matrix.png", "F1_curve.png", "PR_curve.png"]:
                p_file = Path(save_dir) / plot_name
                if p_file.exists():
                    wandb.log({f"plots/{plot_name}": wandb.Image(str(p_file))})
            wandb.finish()
            print("[+] Weights & Biases run closed cleanly.")
        except Exception as e:
            print(f"[!] W&B finalize notice: {e}")

    print(f"\n[+] Training and YOLO test evaluation complete for view: [{view.upper()}]!\n")


if __name__ == "__main__":
    main()

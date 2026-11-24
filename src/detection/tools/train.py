# Copyright (c) OpenMMLab. All rights reserved.
import os
import sys
import shutil
import time
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'

# Ensure detection/ and DinoDental/ are in sys.path
_current_dir = Path(__file__).resolve().parent
_detection_root = _current_dir.parent
_repo_root = _detection_root.parent
for _p in [str(_detection_root), str(_repo_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Auto-copy custom DinoDental backbones into mmdet site-packages
try:
    import mmdet
    _site_backbones = Path(mmdet.__file__).resolve().parent / 'models' / 'backbones'
    _local_backbones = _detection_root / 'mmdet' / 'models' / 'backbones'
    if _site_backbones.exists() and _local_backbones.exists():
        for _f in _local_backbones.glob('*.py'):
            if _f.name != '__init__.py':
                shutil.copy2(_f, _site_backbones / _f.name)
except Exception:
    pass

# Safely rewrite dinov3 files if needed for PyTorch < 2.4 compatibility
def _patch_dinov3_repo():
    _clean_hubconf = (
        "# Clean DINOv3 hubconf for DinoDental\n"
        "from dinov3.hub.backbones import (\n"
        "    dinov3_convnext_base,\n"
        "    dinov3_convnext_large,\n"
        "    dinov3_convnext_small,\n"
        "    dinov3_convnext_tiny,\n"
        "    dinov3_vit7b16,\n"
        "    dinov3_vitb16,\n"
        "    dinov3_vith16plus,\n"
        "    dinov3_vitl16,\n"
        "    dinov3_vitl16plus,\n"
        "    dinov3_vits16,\n"
        "    dinov3_vits16plus,\n"
        ")\n\n"
        "dependencies = ['torch', 'numpy']\n"
    )
    for _d in ['dinov3', '../dinov3', '/kaggle/working/dinov3', os.environ.get('DINOV3_PATH', '')]:
        if not _d:
            continue
        _base = Path(_d)
        _hubconf = _base / 'hubconf.py'
        if _hubconf.exists():
            try:
                _text = _hubconf.read_text(encoding='utf-8')
                if '# Clean DINOv3 hubconf for DinoDental' not in _text:
                    _hubconf.write_text(_clean_hubconf, encoding='utf-8')
                    print(f"[Compatibility] Cleaned {_hubconf} for DINOv3 backbone loading.")
            except Exception:
                pass
        for _block in [_base / 'dinov3' / 'layers' / 'block.py', _base / 'layers' / 'block.py']:
            if _block.exists():
                try:
                    _btext = _block.read_text(encoding='utf-8')
                    if 'torch._dynamo.config.accumulated_cache_size_limit = 1024' in _btext and 'try:' not in _btext:
                        _btext = _btext.replace(
                            'torch._dynamo.config.accumulated_cache_size_limit = 1024',
                            'try:\n    torch._dynamo.config.accumulated_cache_size_limit = 1024\nexcept Exception:\n    pass'
                        )
                        _block.write_text(_btext, encoding='utf-8')
                        print(f"[Compatibility] Patched {_block} for PyTorch < 2.4.")
                except Exception:
                    pass

_patch_dinov3_repo()

# Backward compatibility for PyTorch < 2.4
import functools
import torch
import torch.amp
import torch.cuda.amp

_orig_fwd = getattr(torch.cuda.amp, 'custom_fwd', None)
_orig_bwd = getattr(torch.cuda.amp, 'custom_bwd', None)

def _compat_custom_fwd(fwd=None, **kwargs):
    kwargs.pop('device_type', None)
    if _orig_fwd is None:
        return (lambda f: f) if fwd is None else fwd
    if fwd is None:
        return functools.partial(_orig_fwd, **kwargs)
    return _orig_fwd(fwd, **kwargs)

def _compat_custom_bwd(bwd=None, **kwargs):
    kwargs.pop('device_type', None)
    if _orig_bwd is None:
        return (lambda f: f) if bwd is None else bwd
    if bwd is None:
        return functools.partial(_orig_bwd)
    return _orig_bwd(bwd)

torch.cuda.amp.custom_fwd = _compat_custom_fwd
torch.cuda.amp.custom_bwd = _compat_custom_bwd
torch.amp.custom_fwd = _compat_custom_fwd
torch.amp.custom_bwd = _compat_custom_bwd

# Backward compatibility for torch._dynamo.config in PyTorch < 2.4
if hasattr(torch, '_dynamo') and hasattr(torch._dynamo, 'config'):
    try:
        _dynamo_cfg = torch._dynamo.config
        _dynamo_cls = type(_dynamo_cfg)
        _orig_dynamo_setattr = _dynamo_cls.__setattr__

        def _safe_dynamo_setattr(self, name, value):
            try:
                _orig_dynamo_setattr(self, name, value)
            except AttributeError:
                self.__dict__[name] = value

        _dynamo_cls.__setattr__ = _safe_dynamo_setattr
        setattr(_dynamo_cfg, 'accumulated_cache_size_limit', 1024)
        setattr(_dynamo_cfg, 'automatic_dynamic_shapes', False)
    except Exception:
        pass


# Global precision and recall metrics extracted from COCOeval
_LAST_COCO_PRECISION = 0.0
_LAST_COCO_RECALL = 0.0

def _patch_cocoeval_silent():
    """Silence pycocotools COCOeval.summarize to eliminate the verbose 12-line print block,
    while capturing exact Precision and Recall metrics for telemetry and W&B/HF."""
    try:
        from pycocotools.cocoeval import COCOeval
        import io
        import contextlib
        import numpy as np

        orig_summarize = COCOeval.summarize

        def silent_summarize(self):
            global _LAST_COCO_PRECISION, _LAST_COCO_RECALL
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                orig_summarize(self)

            try:
                if hasattr(self, 'eval') and isinstance(self.eval, dict):
                    prec = self.eval.get('precision', None)
                    if prec is not None and isinstance(prec, np.ndarray):
                        # Shape: [T, R, K, A, M] -> IoU=0.50, all recall, all K, area=all (0), maxDets=1000 (-1)
                        p50 = prec[0, :, :, 0, -1] if prec.ndim == 5 else prec
                        valid_p = p50[p50 > -1]
                        if len(valid_p) > 0:
                            _LAST_COCO_PRECISION = float(np.mean(valid_p))

                    rec = self.eval.get('recall', None)
                    if rec is not None and isinstance(rec, np.ndarray):
                        # Recall across all IoUs, maxDets=1000 (-1)
                        r_arr = rec[:, :, 0, -1] if rec.ndim == 4 else rec
                        valid_r = r_arr[r_arr > -1]
                        if len(valid_r) > 0:
                            _LAST_COCO_RECALL = float(np.mean(valid_r))

                # Fallback to stats if eval array was not accessible
                if _LAST_COCO_RECALL == 0.0 and hasattr(self, 'stats') and len(self.stats) > 8:
                    if self.stats[8] > -1:
                        _LAST_COCO_RECALL = float(self.stats[8])
                    elif self.stats[6] > -1:
                        _LAST_COCO_RECALL = float(self.stats[6])

                if _LAST_COCO_PRECISION == 0.0 and hasattr(self, 'stats') and len(self.stats) > 1:
                    if self.stats[1] > -1:
                        _LAST_COCO_PRECISION = float(self.stats[1])
            except Exception:
                pass

        COCOeval.summarize = silent_summarize
        print("[Telemetry] Silenced raw COCOeval 12-line printout; activated clean streamlined metrics.")
    except Exception as e:
        print(f"[Telemetry] Notice on pycocotools patching: {e}")

_patch_cocoeval_silent()


import argparse
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.runner import Runner
from mmdet.utils import setup_cache_size_limit_of_dynamo


def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='enable automatically scaling LR.')
    parser.add_argument(
        '--resume',
        nargs='?',
        type=str,
        const='auto',
        help='If specify checkpoint path, resume from it, while if not '
        'specify, try to auto resume from the latest checkpoint '
        'in the work dir.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from tqdm import tqdm


@HOOKS.register_module()
class VisualProgressBarHook(Hook):
    """Live visual progress bar in terminal and Jupyter notebook with multi-GPU Rank 0 gating."""
    def __init__(self):
        self.pbar = None
        self.val_pbar = None

    def _is_rank0(self):
        try:
            from mmengine.dist import is_main_process
            return is_main_process()
        except Exception:
            return True

    def before_train_epoch(self, runner):
        if not self._is_rank0():
            return
        total = len(runner.train_dataloader) if getattr(runner, 'train_dataloader', None) is not None else None
        epoch = (runner.epoch + 1) if hasattr(runner, 'epoch') else 1
        max_epochs = runner.max_epochs if hasattr(runner, 'max_epochs') else 100
        self.pbar = tqdm(
            total=total,
            desc=f"Epoch [{epoch}/{max_epochs}]",
            unit="batch",
            dynamic_ncols=True,
            leave=True
        )

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if not self._is_rank0() or self.pbar is None:
            return
        postfix = {}
        if outputs and isinstance(outputs, dict) and 'loss' in outputs:
            l = outputs['loss']
            if hasattr(l, 'item'):
                l = l.item()
            postfix['loss'] = f"{float(l):.4f}"
        self.pbar.set_postfix(postfix)
        self.pbar.update(1)

    def after_train_epoch(self, runner):
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None

    def before_val_epoch(self, runner):
        if not self._is_rank0():
            return
        total = len(runner.val_dataloader) if getattr(runner, 'val_dataloader', None) is not None else None
        epoch = runner.epoch if hasattr(runner, 'epoch') and runner.epoch > 0 else 1
        max_epochs = runner.max_epochs if hasattr(runner, 'max_epochs') else 100
        self.val_pbar = tqdm(
            total=total,
            desc=f"Val   [{epoch}/{max_epochs}]",
            unit="batch",
            dynamic_ncols=True,
            leave=True
        )

    def after_val_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if not self._is_rank0() or self.val_pbar is None:
            return
        self.val_pbar.update(1)

    def after_val_epoch(self, runner, metrics=None):
        if self.val_pbar is not None:
            self.val_pbar.close()
            self.val_pbar = None


@HOOKS.register_module()
class CariesTelemetryAndHubHook(Hook):
    """Real-time Caries Benchmark Telemetry, W&B Logging, and Hugging Face Sync Hook.

    Features:
    1. Multi-GPU Safe: All telemetry, W&B logging, and HF uploads run exclusively on Rank 0.
    2. Streamlined Console Output: Displays ONLY Precision, Recall, mAP50, mAP95, and Losses.
       The 12-line raw pycocotools dump is suppressed.
    3. Hugging Face Dynamic README.md: Writes and uploads a Markdown benchmark card during training
       (mirroring the yolosam training workflow).
    4. Dedicated Checkpoint Management:
       - 'best.pt': Updated whenever validation fitness (0.1*mAP50 + 0.9*mAP95) improves.
       - 'latest.pt': Updated every epoch.
       - Intermediate epoch-by-epoch pth checkpoints are strictly NOT uploaded to Hugging Face.
    5. Weights & Biases Telemetry: Streams precision, recall, mAP50, mAP95, fitness, and loss curves.
    """
    priority = 'LOWEST'

    def __init__(
        self,
        repo_id: str = "ahmedbassuni61/DinoDental",
        subfolder: str = "dinov3b_caries",
        secret_name: str = "Hugging_face",
        wandb_project: str = "DinoDental",
        wandb_group: str = "zenodo_caries",
    ):
        self.repo_id = os.environ.get("HF_REPO_ID", repo_id)
        self.subfolder = os.environ.get("HF_SUBFOLDER", subfolder).strip('/')
        self.secret_name = secret_name
        self.wandb_project = os.environ.get("WANDB_PROJECT", wandb_project)
        self.wandb_group = os.environ.get("WANDB_GROUP", wandb_group)

        self.api = None
        self.wandb_run = None

        self.best_fitness = -1.0
        self.best_epoch = -1
        self.best_map50 = -1.0
        self.best_map95 = -1.0
        self.history = []

        self._init_telemetry()

    def _is_rank0(self):
        try:
            from mmengine.dist import is_main_process
            return is_main_process()
        except Exception:
            return True

    def _init_telemetry(self):
        if not self._is_rank0():
            return

        # 1. Hugging Face Token Resolution
        token = None
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret(self.secret_name) or UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass
        if not token:
            for env_k in [self.secret_name, "HF_TOKEN", "HUGGING_FACE", "HUGGING_FACE_HUB_TOKEN"]:
                val = os.environ.get(env_k)
                if val:
                    token = val
                    break
        if not token:
            for sec_path in ["/kaggle/working/secrets.env", "/kaggle/working/.env"]:
                if os.path.exists(sec_path):
                    try:
                        with open(sec_path, "r", encoding="utf-8") as sf:
                            for line in sf:
                                if "HF_TOKEN=" in line or "HUGGING_FACE=" in line or "HUGGINGFACE_HUB_TOKEN=" in line:
                                    token = line.strip().split("=", 1)[1].strip("'\" ")
                                    if token:
                                        break
                    except Exception:
                        pass
                if token:
                    break

        if token:
            try:
                from huggingface_hub import HfApi
                self.api = HfApi(token=token)
                try:
                    self.api.create_repo(repo_id=self.repo_id, repo_type="model", exist_ok=True)
                except Exception:
                    pass
                print(f"[HuggingFace] Hook active -> connected to https://huggingface.co/{self.repo_id} (subfolder: {self.subfolder})")
            except Exception as e:
                print(f"[HuggingFace] Init notice: {e}")
        else:
            print(f"[HuggingFace] ⚠️ Token not found for '{self.secret_name}'. Running local checkpoint sync.")

        # 2. Weights & Biases Resolution
        wb_key = os.environ.get("WANDB_API_KEY")
        if not wb_key:
            try:
                from kaggle_secrets import UserSecretsClient
                wb_key = UserSecretsClient().get_secret("WANDB_API_KEY") or UserSecretsClient().get_secret("wandb_api")
            except Exception:
                pass
        if not wb_key:
            for sec_path in ["/kaggle/working/secrets.env", "/kaggle/working/.env"]:
                if os.path.exists(sec_path):
                    try:
                        with open(sec_path, "r", encoding="utf-8") as sf:
                            for line in sf:
                                if "WANDB_API_KEY=" in line:
                                    wb_key = line.strip().split("=", 1)[1].strip("'\" ")
                                    if wb_key:
                                        break
                    except Exception:
                        pass
                if wb_key:
                    break

        if wb_key:
            try:
                import wandb
                wandb.login(key=wb_key, relogin=False)
                run_prefix = os.environ.get("WANDB_RUN_PREFIX", self.subfolder)
                run_name = f"{run_prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
                self.wandb_run = wandb.init(
                    project=self.wandb_project,
                    group=self.wandb_group,
                    name=run_name,
                    reinit=True,
                )
                print(f"[W&B] Connected to project: {self.wandb_project} | group: {self.wandb_group} ({run_name})")
            except Exception as e:
                print(f"[W&B] Init notice: {e}")
        else:
            print("[W&B] ⚠️ WANDB_API_KEY not found; metrics logged locally.")

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if not self._is_rank0() or self.wandb_run is None or batch_idx % 20 != 0:
            return
        try:
            import wandb
            log_data = {}
            if outputs and isinstance(outputs, dict):
                for k, v in outputs.items():
                    if isinstance(v, (int, float)):
                        log_data[f"train/{k}"] = v
                    elif hasattr(v, 'item'):
                        log_data[f"train/{k}"] = v.item()
            if log_data:
                wandb.log(log_data)
        except Exception:
            pass

    def _get_scalar(self, runner, key, default=0.0):
        try:
            if hasattr(runner, 'message_hub'):
                try:
                    s = runner.message_hub.get_scalar(f"train/{key}")
                    return float(s.current())
                except Exception:
                    pass
                try:
                    s = runner.message_hub.get_scalar(key)
                    return float(s.current())
                except Exception:
                    pass
                log_sc = getattr(runner.message_hub, 'log_scalars', {})
                for candidate in [f"train/{key}", key]:
                    if candidate in log_sc:
                        v = log_sc[candidate]
                        return float(v.current() if hasattr(v, 'current') else v)
        except Exception:
            pass
        return default

    def _resolve_latest_checkpoint(self, work_dir: Path, epoch: int) -> Path | None:
        """Finds the checkpoint file saved for the current epoch."""
        candidates = [
            work_dir / f"epoch_{epoch}.pth",
            work_dir / f"best_coco_bbox_mAP_epoch_{epoch}.pth",
        ]
        for c in candidates:
            if c.exists():
                return c
        # Glob for any .pth in work_dir sorted by modification time
        all_pths = sorted(work_dir.glob("*.pth"), key=os.path.getmtime, reverse=True)
        if all_pths:
            return all_pths[0]
        return None

    def after_val_epoch(self, runner, metrics=None):
        if not self._is_rank0():
            return

        global _LAST_COCO_PRECISION, _LAST_COCO_RECALL

        epoch = runner.epoch if hasattr(runner, 'epoch') and runner.epoch > 0 else 1
        max_epochs = runner.max_epochs if hasattr(runner, 'max_epochs') else 100
        work_dir = Path(runner.work_dir)

        # 1. Metric Extraction (Precision, Recall, mAP50, mAP95, Losses)
        val_m = metrics or {}
        if not val_m and hasattr(runner, 'message_hub'):
            val_m = {k: v for k, v in getattr(runner.message_hub, 'log_scalars', {}).items()}

        map95 = float(val_m.get('coco/bbox_mAP', val_m.get('bbox_mAP', 0.0)))
        map50 = float(val_m.get('coco/bbox_mAP_50', val_m.get('bbox_mAP_50', 0.0)))
        recall = float(val_m.get('coco/bbox_mAR_100', val_m.get('bbox_mAR', _LAST_COCO_RECALL)))

        precision = _LAST_COCO_PRECISION
        if precision == 0.0:
            precision = map50  # Proxy if eval array had 0 detections

        # Extract training losses
        loss = self._get_scalar(runner, 'loss')
        loss_cls = self._get_scalar(runner, 'loss_cls')
        loss_bbox = self._get_scalar(runner, 'loss_bbox')

        # Composite Fitness: 0.1 * mAP50 + 0.9 * mAP50-95 (YOLO standard composite)
        fitness = 0.1 * map50 + 0.9 * map95

        # 2. Clean Streamlined Console Display (NO raw 12-line COCO clutter!)
        print("\n" + "=" * 88)
        print(f"🦷 DINODENTAL DINOv3-BASE CARIES BENCHMARK — EPOCH [{epoch}/{max_epochs}]")
        print("=" * 88)
        print(f"| Precision : {precision:.4f} ({precision*100:5.1f}%) | Recall    : {recall:.4f} ({recall*100:5.1f}%)")
        print(f"| mAP@50    : {map50:.4f} ({map50*100:5.1f}%) | mAP@50-95 : {map95:.4f} ({map95*100:5.1f}%)")
        print(f"| Fitness   : {fitness:.4f} ({fitness*100:5.1f}%) | Total Loss: {loss:.4f} (Cls: {loss_cls:.4f}, BBox: {loss_bbox:.4f})")
        print("=" * 88 + "\n")

        # 3. Record History
        rec = {
            'epoch': epoch,
            'precision': precision,
            'recall': recall,
            'map50': map50,
            'map95': map95,
            'fitness': fitness,
            'loss': loss,
            'loss_cls': loss_cls,
            'loss_bbox': loss_bbox,
        }
        self.history.append(rec)

        # 4. Checkpoint Management: ONLY best.pt and latest.pt
        src_ckpt = self._resolve_latest_checkpoint(work_dir, epoch)
        if src_ckpt and src_ckpt.exists():
            # A. Always update latest.pt
            latest_pt = work_dir / "latest.pt"
            try:
                shutil.copy2(src_ckpt, latest_pt)
                if self.api:
                    self.api.upload_file(
                        path_or_fileobj=str(latest_pt),
                        path_in_repo=f"{self.subfolder}/latest.pt",
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=f"[{self.subfolder}] Epoch {epoch} Sync - latest.pt",
                    )
                    print(f"[HF Sync] ✅ Uploaded latest.pt -> https://huggingface.co/{self.repo_id}/blob/main/{self.subfolder}/latest.pt")
            except Exception as e:
                print(f"[HF Sync Notice] latest.pt upload: {e}")

            # B. Update best.pt if score improved
            is_best = fitness > self.best_fitness
            if is_best:
                prev_best = self.best_fitness
                self.best_fitness = fitness
                self.best_epoch = epoch
                self.best_map50 = map50
                self.best_map95 = map95

                best_pt = work_dir / "best.pt"
                try:
                    shutil.copy2(src_ckpt, best_pt)
                    if self.api:
                        commit_msg = (
                            f"[{self.subfolder} Champion] Epoch {epoch}: Fitness={fitness:.4f}, "
                            f"mAP50={map50:.4f}, mAP95={map95:.4f} (Beat previous {prev_best:.4f})"
                        )
                        self.api.upload_file(
                            path_or_fileobj=str(best_pt),
                            path_in_repo=f"{self.subfolder}/best.pt",
                            repo_id=self.repo_id,
                            repo_type="model",
                            commit_message=commit_msg,
                        )
                        print(f"[HF Champion] 🏆 Uploaded NEW champion best.pt -> https://huggingface.co/{self.repo_id}/blob/main/{self.subfolder}/best.pt")
                except Exception as e:
                    print(f"[HF Sync Notice] best.pt upload: {e}")
        else:
            is_best = fitness > self.best_fitness
            if is_best:
                self.best_fitness = fitness
                self.best_epoch = epoch
                self.best_map50 = map50
                self.best_map95 = map95

        # 5. Generate & Upload dynamic Hugging Face README.md
        self._upload_readme(work_dir, epoch, rec)

        # 6. Weights & Biases Telemetry Logging
        if self.wandb_run:
            try:
                import wandb
                wandb.log({
                    "epoch": epoch,
                    "val/precision": precision,
                    "val/recall": recall,
                    "val/mAP50": map50,
                    "val/mAP95": map95,
                    "val/fitness": fitness,
                    "val/is_best": 1 if is_best else 0,
                    "train/loss": loss,
                    "train/loss_cls": loss_cls,
                    "train/loss_bbox": loss_bbox,
                })
            except Exception as e:
                print(f"[W&B Log Notice] {e}")

    def _upload_readme(self, work_dir: Path, epoch: int, current_rec: dict):
        """Generates a comprehensive Markdown summary and uploads it to Hugging Face as README.md."""
        best_rec = max(self.history, key=lambda x: x['fitness']) if self.history else current_rec

        model_tag = "DINOv2-Base (`dinov2_vitb14`)" if "dinov2" in self.subfolder.lower() else "DINOv3-Base (`dinov3_vitb16`)"
        lines = [
            f"# DinoDental: {model_tag} Caries Detection Benchmark",
            "",
            f"Official Meta {model_tag} Faster R-CNN + FPN detection model fine-tuned for caries localization on the Zenodo Intraoral Dataset.",
            "",
            f"- **Architecture**: Meta {model_tag} + Low-Rank Adaptation (LoRA `rank=8`, `alpha=16`) + 5-Level FPN",
            "- **Detection Task**: Unified Single Binary Class: `Caries` (`caries`)",
            f"- **Champion Epoch**: **{self.best_epoch}**",
            f"- **Composite Fitness**: **{self.best_fitness:.4f}** (0.1 × mAP@50 + 0.9 × mAP@50-95)",
            "",
            "## 🏆 Champion Validation Benchmark Summary",
            "",
            "| Metric | Score | Percentage | Description |",
            "| :--- | :---: | :---: | :--- |",
            f"| **Precision** | `{best_rec['precision']:.4f}` | **{best_rec['precision']*100:.1f}%** | Positive predictive value (low false alarms) |",
            f"| **Recall** | `{best_rec['recall']:.4f}` | **{best_rec['recall']*100:.1f}%** | True positive retrieval sensitivity |",
            f"| **mAP@50** | `{best_rec['map50']:.4f}` | **{best_rec['map50']*100:.1f}%** | Primary clinical cavity threshold |",
            f"| **mAP@50-95** | `{best_rec['map95']:.4f}` | **{best_rec['map95']*100:.1f}%** | Strict COCO primary benchmark |",
            f"| **Composite Fitness** | `{best_rec['fitness']:.4f}` | **{best_rec['fitness']*100:.1f}%** | Composite model evaluation score |",
            "",
            "## 📉 Current Epoch Losses (Epoch {})".format(epoch),
            "",
            "| Component | Value |",
            "| :--- | :---: |",
            f"| **Total Loss** | `{current_rec['loss']:.4f}` |",
            f"| **Classification Loss (Cls)** | `{current_rec['loss_cls']:.4f}` |",
            f"| **Bounding Box Regression (BBox)** | `{current_rec['loss_bbox']:.4f}` |",
            "",
            "## 📊 Training History",
            "",
            "| Epoch | Precision | Recall | mAP@50 | mAP@50-95 | Fitness | Total Loss | Loss Cls | Loss BBox |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in self.history:
            lines.append(
                f"| {r['epoch']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['map50']:.4f} | "
                f"{r['map95']:.4f} | {r['fitness']:.4f} | {r['loss']:.4f} | {r['loss_cls']:.4f} | {r['loss_bbox']:.4f} |"
            )

        lines.extend([
            "",
            "## 📦 Checkpoints",
            "",
            f"- **Champion Model**: `{self.subfolder}/best.pt` (Updated whenever fitness exceeds previous best)",
            f"- **Latest Epoch**: `{self.subfolder}/latest.pt` (Synchronized at the end of every epoch)",
            "",
            "### How to Load the Champion Checkpoint",
            "",
            "```python",
            "from huggingface_hub import hf_hub_download",
            "import torch",
            "",
            f'checkpoint_path = hf_hub_download(repo_id="{self.repo_id}", filename="{self.subfolder}/best.pt")',
            "checkpoint = torch.load(checkpoint_path, map_location='cpu')",
            "print('Loaded DinoDental Caries model successfully!')",
            "```",
            "",
        ])

        readme_content = "\n".join(lines)
        local_readme = work_dir / "README.md"
        try:
            local_readme.write_text(readme_content, encoding="utf-8")
            if self.api:
                self.api.upload_file(
                    path_or_fileobj=str(local_readme),
                    path_in_repo=f"{self.subfolder}/README.md",
                    repo_id=self.repo_id,
                    repo_type="model",
                    commit_message=f"[{self.subfolder}] Update README telemetry - Epoch {epoch}",
                )
        except Exception as e:
            print(f"[HF Telemetry Notice] README upload: {e}")

    def after_run(self, runner):
        if not self._is_rank0():
            return
        if self.wandb_run is not None:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass


# Backward compatibility aliases for existing configs
HuggingFaceUploadHook = CariesTelemetryAndHubHook
WandbUploadHook = CariesTelemetryAndHubHook


def _sanitize_cfg_annotations(cfg):
    """Auto-detect and fix Zenodo caries dataset:
    1. Consolidate classes: merges 'd' (deciduous, id=1) and 'D' (permanent, id=2) into 1 binary class 'caries' (id=1).
    2. Fixes 'ignore': '0' string bug where Python evaluates string '0' as True.
    """
    import json
    from pathlib import Path

    import time
    rank = int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', 0)))

    cache_dir = Path("/kaggle/working/caries_coco") if Path("/kaggle").exists() else Path("./work_dirs/caries_coco")
    if rank == 0:
        cache_dir.mkdir(parents=True, exist_ok=True)

    loaders = [
        ('train', getattr(cfg, 'train_dataloader', None)),
        ('val', getattr(cfg, 'val_dataloader', None)),
        ('test', getattr(cfg, 'test_dataloader', None)),
    ]

    for name, loader in loaders:
        if not loader or 'dataset' not in loader:
            continue
        ds_cfg = loader.dataset
        data_root = ds_cfg.get('data_root', '')
        ann_file = ds_cfg.get('ann_file', '')
        if not ann_file:
            continue

        full_ann_path = Path(data_root) / ann_file if not Path(ann_file).is_absolute() else Path(ann_file)
        if not full_ann_path.exists():
            for raw_root in [
                Path('/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'),
                Path('/kaggle/input/caries-dataset/Benchmarking Dataset'),
            ]:
                if not raw_root.exists():
                    continue
                cand_name = "valid" if name == "val" else name
                cand = raw_root / cand_name / "coco" / f"{cand_name}.json"
                if cand.exists():
                    full_ann_path = cand
                    break
        if not full_ann_path.exists():
            continue

        dest_json = cache_dir / f"{name}_clean.json"
        try:
            with open(full_ann_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            fixed_count = 0
            merged_count = 0
            for ann in data.get('annotations', []):
                if 'ignore' in ann and (isinstance(ann['ignore'], str) or ann['ignore'] == '0'):
                    ann['ignore'] = int(ann['ignore'])
                    fixed_count += 1
                if 'iscrowd' in ann and isinstance(ann['iscrowd'], str):
                    ann['iscrowd'] = int(ann['iscrowd'])

                # Merge 'd' (1) and 'D' (2) into single class 'caries' (1)
                if 'category_id' in ann and ann['category_id'] in [1, 2]:
                    if ann['category_id'] == 2:
                        merged_count += 1
                    ann['category_id'] = 1

            # Unify categories definition to single class 'caries'
            data['categories'] = [{'id': 1, 'name': 'caries', 'supercategory': 'caries'}]

            if rank == 0:
                tmp_json = cache_dir / f"{name}_clean_tmp.json"
                with open(tmp_json, 'w', encoding='utf-8') as f:
                    json.dump(data, f)
                tmp_json.replace(dest_json)
                try:
                    import shutil
                    shutil.copy2(dest_json, cache_dir / f"{name}.json")
                    if name == "val":
                        shutil.copy2(dest_json, cache_dir / "valid.json")
                except Exception:
                    pass
                print(f"[Dataset Sanitizer] ✅ Unified to 1 class 'caries' ({merged_count} 'D' merged to 'd') & fixed {fixed_count} annotations in {name} split -> {dest_json}")
            else:
                for _ in range(60):
                    if dest_json.exists() and dest_json.stat().st_size > 100:
                        break
                    time.sleep(0.5)
        except Exception as e:
            print(f"[Dataset Sanitizer] Notice: {e}")

        if dest_json.exists():
            img_prefix = ds_cfg.get('data_prefix', {}).get('img', '')
            abs_img_dir = Path(data_root) / img_prefix if not Path(img_prefix).is_absolute() else Path(img_prefix)
            if not abs_img_dir.exists():
                for alt_root in [
                    Path('/kaggle/input/caries-dataset/Benchmarking Dataset'),
                    Path('/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'),
                ]:
                    cand_img = alt_root / ('valid' if name == 'val' else name) / 'images'
                    if cand_img.exists():
                        abs_img_dir = cand_img
                        break
            ds_cfg.data_root = ''
            ds_cfg.ann_file = dest_json.as_posix()
            ds_cfg.data_prefix = dict(img=abs_img_dir.as_posix() + '/')

            # Ensure metainfo matches 1 class
            if hasattr(ds_cfg, 'metainfo'):
                ds_cfg.metainfo.classes = ('caries',)
                ds_cfg.metainfo.palette = [(220, 20, 60)]

            for ek in [f"{name}_evaluator", "val_evaluator" if name == "val" else None]:
                if not ek:
                    continue
                evaluator = getattr(cfg, ek, None)
                if evaluator:
                    try:
                        evaluator['ann_file'] = dest_json.as_posix()
                    except Exception:
                        pass
                    try:
                        evaluator.ann_file = dest_json.as_posix()
                    except Exception:
                        pass

    # Ensure model ROI head is set to num_classes=1
    try:
        if hasattr(cfg, 'model') and hasattr(cfg.model, 'roi_head') and hasattr(cfg.model.roi_head, 'bbox_head'):
            cfg.model.roi_head.bbox_head.num_classes = 1
    except Exception:
        pass


def main():
    args = parse_args()

    # Reduce the number of repeated compilations and improve training speed.
    setup_cache_size_limit_of_dynamo()

    # Load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # Enable DDP find_unused_parameters for DINOv3 ViT backbone / LoRA
    if args.launcher != 'none':
        cfg.find_unused_parameters = True
        if 'model_wrapper_cfg' not in cfg:
            cfg.model_wrapper_cfg = dict(type='MMDistributedDataParallel', find_unused_parameters=True)
        elif isinstance(cfg.model_wrapper_cfg, dict):
            cfg.model_wrapper_cfg['find_unused_parameters'] = True

    # Auto-sanitize dataset annotations (fixes 'ignore': '0' string bug & unifies to 1 class 'caries')
    _sanitize_cfg_annotations(cfg)

    # Work dir
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # Enable automatic-mixed-precision training
    if args.amp:
        optim_wrapper = cfg.optim_wrapper.type
        if optim_wrapper != 'AmpOptimWrapper':
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'

    # Enable auto scale learning rate
    if args.auto_scale_lr:
        if 'auto_scale_lr' in cfg and \
                'enable' in cfg.auto_scale_lr and \
                'base_batch_size' in cfg.auto_scale_lr:
            cfg.auto_scale_lr.enable = True
        else:
            raise RuntimeError('Can not find "auto_scale_lr" or '
                               '"auto_scale_lr.enable" or '
                               '"auto_scale_lr.base_batch_size" in your'
                               ' configuration file.')

    # Resume training
    if args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume:
        cfg.resume = True
        cfg.load_from = args.resume

    # Register Clean Telemetry, W&B, and Hugging Face Hooks
    if 'custom_hooks' not in cfg:
        cfg.custom_hooks = []
    hub_hook = next((h for h in cfg.custom_hooks if h.get('type') == 'CariesTelemetryAndHubHook'), None)
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h.get('type') not in ('VisualProgressBarHook', 'WandbUploadHook', 'HuggingFaceUploadHook', 'CariesTelemetryAndHubHook')]
    cfg.custom_hooks.append(dict(type='VisualProgressBarHook'))
    if hub_hook is not None:
        cfg.custom_hooks.append(hub_hook)
    else:
        def_subfolder = "dinov2b_caries" if "dinov2" in args.config.lower() or (args.work_dir and "dinov2" in args.work_dir.lower()) else "dinov3b_caries"
        cfg.custom_hooks.append(dict(type='CariesTelemetryAndHubHook', subfolder=def_subfolder))

    # Update logging interval to every 10 iterations for more frequent feedback
    if 'default_hooks' in cfg and 'logger' in cfg.default_hooks:
        cfg.default_hooks.logger.interval = 10

    # Build the runner from config
    runner = Runner.from_cfg(cfg)

    # Start training
    runner.train()


if __name__ == '__main__':
    main()

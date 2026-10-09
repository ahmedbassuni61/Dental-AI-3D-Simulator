# Copyright (c) OpenMMLab. All rights reserved.
import os
import sys
import shutil
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'

# Ensure detection/ and DinoDental/ are in sys.path
_current_dir = Path(__file__).resolve().parent
_detection_root = _current_dir.parent
_repo_root = _detection_root.parent
for _p in [str(_detection_root), str(_repo_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Auto-copy custom DinoDental backbones and losses into mmdet site-packages
try:
    import mmdet
    _site_backbones = Path(mmdet.__file__).resolve().parent / 'models' / 'backbones'
    _local_backbones = _detection_root / 'mmdet' / 'models' / 'backbones'
    if _site_backbones.exists() and _local_backbones.exists():
        for _f in _local_backbones.glob('*.py'):
            if _f.name != '__init__.py':
                shutil.copy2(_f, _site_backbones / _f.name)
    _site_losses = Path(mmdet.__file__).resolve().parent / 'models' / 'losses'
    _local_losses = _detection_root / 'mmdet' / 'models' / 'losses'
    if _site_losses.exists() and _local_losses.exists():
        for _f in _local_losses.glob('*.py'):
            if _f.name != '__init__.py':
                shutil.copy2(_f, _site_losses / _f.name)
    _site_heads = Path(mmdet.__file__).resolve().parent / 'models' / 'dense_heads'
    _local_heads = _detection_root / 'mmdet' / 'models' / 'dense_heads'
    if _site_heads.exists() and _local_heads.exists():
        for _f in _local_heads.glob('*.py'):
            if _f.name != '__init__.py':
                shutil.copy2(_f, _site_heads / _f.name)
except Exception:
    pass

try:
    from mmdet.models.dense_heads import uetrack_center_head  # noqa: F401
except Exception:
    pass

# Patch MMCV batched_nms to resolve AMP index_put dtype mismatch (Half vs Float)
try:
    import mmcv
    _mmcv_nms_file = Path(mmcv.__file__).resolve().parent / 'ops' / 'nms.py'
    if _mmcv_nms_file.exists():
        _text = _mmcv_nms_file.read_text(encoding='utf-8')
        _target = "scores_after_nms[mask[keep]] = dets[:, -1]"
        _replacement = "scores_after_nms[mask[keep]] = dets[:, -1].to(scores_after_nms.dtype)"
        if _target in _text and ".to(scores_after_nms.dtype)" not in _text:
            _text = _text.replace(_target, _replacement)
            _mmcv_nms_file.write_text(_text, encoding='utf-8')
            print("[Compatibility] Patched mmcv/ops/nms.py for AMP Half/Float compatibility.")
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
    """Live visual progress bar in terminal and Jupyter notebook."""
    def __init__(self):
        self.pbar = None
        self.val_pbar = None

    def before_train_epoch(self, runner):
        total = len(runner.train_dataloader)
        epoch = runner.epoch + 1
        max_epochs = runner.max_epochs
        self.pbar = tqdm(
            total=total,
            desc=f"Epoch [{epoch}/{max_epochs}]",
            unit="batch",
            dynamic_ncols=True,
            leave=True
        )

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.pbar is not None:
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
        total = len(runner.val_dataloader) if getattr(runner, 'val_dataloader', None) is not None else None
        epoch = runner.epoch + 1 if hasattr(runner, 'epoch') else 1
        max_epochs = runner.max_epochs if hasattr(runner, 'max_epochs') else 12
        self.val_pbar = tqdm(
            total=total,
            desc=f"Val   [{epoch}/{max_epochs}]",
            unit="batch",
            dynamic_ncols=True,
            leave=True
        )

    def after_val_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.val_pbar is not None:
            self.val_pbar.update(1)

    def after_val_epoch(self, runner, metrics=None):
        if self.val_pbar is not None:
            self.val_pbar.close()
            self.val_pbar = None


@HOOKS.register_module()
class HuggingFaceUploadHook(Hook):
    """Automatically upload best and final checkpoints to Hugging Face Hub whenever achieved."""
    priority = 'LOWEST'

    def __init__(self, repo_id="ahmedbassuni61/DinoDental", secret_name="Hugging_face"):
        self.repo_id = repo_id
        self.secret_name = secret_name
        self.api = None
        self.uploaded_files = set()
        self._init_api()

    def _is_master(self, runner=None):
        if runner is not None and hasattr(runner, 'rank'):
            return runner.rank == 0
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        rank = int(os.environ.get("RANK", 0))
        return rank == 0 and local_rank == 0

    def _init_api(self):
        # In distributed training, only master rank manages HF uploads
        if not self._is_master():
            return

        token = None
        candidate_keys = [
            self.secret_name,
            "Hugging_face",
            "huggingface",
            "HF_TOKEN",
            "HuggingFace",
            "HUGGING_FACE",
            "hf_token",
            "HF",
            "hf",
        ]

        # 1. Try Kaggle secrets (direct import and from root site-packages)
        try:
            import sys
            for p in ["/opt/conda/lib/python3.10/site-packages", "/opt/conda/lib/python3.11/site-packages"]:
                if os.path.exists(p) and p not in sys.path:
                    sys.path.append(p)
            from kaggle_secrets import UserSecretsClient
            client = UserSecretsClient()
            for key in candidate_keys:
                try:
                    val = client.get_secret(key)
                    if val and len(val.strip()) > 0:
                        token = val.strip()
                        print(f"[HuggingFace] ✅ Found token in Kaggle Secret '{key}'.")
                        break
                except Exception:
                    pass
        except Exception:
            pass

        # 2. Try standard environment variables
        if not token:
            for env_k in candidate_keys + ["HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"]:
                val = os.environ.get(env_k)
                if val and len(val.strip()) > 0:
                    token = val.strip()
                    print(f"[HuggingFace] ✅ Found token in environment variable '{env_k}'.")
                    break

        # 3. Try Hugging Face cache on disk & token files
        if not token:
            for token_path in [
                "/tmp/hf_token.txt",
                "/kaggle/working/hf_token.txt",
                os.path.expanduser("~/.cache/huggingface/token"),
                os.path.expanduser("~/.huggingface/token"),
                "/root/.cache/huggingface/token",
                "/root/.huggingface/token",
            ]:
                if os.path.exists(token_path):
                    try:
                        content = Path(token_path).read_text(encoding="utf-8").strip()
                        if content:
                            token = content
                            print(f"[HuggingFace] ✅ Found cached token at {token_path}.")
                            break
                    except Exception:
                        pass

        # 4. Try huggingface_hub built-in token resolver
        if not token:
            try:
                from huggingface_hub import get_token
                token = get_token()
                if token:
                    print("[HuggingFace] ✅ Found token via huggingface_hub.get_token().")
            except Exception:
                pass

        if token:
            try:
                from huggingface_hub import HfApi
                self.api = HfApi(token=token)
                try:
                    self.api.create_repo(repo_id=self.repo_id, repo_type="model", exist_ok=True)
                except Exception:
                    pass
                print(f"[HuggingFace] ✅ Hook active -> connected to https://huggingface.co/{self.repo_id}")
            except ImportError:
                print("[HuggingFace] ⚠️ huggingface_hub not installed. Run: pip install huggingface_hub")
            except Exception as e:
                print(f"[HuggingFace] ⚠️ Init warning: {e}")
        else:
            print(f"[HuggingFace] ⚠️ Secret '{self.secret_name}' or HF_TOKEN not found! Checkpoints will be saved locally. (Set os.environ['HF_TOKEN'] or Kaggle Secret '{self.secret_name}' to enable auto-upload).")

    def _upload_file(self, filepath, path_in_repo, force=False):
        if not self._is_master() or not os.path.exists(filepath):
            return
        if self.api is None:
            self._init_api()
        if self.api is None:
            return

        mtime = os.path.getmtime(filepath)
        cache_key = f"{path_in_repo}_{mtime}"
        if not force and cache_key in self.uploaded_files:
            return
        try:
            print(f"[HuggingFace] 🚀 Uploading best weights: {os.path.basename(filepath)} -> {self.repo_id}/{path_in_repo} ...")
            self.api.upload_file(
                path_or_fileobj=filepath,
                path_in_repo=path_in_repo,
                repo_id=self.repo_id,
                repo_type="model"
            )
            self.uploaded_files.add(cache_key)
            print(f"[HuggingFace] ✅ Uploaded successfully: https://huggingface.co/{self.repo_id}/blob/main/{path_in_repo}")
        except Exception as e:
            print(f"[HuggingFace] ⚠️ Upload failed for {filepath}: {e}")

    def _scan_and_upload_bests(self, runner):
        if not self._is_master(runner):
            return
        if self.api is None:
            self._init_api()
        if self.api is None:
            return

        work_dir = getattr(runner, 'work_dir', None)
        if not work_dir or not os.path.exists(work_dir):
            return
        exp_name = os.path.basename(work_dir)
        for f in os.listdir(work_dir):
            if f.startswith('best_') and f.endswith('.pth'):
                ckpt_path = os.path.join(work_dir, f)
                # Upload epoch-specific best checkpoint
                self._upload_file(ckpt_path, f"{exp_name}/{f}")
                # Also update canonical best checkpoint
                self._upload_file(ckpt_path, f"{exp_name}/best_coco_bbox_mAP.pth", force=True)
            elif f.endswith('.log'):
                self._upload_file(os.path.join(work_dir, f), f"{exp_name}/{f}")

    def before_train(self, runner):
        # Scan and immediately upload any existing best checkpoint from prior epochs
        self._scan_and_upload_bests(runner)

    def before_train_epoch(self, runner):
        self._scan_and_upload_bests(runner)

    def after_val_epoch(self, runner, metrics=None):
        # Whenever validation finishes and a new best checkpoint is achieved, upload immediately
        self._scan_and_upload_bests(runner)

    def after_run(self, runner):
        if not self._is_master(runner):
            return
        if self.api is None:
            self._init_api()
        if self.api is None:
            return

        work_dir = getattr(runner, 'work_dir', None)
        if not work_dir or not os.path.exists(work_dir):
            return
        exp_name = os.path.basename(work_dir)
        for f in os.listdir(work_dir):
            if f.endswith('.pth') or f.endswith('.log') or f.endswith('.py'):
                self._upload_file(os.path.join(work_dir, f), f"{exp_name}/{f}")



def main():
    args = parse_args()

    # Reduce the number of repeated compilations and improve training speed.
    setup_cache_size_limit_of_dynamo()

    # Load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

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
        if osp.exists(cfg.work_dir):
            last_ckpt_file = osp.join(cfg.work_dir, 'last_checkpoint')
            if not osp.exists(last_ckpt_file):
                ckpts = [f for f in os.listdir(cfg.work_dir) if f.endswith('.pth')]
                if ckpts:
                    epoch_ckpts = [f for f in ckpts if f.startswith('epoch_')]
                    if epoch_ckpts:
                        latest = max(epoch_ckpts, key=lambda f: int(f.replace('epoch_', '').replace('.pth', '')) if f.replace('epoch_', '').replace('.pth', '').isdigit() else 0)
                        cfg.load_from = osp.join(cfg.work_dir, latest)
                    else:
                        best_ckpts = [f for f in ckpts if 'best' in f]
                        if best_ckpts:
                            cfg.load_from = osp.join(cfg.work_dir, best_ckpts[-1])
                        else:
                            cfg.load_from = osp.join(cfg.work_dir, ckpts[-1])
                    print(f"[Resume] Auto-detected latest checkpoint: {cfg.load_from}")
    elif args.resume:
        cfg.resume = True
        cfg.load_from = args.resume

    # Add live visual progress bar & Hugging Face upload hook
    if 'custom_hooks' not in cfg:
        cfg.custom_hooks = []
    cfg.custom_hooks.append(dict(type='VisualProgressBarHook'))
    cfg.custom_hooks.append(dict(type='HuggingFaceUploadHook'))

    # Forward find_unused_parameters to model_wrapper_cfg for DDP
    if getattr(cfg, 'find_unused_parameters', False) or cfg.get('find_unused_parameters', False):
        if 'model_wrapper_cfg' not in cfg or cfg.model_wrapper_cfg is None:
            cfg.model_wrapper_cfg = dict(type='MMDistributedDataParallel', find_unused_parameters=True)
        else:
            cfg.model_wrapper_cfg['find_unused_parameters'] = True

    # Build the runner from config
    runner = Runner.from_cfg(cfg)

    # Start training
    runner.train()



if __name__ == '__main__':
    main()

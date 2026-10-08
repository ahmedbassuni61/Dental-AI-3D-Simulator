# Copyright (c) OpenMMLab. All rights reserved.
import os
import sys
import shutil
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'

# Ensure classification/ and DinoDental/ are in sys.path
_current_dir = Path(__file__).resolve().parent
_cls_root = _current_dir.parent
_repo_root = _cls_root.parent
for _p in [str(_cls_root), str(_repo_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Auto-copy custom DinoDental classification modules into mmpretrain site-packages
try:
    import mmpretrain
    _mmpretrain_site = Path(mmpretrain.__file__).resolve().parent
    _local_mmpretrain = _cls_root / 'mmpretrain'
    if _local_mmpretrain.exists() and _mmpretrain_site.exists():
        for _root, _dirs, _files in os.walk(_local_mmpretrain):
            _rel = Path(_root).relative_to(_local_mmpretrain)
            _target_d = _mmpretrain_site / _rel
            _target_d.mkdir(parents=True, exist_ok=True)
            for _f in _files:
                if _f.endswith('.py') and _f != '__init__.py':
                    shutil.copy2(Path(_root) / _f, _target_d / _f)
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


def parse_args():
    parser = argparse.ArgumentParser(description='Train a classifier')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume',
        nargs='?',
        type=str,
        const='auto',
        help='If specify checkpoint path, resume from it, while if not '
        'specify, try to auto resume from the latest checkpoint '
        'in the work dir.')
    parser.add_argument(
        '--amp',
        action='store_true',
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='whether to auto scale the learning rate according to the '
        'actual batch size and the original batch size.')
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
        max_epochs = runner.max_epochs if hasattr(runner, 'max_epochs') else 50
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
    """Automatically upload best and final checkpoints to Hugging Face Hub."""
    priority = 'LOWEST'

    def __init__(self, repo_id="ahmedbassuni61/DinoDental", secret_name="Hugging_face"):
        self.repo_id = repo_id
        self.secret_name = secret_name
        self.api = None
        self.uploaded_files = set()
        self._init_api()

    def _init_api(self):
        token = None
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret(self.secret_name)
        except Exception:
            pass
        if not token:
            for env_k in [self.secret_name, "HF_TOKEN", "HUGGING_FACE", "HUGGING_FACE_HUB_TOKEN"]:
                val = os.environ.get(env_k)
                if val:
                    token = val
                    break
        if token:
            try:
                from huggingface_hub import HfApi
                self.api = HfApi(token=token)
                try:
                    self.api.create_repo(repo_id=self.repo_id, repo_type="model", exist_ok=True)
                except Exception:
                    pass
                print(f"[HuggingFace] Hook active -> connected to {self.repo_id} (using secret '{self.secret_name}').")
            except ImportError:
                print("[HuggingFace] huggingface_hub not installed. Run: pip install huggingface_hub")
            except Exception as e:
                print(f"[HuggingFace] Init warning: {e}")
        else:
            print(f"[HuggingFace] ⚠️ Secret '{self.secret_name}' not found! In Kaggle, click Add-ons -> Secrets -> enable '{self.secret_name}'.")

    def _upload_file(self, filepath, path_in_repo):
        if self.api is None or not os.path.exists(filepath):
            return
        mtime = os.path.getmtime(filepath)
        cache_key = f"{filepath}_{mtime}"
        if cache_key in self.uploaded_files:
            return
        try:
            print(f"[HuggingFace] Uploading {os.path.basename(filepath)} -> {self.repo_id}/{path_in_repo} ...")
            self.api.upload_file(
                path_or_fileobj=filepath,
                path_in_repo=path_in_repo,
                repo_id=self.repo_id,
                repo_type="model"
            )
            self.uploaded_files.add(cache_key)
            print(f"[HuggingFace] Uploaded successfully: https://huggingface.co/{self.repo_id}/blob/main/{path_in_repo}")
        except Exception as e:
            print(f"[HuggingFace] Upload failed for {filepath}: {e}")

    def _scan_and_upload_bests(self, runner):
        if self.api is None:
            return
        work_dir = getattr(runner, 'work_dir', None)
        if not work_dir or not os.path.exists(work_dir):
            return
        exp_name = os.path.basename(work_dir)
        for f in os.listdir(work_dir):
            if f.startswith('best_') and f.endswith('.pth'):
                self._upload_file(os.path.join(work_dir, f), f"{exp_name}/{f}")

    def before_train_epoch(self, runner):
        # Catch any best checkpoint saved at the end of previous epoch
        self._scan_and_upload_bests(runner)

    def after_val_epoch(self, runner, metrics=None):
        self._scan_and_upload_bests(runner)

    def after_run(self, runner):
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

    # Resume training
    if args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume:
        cfg.resume = True
        cfg.load_from = args.resume

    # Disable validation during training
    if args.no_validate:
        cfg.val_cfg = None
        cfg.val_dataloader = None
        cfg.val_evaluator = None

    # Add live visual progress bar & Hugging Face upload hook
    if 'custom_hooks' not in cfg:
        cfg.custom_hooks = []
    cfg.custom_hooks.append(dict(type='VisualProgressBarHook'))
    cfg.custom_hooks.append(dict(type='HuggingFaceUploadHook'))

    # Update logging interval to every 10 iterations for more frequent feedback
    if 'default_hooks' in cfg and 'logger' in cfg.default_hooks:
        cfg.default_hooks.logger.interval = 10

    # Build the runner from config
    runner = Runner.from_cfg(cfg)

    # Start training
    runner.train()



if __name__ == '__main__':
    main()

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
import warnings
from copy import deepcopy

from mmengine import ConfigDict
from mmengine.config import Config, DictAction
from mmengine.runner import Runner

from mmdet.engine.hooks.utils import trigger_visualization_hook
from mmdet.evaluation import DumpDetResults
from mmdet.registry import RUNNERS
from mmdet.utils import setup_cache_size_limit_of_dynamo


# TODO: support fuse_conv_bn and format_only
def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--work-dir',
        help='the directory to save the file containing evaluation metrics')
    parser.add_argument(
        '--out',
        type=str,
        help='dump predictions to a pickle file for offline evaluation')
    parser.add_argument(
        '--show', action='store_true', help='show prediction results')
    parser.add_argument(
        '--show-dir',
        help='directory where painted images will be saved. '
        'If specified, it will be automatically saved '
        'to the work_dir/timestamp/show_dir')
    parser.add_argument(
        '--wait-time', type=float, default=2, help='the interval of show (s)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--tta', action='store_true')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main():
    args = parse_args()

    # Reduce the number of repeated compilations and improve
    # testing speed.
    setup_cache_size_limit_of_dynamo()

    # load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    if args.show or args.show_dir:
        cfg = trigger_visualization_hook(cfg, args)

    if args.tta:

        if 'tta_model' not in cfg:
            warnings.warn('Cannot find ``tta_model`` in config, '
                          'we will set it as default.')
            cfg.tta_model = dict(
                type='DetTTAModel',
                tta_cfg=dict(
                    nms=dict(type='nms', iou_threshold=0.5), max_per_img=100))
        if 'tta_pipeline' not in cfg:
            warnings.warn('Cannot find ``tta_pipeline`` in config, '
                          'we will set it as default.')
            test_data_cfg = cfg.test_dataloader.dataset
            while 'dataset' in test_data_cfg:
                test_data_cfg = test_data_cfg['dataset']
            cfg.tta_pipeline = deepcopy(test_data_cfg.pipeline)
            flip_tta = dict(
                type='TestTimeAug',
                transforms=[
                    [
                        dict(type='RandomFlip', prob=1.),
                        dict(type='RandomFlip', prob=0.)
                    ],
                    [
                        dict(
                            type='PackDetInputs',
                            meta_keys=('img_id', 'img_path', 'ori_shape',
                                       'img_shape', 'scale_factor', 'flip',
                                       'flip_direction'))
                    ],
                ])
            cfg.tta_pipeline[-1] = flip_tta
        cfg.model = ConfigDict(**cfg.tta_model, module=cfg.model)
        cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline

    # build the runner from config
    if 'runner_type' not in cfg:
        # build the default runner
        runner = Runner.from_cfg(cfg)
    else:
        # build customized runner from the registry
        # if 'runner_type' is set in the cfg
        runner = RUNNERS.build(cfg)

    # add `DumpResults` dummy metric
    if args.out is not None:
        assert args.out.endswith(('.pkl', '.pickle')), \
            'The dump file must be a pkl file.'
        runner.test_evaluator.metrics.append(
            DumpDetResults(out_file_path=args.out))

    # start testing
    runner.test()


if __name__ == '__main__':
    main()

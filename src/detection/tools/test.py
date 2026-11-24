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
        print("[Telemetry] Silenced raw COCOeval 12-line printout; activated clean streamlined test metrics.")
    except Exception as e:
        print(f"[Telemetry] Notice on pycocotools patching: {e}")

_patch_cocoeval_silent()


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

    # Reduce the number of repeated compilations and improve
    # testing speed.
    setup_cache_size_limit_of_dynamo()

    # load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # Auto-sanitize dataset annotations (fixes 'ignore': '0' string bug & unifies to 1 class 'caries')
    _sanitize_cfg_annotations(cfg)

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

    # Ensure training-only custom hooks (VisualProgressBarHook, etc.) do not crash the test runner
    if hasattr(cfg, 'custom_hooks') and cfg.custom_hooks:
        cfg.custom_hooks = [
            h for h in cfg.custom_hooks
            if isinstance(h, dict) and h.get('type') not in (
                'VisualProgressBarHook', 'CariesTelemetryAndHubHook',
                'WandbUploadHook', 'HuggingFaceUploadHook'
            )
        ]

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
    metrics = runner.test() or {}

    global _LAST_COCO_PRECISION, _LAST_COCO_RECALL
    p_val = _LAST_COCO_PRECISION if _LAST_COCO_PRECISION > 0 else float(metrics.get('coco/bbox_mAP_50', metrics.get('bbox_mAP_50', 0.0)))
    r_val = _LAST_COCO_RECALL if _LAST_COCO_RECALL > 0 else float(metrics.get('coco/bbox_mAR', metrics.get('coco/bbox_mAR_100', metrics.get('bbox_mAR_100', 0.0))))
    m50 = float(metrics.get('coco/bbox_mAP_50', metrics.get('bbox_mAP_50', 0.0)))
    m95 = float(metrics.get('coco/bbox_mAP', metrics.get('bbox_mAP', 0.0)))
    m75 = float(metrics.get('coco/bbox_mAP_75', metrics.get('bbox_mAP_75', 0.0)))
    ms = float(metrics.get('coco/bbox_mAP_s', metrics.get('bbox_mAP_s', 0.0)))
    mm = float(metrics.get('coco/bbox_mAP_m', metrics.get('bbox_mAP_m', 0.0)))
    ml = float(metrics.get('coco/bbox_mAP_l', metrics.get('bbox_mAP_l', 0.0)))
    fitness = 0.1 * m50 + 0.9 * m95

    # Clean Streamlined Banner
    print("\n" + "=" * 88)
    print(f"🦷 DINODENTAL {'DINOv2-BASE' if 'dinov2' in str(args.config).lower() else 'DINOv3-BASE'} CARIES TEST BENCHMARK")
    print("=" * 88)
    print(f"| Precision : {p_val:.4f} ({p_val*100:5.1f}%) | Recall    : {r_val:.4f} ({r_val*100:5.1f}%)")
    print(f"| mAP@50    : {m50:.4f} ({m50*100:5.1f}%) | mAP@50-95 : {m95:.4f} ({m95*100:5.1f}%)")
    print(f"| Fitness   : {fitness:.4f} ({fitness*100:5.1f}%) | mAP@75    : {m75:.4f} ({m75*100:5.1f}%)")
    print("=" * 88 + "\n")

    # Save metrics JSON directly to work_dir
    import json
    from pathlib import Path
    test_json_out = Path(cfg.work_dir) / "test_metrics.json"
    saved_payload = {
        'precision': p_val,
        'recall': r_val,
        'bbox_mAP': m95,
        'bbox_mAP_50': m50,
        'bbox_mAP_75': m75,
        'bbox_mAP_s': ms,
        'bbox_mAP_m': mm,
        'bbox_mAP_l': ml,
        'fitness': fitness,
        'raw_metrics': {k: float(v) if hasattr(v, 'item') or isinstance(v, (int, float)) else str(v) for k, v in (metrics or {}).items()}
    }
    try:
        with open(test_json_out, 'w', encoding='utf-8') as f:
            json.dump(saved_payload, f, indent=2)
    except Exception:
        pass


if __name__ == '__main__':
    main()

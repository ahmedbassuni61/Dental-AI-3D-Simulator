from __future__ import annotations

import argparse
import ast
import os
import re
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


def require_package(import_fn, feature_name: str):
    try:
        return import_fn()
    except ImportError as exc:
        raise ImportError(
            f'{feature_name} requires an OpenMMLab runtime environment '
            f'with mmengine and mmdet installed.') from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description='Unified DINOv3 downstream evaluation entrypoint.')
    parser.add_argument(
        'target',
        nargs='?',
        default='list',
        help='Config path, relative config path, or substring to match. '
        'Use "list" to show available configs.')
    parser.add_argument(
        '--action',
        choices=['list', 'stats', 'flops', 'test', 'all'],
        default='all',
        help='Evaluation action to run.')
    parser.add_argument(
        '--checkpoint',
        help='Checkpoint path. If omitted, the script tries cfg.load_from, '
        'cfg.work_dir/last_checkpoint, then the newest epoch_*.pth.')
    parser.add_argument(
        '--work-dir',
        help='Override work dir for test/eval outputs.')
    parser.add_argument(
        '--num-images',
        type=int,
        default=1,
        help='Number of validation images used for FLOPs estimation.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        help='Override config settings, e.g. key=value.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='Job launcher for testing.')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def parse_cfg_options(raw_options):
    if not raw_options:
        return None
    parsed = {}
    for item in raw_options:
        if '=' not in item:
            raise ValueError(f'Invalid cfg-option "{item}". Expected key=value.')
        key, value = item.split('=', 1)
        try:
            parsed_value = ast.literal_eval(value)
        except Exception:
            parsed_value = value
        parsed[key] = parsed_value
    return parsed


def discover_configs():
    configs = []
    for path in ROOT.rglob('*.py'):
        if path.name == Path(__file__).name:
            continue
        if '__pycache__' in path.parts:
            continue
        configs.append(path)
    return sorted(configs)


def print_config_list():
    configs = discover_configs()
    print(f'Found {len(configs)} DINOv3 downstream configs under {ROOT}:')
    for path in configs:
        print(f'  - {path.relative_to(ROOT)}')


def resolve_config(target: str) -> Path:
    if target == 'list':
        return None

    target_path = Path(target)
    candidates = discover_configs()

    if target_path.is_file():
        return target_path.resolve()

    rooted = (ROOT / target).resolve()
    if rooted.is_file():
        return rooted

    normalized = target.replace('\\', '/').lower()
    matches = [
        path for path in candidates
        if normalized in str(path.relative_to(ROOT)).replace('\\', '/').lower()
        or normalized in path.name.lower()
    ]
    if not matches:
        raise FileNotFoundError(
            f'No config matched "{target}" under {ROOT}. Use "list" first.')
    if len(matches) > 1:
        rel = '\n'.join(f'  - {path.relative_to(ROOT)}' for path in matches)
        raise ValueError(f'Ambiguous target "{target}". Matches:\n{rel}')
    return matches[0]


def load_cfg(config_path: Path, cfg_options=None) -> Config:
    def _imports():
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmengine.utils import import_modules_from_strings
        return Config, init_default_scope, import_modules_from_strings

    Config, init_default_scope, import_modules_from_strings = require_package(
        _imports, 'Config loading')

    cfg = Config.fromfile(str(config_path))
    if cfg_options:
        cfg.merge_from_dict(cfg_options)
    if 'custom_imports' in cfg:
        import_modules_from_strings(**cfg['custom_imports'])
    init_default_scope(cfg.get('default_scope', 'mmdet'))
    return cfg


def human_int(value: int) -> str:
    return f'{value:,}'


def summarize_config(cfg: Config, config_path: Path):
    print('=' * 88)
    print(f'Config     : {config_path}')
    print(f'Relative   : {config_path.relative_to(ROOT)}')
    print(f'Work dir   : {cfg.get("work_dir", "<unset>")}')

    train_ds = cfg.get('train_dataloader', {}).get('dataset', {})
    val_ds = cfg.get('val_dataloader', {}).get('dataset', {})
    if train_ds:
        print(
            f'Train data : root={train_ds.get("data_root")} '
            f'ann={train_ds.get("ann_file")} img={train_ds.get("data_prefix")}')
    if val_ds:
        print(
            f'Val data   : root={val_ds.get("data_root")} '
            f'ann={val_ds.get("ann_file")} img={val_ds.get("data_prefix")}')
    print('=' * 88)


def build_model(cfg: Config):
    def _imports():
        from mmdet.registry import MODELS
        return MODELS

    MODELS = require_package(_imports, 'Model building')

    return MODELS.build(cfg.model)


def collect_param_stats(cfg: Config):
    model = build_model(cfg)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('Parameter statistics')
    print(f'  Total params     : {human_int(total)}')
    print(
        f'  Trainable params : {human_int(trainable)} '
        f'({trainable / total * 100:.2f}%)')
    return total, trainable


def collect_flops(cfg: Config, num_images: int):
    def _imports():
        from mmengine.analysis import get_model_complexity_info
        from mmengine.analysis.print_helper import _format_size
        from mmengine.model import revert_sync_batchnorm
        from mmengine.runner import Runner
        return get_model_complexity_info, _format_size, revert_sync_batchnorm, Runner

    get_model_complexity_info, _format_size, revert_sync_batchnorm, Runner = (
        require_package(_imports, 'FLOPs analysis'))

    flops_cfg = cfg.copy()
    flops_cfg.val_dataloader.batch_size = 1
    flops_cfg.work_dir = tempfile.TemporaryDirectory().name

    data_loader = Runner.build_dataloader(flops_cfg.val_dataloader)
    model = build_model(flops_cfg)
    if torch.cuda.is_available():
        model = model.cuda()
    model = revert_sync_batchnorm(model)
    model.eval()
    original_forward = model.forward

    avg_flops = []
    params = None
    input_shape = None
    for idx, data_batch in enumerate(data_loader):
        if idx >= num_images:
            break
        data = model.data_preprocessor(data_batch)
        sample = data['data_samples'][0]
        input_shape = getattr(sample, 'batch_input_shape', sample.pad_shape)
        model.forward = partial(original_forward, data_samples=data['data_samples'])
        outputs = get_model_complexity_info(
            model,
            None,
            inputs=data['inputs'],
            show_table=False,
            show_arch=False)
        avg_flops.append(outputs['flops'])
        params = outputs['params']

    if not avg_flops:
        raise RuntimeError('No validation data available for FLOPs estimation.')

    mean_flops = _format_size(int(np.average(avg_flops)))
    params_fmt = _format_size(params)
    print('Complexity statistics')
    print(f'  Input shape : {input_shape}')
    print(f'  FLOPs       : {mean_flops}')
    print(f'  Params      : {params_fmt}')
    return mean_flops, params_fmt


def _extract_epoch_key(path: Path):
    match = re.search(r'epoch_(\d+)\.pth$', path.name)
    if match:
        return int(match.group(1))
    return -1


def resolve_checkpoint(cfg: Config, explicit_checkpoint: str | None):
    candidates = []

    if explicit_checkpoint:
        ckpt = Path(explicit_checkpoint).expanduser().resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f'Checkpoint not found: {ckpt}')
        return ckpt

    load_from = cfg.get('load_from')
    if load_from:
        path = Path(str(load_from)).expanduser()
        if path.is_file():
            return path.resolve()
        candidates.append(path)

    work_dir = cfg.get('work_dir')
    if work_dir:
        wd = Path(str(work_dir)).expanduser()
        last_ckpt = wd / 'last_checkpoint'
        if last_ckpt.is_file():
            content = last_ckpt.read_text(encoding='utf-8').strip()
            if content:
                ckpt = Path(content).expanduser()
                if not ckpt.is_absolute():
                    ckpt = (wd / ckpt).resolve()
                if ckpt.is_file():
                    return ckpt
        epoch_ckpts = sorted(
            wd.glob('epoch_*.pth'),
            key=_extract_epoch_key,
            reverse=True)
        if epoch_ckpts:
            return epoch_ckpts[0].resolve()

    tried = '\n'.join(f'  - {item}' for item in candidates) or '  - <none>'
    raise FileNotFoundError(
        'Unable to auto-resolve checkpoint. Provide --checkpoint explicitly.\n'
        f'Tried:\n{tried}')


def run_test(cfg: Config, checkpoint: Path, work_dir: str | None, launcher: str):
    def _imports():
        from mmengine.runner import Runner
        from mmdet.registry import RUNNERS
        from mmdet.utils import setup_cache_size_limit_of_dynamo
        return Runner, RUNNERS, setup_cache_size_limit_of_dynamo

    Runner, RUNNERS, setup_cache_size_limit_of_dynamo = require_package(
        _imports, 'Model evaluation')

    setup_cache_size_limit_of_dynamo()

    test_cfg = cfg.copy()
    test_cfg.launcher = launcher
    test_cfg.load_from = str(checkpoint)
    if work_dir is not None:
        test_cfg.work_dir = work_dir
    elif test_cfg.get('work_dir', None) is None:
        test_cfg.work_dir = str(Path('./work_dirs') / checkpoint.stem)

    if 'runner_type' not in test_cfg:
        runner = Runner.from_cfg(test_cfg)
    else:
        runner = RUNNERS.build(test_cfg)

    metrics = runner.test()
    print('Evaluation metrics')
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            print(f'  {key}: {value}')
    else:
        print(f'  {metrics}')
    return metrics


def main():
    args = parse_args()
    cfg_options = parse_cfg_options(args.cfg_options)

    if args.action == 'list' or args.target == 'list':
        print_config_list()
        return

    config_path = resolve_config(args.target)
    cfg = load_cfg(config_path, cfg_options)
    summarize_config(cfg, config_path)

    if args.action in ('stats', 'all'):
        collect_param_stats(cfg)

    if args.action in ('flops', 'all'):
        collect_flops(cfg, args.num_images)

    if args.action in ('test', 'all'):
        checkpoint = resolve_checkpoint(cfg, args.checkpoint)
        print(f'Checkpoint : {checkpoint}')
        run_test(cfg, checkpoint, args.work_dir, args.launcher)


if __name__ == '__main__':
    main()

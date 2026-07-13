"""Unified evaluation entry for DINOv3 downstream segmentation tasks.

Examples:
    python projects/dinov3/evaluate_downstream.py --list
    python projects/dinov3/evaluate_downstream.py --task Impacted_r4
    python projects/dinov3/evaluate_downstream.py --task DC1000_r16 --checkpoint /path/to/model.pth
    python projects/dinov3/evaluate_downstream.py --config /path/to/config.py --checkpoint /path/to/model.pth
"""

import argparse
import glob
import os
import os.path as osp
from collections import OrderedDict

import numpy as np
from mmengine.config import Config, DictAction
from mmengine.logging import MMLogger, print_log
from mmengine.runner import Runner
from prettytable import PrettyTable

from mmseg.evaluation.metrics import IoUMetric
from mmseg.registry import METRICS


ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))


DINOV3_DOWNSTREAM_TASKS = {
    'Impacted_r4': dict(
        dataset='Impacted',
        config='projects/dinov3/Impacted/dinov3_vitbImpacted_lora.py',
        work_dir='work_dirs/lora_official_vitb/Impacted_r4',
    ),
    'Impacted_r16': dict(
        dataset='Impacted',
        config='projects/dinov3/Impacted/dinov3_vitbImpacted_lora.py',
        work_dir='work_dirs/lora_official_vitb/Impacted_r16',
    ),
    'Periodontitis_r4': dict(
        dataset='Periodontitis',
        config='projects/dinov3/Periodontitis/dinov3_vitbPeriodontitis_lora.py',
        work_dir='work_dirs/lora_official_vitb/Periodontitis_r4',
    ),
    'Periodontitis_r16': dict(
        dataset='Periodontitis',
        config='projects/dinov3/Periodontitis/dinov3_vitbPeriodontitis_lora.py',
        work_dir='work_dirs/lora_official_vitb/Periodontitis_r16',
    ),
    'DC1000_r4': dict(
        dataset='DC1000',
        config='projects/dinov3/dc1000/dinov3_vitbCaries_lora.py',
        work_dir='work_dirs/lora_official_vitb/DC1000_r4',
    ),
    'DC1000_r16': dict(
        dataset='DC1000',
        config='projects/dinov3/dc1000/dinov3_vitbCaries_lora.py',
        work_dir='work_dirs/lora_official_vitb/DC1000_r16',
    ),
}


@METRICS.register_module(force=True)
class BinarySpeSenMetric(IoUMetric):
    """Binary segmentation metric with specificity and sensitivity.

    The metric assumes class 0 is background and class 1 is foreground. It
    keeps the IoUMetric outputs and adds Spe/Sen for the foreground class.
    """

    def __init__(self, **kwargs):
        super().__init__(iou_metrics=['mIoU', 'mDice'], **kwargs)

    def compute_metrics(self, results):
        logger = MMLogger.get_current_instance()
        if self.format_only:
            logger.info('results are saved to output_dir')
            return OrderedDict()

        results = tuple(zip(*results))
        assert len(results) == 4
        total_area_intersect = sum(results[0])
        total_area_union = sum(results[1])
        total_area_pred_label = sum(results[2])
        total_area_label = sum(results[3])

        ret_metrics = self.total_area_to_metrics(
            total_area_intersect, total_area_union, total_area_pred_label,
            total_area_label, self.metrics, self.nan_to_num, self.beta)

        metrics = dict()
        ret_metrics_summary = OrderedDict({
            key: np.round(np.nanmean(value) * 100, 2)
            for key, value in ret_metrics.items()
        })
        for key, value in ret_metrics_summary.items():
            metrics[key if key == 'aAcc' else 'm' + key] = value

        if len(total_area_intersect) >= 2:
            tp = total_area_intersect[1]
            fp = total_area_pred_label[1] - total_area_intersect[1]
            fn = total_area_label[1] - total_area_intersect[1]
            tn = total_area_intersect[0]
            metrics['Spe'] = float(np.round(tn / (tn + fp + 1e-10) * 100, 2))
            metrics['Sen'] = float(np.round(tp / (tp + fn + 1e-10) * 100, 2))

        ret_metrics.pop('aAcc', None)
        ret_metrics_class = OrderedDict({
            key: np.round(value * 100, 2)
            for key, value in ret_metrics.items()
        })
        ret_metrics_class.update({'Class': self.dataset_meta['classes']})
        ret_metrics_class.move_to_end('Class', last=False)
        table = PrettyTable()
        for key, value in ret_metrics_class.items():
            table.add_column(key, value)
        print_log('per class results:', logger)
        print_log('\n' + table.get_string(), logger=logger)

        return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate DINOv3 downstream MMSegmentation tasks.')
    parser.add_argument(
        '--task',
        choices=list(DINOV3_DOWNSTREAM_TASKS) + ['all'],
        help='Known DINOv3 downstream task. Use --list to show details.')
    parser.add_argument('--config', help='Config path for custom evaluation.')
    parser.add_argument(
        '--checkpoint',
        help=('Checkpoint path. If omitted with --task, the newest best*.pth '
              'under the task work_dir is used; otherwise newest iter*.pth.'))
    parser.add_argument(
        '--work-dir',
        help='Directory for evaluation logs. Defaults to the task work_dir.')
    parser.add_argument(
        '--metric',
        choices=['config', 'iou', 'binary-spe-sen'],
        default='iou',
        help=('Metric source. "config" keeps the config evaluator; "iou" uses '
              'mIoU/mDice/mFscore; "binary-spe-sen" adds Spe/Sen.'))
    parser.add_argument(
        '--prefix',
        default=None,
        help='Optional metric prefix, e.g. val or test.')
    parser.add_argument(
        '--out',
        type=str,
        help='Directory to save output predictions for offline evaluation.')
    parser.add_argument(
        '--show', action='store_true', help='Show prediction results.')
    parser.add_argument(
        '--show-dir', help='Directory where painted predictions are saved.')
    parser.add_argument(
        '--wait-time', type=float, default=2, help='Show interval in seconds.')
    parser.add_argument(
        '--tta', action='store_true', help='Enable test-time augmentation.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='Job launcher.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override config options, same format as tools/test.py.')
    parser.add_argument(
        '--list',
        action='store_true',
        help='List known DINOv3 downstream evaluation tasks and exit.')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def abs_path(path):
    if path is None or osp.isabs(path):
        return path
    return osp.join(ROOT, path)


def find_checkpoint(work_dir):
    work_dir = abs_path(work_dir)
    candidates = glob.glob(osp.join(work_dir, 'best*.pth'))
    if not candidates:
        candidates = glob.glob(osp.join(work_dir, 'iter_*.pth'))
    if not candidates:
        raise FileNotFoundError(f'No checkpoint found under {work_dir}')
    return max(candidates, key=osp.getmtime)


def build_evaluator(metric, prefix=None):
    if metric == 'config':
        return None
    if metric == 'binary-spe-sen':
        evaluator = dict(type='BinarySpeSenMetric')
    else:
        evaluator = dict(
            type='IoUMetric', iou_metrics=['mIoU', 'mDice', 'mFscore'])
    if prefix is not None:
        evaluator['prefix'] = prefix
    return evaluator


def trigger_visualization_hook(cfg, args):
    default_hooks = cfg.default_hooks
    if 'visualization' not in default_hooks:
        raise RuntimeError('VisualizationHook must be included in default_hooks.')

    visualization_hook = default_hooks['visualization']
    visualization_hook['draw'] = True
    if args.show:
        visualization_hook['show'] = True
        visualization_hook['wait_time'] = args.wait_time
    if args.show_dir:
        cfg.visualizer['save_dir'] = args.show_dir
    return cfg


def load_eval_cfg(config, checkpoint, work_dir, args):
    cfg = Config.fromfile(config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    cfg.work_dir = work_dir or cfg.get(
        'work_dir', osp.join('./work_dirs', osp.splitext(osp.basename(config))[0]))
    cfg.load_from = checkpoint

    evaluator = build_evaluator(args.metric, args.prefix)
    if evaluator is not None:
        cfg.val_evaluator = evaluator
        cfg.test_evaluator = evaluator.copy()

    if args.show or args.show_dir:
        cfg = trigger_visualization_hook(cfg, args)

    if args.tta:
        cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline
        cfg.tta_model.module = cfg.model
        cfg.model = cfg.tta_model

    if args.out is not None:
        cfg.test_evaluator['output_dir'] = args.out
        cfg.test_evaluator['keep_results'] = True

    return cfg


def iter_requested_tasks(args):
    if args.task == 'all':
        for name in DINOV3_DOWNSTREAM_TASKS:
            yield name, DINOV3_DOWNSTREAM_TASKS[name]
    elif args.task:
        yield args.task, DINOV3_DOWNSTREAM_TASKS[args.task]
    else:
        yield None, dict(config=args.config, work_dir=args.work_dir)


def list_tasks():
    for name, task in DINOV3_DOWNSTREAM_TASKS.items():
        checkpoint = None
        try:
            checkpoint = osp.relpath(find_checkpoint(task['work_dir']), ROOT)
        except FileNotFoundError:
            checkpoint = '<not found>'
        print(f'{name}:')
        print(f'  dataset: {task["dataset"]}')
        print(f'  config: {task["config"]}')
        print(f'  work_dir: {task["work_dir"]}')
        print(f'  auto_checkpoint: {checkpoint}')


def main():
    args = parse_args()

    if args.list:
        list_tasks()
        return
    if not args.task and not args.config:
        raise ValueError('Specify --task or --config, or use --list.')
    if args.task == 'all' and args.checkpoint:
        raise ValueError('--checkpoint cannot be shared with --task all.')

    for task_name, task in iter_requested_tasks(args):
        config = abs_path(task['config'])
        work_dir = abs_path(args.work_dir or task.get('work_dir'))
        checkpoint = abs_path(args.checkpoint)
        if checkpoint is None:
            if task_name is None:
                raise ValueError('--checkpoint is required when using --config.')
            checkpoint = find_checkpoint(task['work_dir'])

        print(f'Evaluating {task_name or osp.basename(config)}')
        print(f'  config: {config}')
        print(f'  checkpoint: {checkpoint}')
        print(f'  work_dir: {work_dir}')

        cfg = load_eval_cfg(config, checkpoint, work_dir, args)
        runner = Runner.from_cfg(cfg)
        runner.test()


if __name__ == '__main__':
    main()

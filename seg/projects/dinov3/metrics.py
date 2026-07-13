from collections import OrderedDict
import numpy as np
from mmengine.logging import MMLogger, print_log
from mmseg.evaluation.metrics import IoUMetric
from mmseg.registry import METRICS
from prettytable import PrettyTable


@METRICS.register_module()
class BinarySpeSenMetric(IoUMetric):
    """Binary metric that adds specificity (Spe) and sensitivity (Sen).

    Assumes class 1 是前景，0 是背景；会同时返回 mIoU/mDice（继承 IoUMetric）。"""

    def __init__(self, **kwargs):
        # keep IoUMetric behaviors but force binary softmax losses; inherits mIoU/mDice
        super().__init__(iou_metrics=['mIoU', 'mDice'], **kwargs)

    def compute_metrics(self, results):
        """Compute mIoU/mDice + Spe/Sen for binary segmentation."""
        logger: MMLogger = MMLogger.get_current_instance()
        if self.format_only:
            logger.info('results are saved to output_dir')
            return OrderedDict()

        # results is list of tuples -> tuple of lists
        results = tuple(zip(*results))
        assert len(results) == 4

        total_area_intersect = sum(results[0])
        total_area_union = sum(results[1])
        total_area_pred_label = sum(results[2])
        total_area_label = sum(results[3])

        ret_metrics = self.total_area_to_metrics(
            total_area_intersect, total_area_union, total_area_pred_label,
            total_area_label, self.metrics, self.nan_to_num, self.beta)

        class_names = self.dataset_meta['classes']
        # summary table
        ret_metrics_summary = OrderedDict({
            ret_metric: np.round(np.nanmean(ret_metric_value) * 100, 2)
            for ret_metric, ret_metric_value in ret_metrics.items()
        })
        metrics = dict()
        for key, val in ret_metrics_summary.items():
            if key == 'aAcc':
                metrics[key] = val
            else:
                metrics['m' + key] = val

        # Spe / Sen assuming class 1 is foreground, 0 is background
        if len(total_area_intersect) >= 2:
            tp = total_area_intersect[1]
            fp = total_area_pred_label[1] - total_area_intersect[1]
            fn = total_area_label[1] - total_area_intersect[1]
            tn = total_area_intersect[0]
            spe = tn / (tn + fp + 1e-10)
            sen = tp / (tp + fn + 1e-10)
            metrics.update({'Spe': float(np.round(spe * 100, 2)),
                            'Sen': float(np.round(sen * 100, 2))})

        # per-class table (optional)
        ret_metrics.pop('aAcc', None)
        ret_metrics_class = OrderedDict({
            ret_metric: np.round(ret_metric_value * 100, 2)
            for ret_metric, ret_metric_value in ret_metrics.items()
        })
        ret_metrics_class.update({'Class': class_names})
        ret_metrics_class.move_to_end('Class', last=False)
        class_table_data = PrettyTable()
        for key, val in ret_metrics_class.items():
            class_table_data.add_column(key, val)
        print_log('per class results:', logger)
        print_log('\n' + class_table_data.get_string(), logger=logger)

        return metrics

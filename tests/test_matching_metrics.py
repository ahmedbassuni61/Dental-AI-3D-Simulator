import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / 'src') not in sys.path:
    sys.path.insert(0, str(repo_root / 'src'))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

"""Unit tests for Hungarian matching and FDI-aware F1 metric scoring."""

import unittest
import numpy as np

from dinodental.evaluation.matching import compute_mask_iou, match_instances
from dinodental.evaluation.metrics import BenchmarkReport, FdiBenchmarkScores


class TestMatchingMetrics(unittest.TestCase):

    def test_compute_mask_iou(self):
        m1 = np.zeros((100, 100), dtype=bool)
        m2 = np.zeros((100, 100), dtype=bool)
        m1[10:30, 10:30] = True
        m2[10:30, 10:30] = True
        self.assertAlmostEqual(compute_mask_iou(m1, m2), 1.0)

        # 50% overlap
        m3 = np.zeros((100, 100), dtype=bool)
        m3[10:30, 20:40] = True
        iou = compute_mask_iou(m1, m3)
        self.assertAlmostEqual(iou, 1.0 / 3.0, places=3)

    def test_hungarian_matching_fdi_aware(self):
        # GT teeth: FDI 11 and FDI 12
        gt1 = np.zeros((100, 100), dtype=bool)
        gt1[10:30, 10:30] = True
        gt2 = np.zeros((100, 100), dtype=bool)
        gt2[10:30, 40:60] = True

        gt_masks = [gt1, gt2]
        gt_fdis = [11, 12]

        # Case 1: Perfect prediction (same geometry and same FDI)
        pred_masks = [gt1.copy(), gt2.copy()]
        pred_fdis = [11, 12]
        res1 = match_instances(gt_masks, gt_fdis, pred_masks, pred_fdis, iou_threshold=0.5)
        self.assertEqual(res1.tp, 2)
        self.assertEqual(res1.tp_fdi, 2)
        self.assertEqual(res1.fp_fdi, 0)
        self.assertEqual(res1.fn_fdi, 0)

        # Case 2: Geometrically correct but wrong FDI on tooth 2 (predicted 21 instead of 12)
        pred_fdis_wrong = [11, 21]
        res2 = match_instances(gt_masks, gt_fdis, pred_masks, pred_fdis_wrong, iou_threshold=0.5)
        self.assertEqual(res2.tp, 2)  # Geometrically matched
        self.assertEqual(res2.tp_fdi, 1)  # Only tooth 1 is FDI-correct
        self.assertEqual(res2.fp_fdi, 1)
        self.assertEqual(res2.fn_fdi, 1)

    def test_benchmark_report_f1(self):
        report = BenchmarkReport()
        # Simulated match result
        gt1 = np.zeros((50, 50), dtype=bool)
        gt1[5:15, 5:15] = True
        res = match_instances([gt1], [11], [gt1], [11], iou_threshold=0.5)
        report.record("frontal", res)

        scores = report.per_view["frontal"]
        self.assertEqual(scores.fdi_precision, 1.0)
        self.assertEqual(scores.fdi_recall, 1.0)
        self.assertEqual(scores.fdi_f1, 1.0)


if __name__ == "__main__":
    unittest.main()

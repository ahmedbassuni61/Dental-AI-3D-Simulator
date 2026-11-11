import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / 'src') not in sys.path:
    sys.path.insert(0, str(repo_root / 'src'))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

"""Unit tests for end-to-end ToothFdiPipeline and post-processing."""

import unittest
from pathlib import Path
import cv2
import numpy as np

from dinodental.models.sam_segmenter import SamToothSegmenter
from dinodental.models.tooth_pipeline import ToothFdiPipeline
from dinodental.models.yolo_detector import ToothDetection, ToothDetectionResult, YoloToothDetector
from dinodental.postprocess.rules import PostProcessParams, postprocess_instances

SAMPLE_IMG = Path(r"c:\Users\AHMED BASSUNI\Downloads\Patient_2\IOP_Center_2.png")


class DummyDetector:
    """Mock detector that produces bounding boxes for testing the pipeline flow."""
    def predict(self, image_bgr: np.ndarray, view_label: str = "frontal") -> ToothDetectionResult:
        h, w = image_bgr.shape[:2]
        dets = [
            ToothDetection(bbox=(w * 0.2, h * 0.3, w * 0.3, h * 0.6), fdi=11, score=0.95, class_id=7),
            ToothDetection(bbox=(w * 0.35, h * 0.3, w * 0.45, h * 0.6), fdi=21, score=0.92, class_id=8),
        ]
        return ToothDetectionResult(detections=dets, image_shape=(h, w))


class TestPipeline(unittest.TestCase):

    def test_postprocessing_rules(self):
        # Create a dummy mask with small speckle
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:60, 20:60] = True  # main tooth
        mask[2, 2] = True          # 1-pixel speckle

        # Duplicate FDI: two masks with FDI 11
        masks = [mask, mask.copy()]
        fdis = [11, 11]
        scores = [0.95, 0.80]

        clean_masks, clean_fdis, clean_scores, raster = postprocess_instances(
            masks, fdis, scores, params=PostProcessParams()
        )

        # Speckle should be removed and duplicate 0.80 should be resolved
        self.assertEqual(len(clean_masks), 1)
        self.assertEqual(clean_fdis[0], 11)
        self.assertEqual(clean_scores[0], 0.95)
        self.assertFalse(clean_masks[0][2, 2])  # speckle removed
        self.assertTrue((raster == 11).any())

        # Cross-class overlap: default (None) keeps both; explicit threshold (0.45) suppresses lower-score mask
        m_a = np.zeros((100, 100), dtype=bool)
        m_a[20:60, 20:60] = True
        m_b = np.zeros((100, 100), dtype=bool)
        m_b[20:60, 22:62] = True
        k_masks, k_fdis, _, _ = postprocess_instances([m_a, m_b], [46, 47], [0.60, 0.80], params=PostProcessParams())
        self.assertEqual(sorted(k_fdis), [46, 47])
        s_masks, s_fdis, _, _ = postprocess_instances(
            [m_a, m_b], [46, 47], [0.60, 0.80], params=PostProcessParams(overlap_iou_threshold=0.45)
        )
        self.assertEqual(s_fdis, [47])

    def test_pipeline_inference_flow(self):
        if not SAMPLE_IMG.exists():
            self.skipTest(f"Sample image not found: {SAMPLE_IMG}")

        img = cv2.imread(str(SAMPLE_IMG))
        self.assertIsNotNone(img)

        detector = DummyDetector()
        segmenter = SamToothSegmenter()
        pipeline = ToothFdiPipeline(detector=detector, segmenter=segmenter)

        pred = pipeline.predict(img, view_label="frontal", apply_postprocessing=True)

        self.assertGreater(len(pred.instances), 0)
        self.assertEqual(len(pred.instances), 2)
        self.assertEqual(pred.fdis, [11, 21])
        self.assertEqual(pred.instances[0].mask.shape, img.shape[:2])
        self.assertIsNotNone(pred.fdi_raster)
        self.assertEqual(pred.fdi_raster.shape, img.shape[:2])


if __name__ == "__main__":
    unittest.main()

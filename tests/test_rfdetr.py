"""Unit tests for RF-DETR Tooth Detector integration with DinoDental."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock
import numpy as np

from dinodental.models.rfdetr_detector import RfDetrToothDetector
from dinodental.models.tooth_pipeline import ToothFdiPipeline
from dinodental.models.yolo_detector import ToothDetectionResult


class MockSupervisionDetections:
    def __init__(self, xyxy, confidence, class_id):
        self.xyxy = np.array(xyxy, dtype=np.float32)
        self.confidence = np.array(confidence, dtype=np.float32)
        self.class_id = np.array(class_id, dtype=int)

    def __len__(self):
        return len(self.xyxy)


class TestRfDetrDetector(unittest.TestCase):
    def setUp(self):
        # Create an instance with mocked internal models
        self.detector = RfDetrToothDetector(weights={}, conf=0.10)

        # Mock front model
        mock_front = MagicMock()
        mock_front.predict.return_value = MockSupervisionDetections(
            xyxy=[[10, 20, 50, 80], [60, 20, 100, 80]],
            confidence=[0.95, 0.88],
            class_id=[7, 8],  # In front/canonical: 7 -> 11, 8 -> 21
        )

        # Mock upper model (16 maxillary classes)
        mock_upper = MagicMock()
        mock_upper.predict.return_value = MockSupervisionDetections(
            xyxy=[[30, 40, 70, 90]],
            confidence=[0.92],
            class_id=[7],  # Upper class 7 -> 11 (Maxillary Central Incisor)
        )

        # Mock right lateral model
        mock_right = MagicMock()
        mock_right.predict.return_value = MockSupervisionDetections(
            xyxy=[[100, 50, 150, 120]],
            confidence=[0.90],
            class_id=[0],  # Right class 0 -> 18
        )

        self.detector._models = {
            "front": mock_front,
            "upper": mock_upper,
            "right": mock_right,
        }

    def test_predict_front_view(self):
        dummy_img = np.zeros((200, 300, 3), dtype=np.uint8)
        result = self.detector.predict(dummy_img, view_label="frontal")

        self.assertIsInstance(result, ToothDetectionResult)
        self.assertEqual(len(result.detections), 2)
        self.assertEqual(result.detections[0].fdi, 11)
        self.assertEqual(result.detections[1].fdi, 21)
        self.assertAlmostEqual(result.detections[0].score, 0.95, places=2)

    def test_predict_upper_view(self):
        dummy_img = np.zeros((200, 300, 3), dtype=np.uint8)
        result = self.detector.predict(dummy_img, view_label="upper_occlusal")

        self.assertEqual(len(result.detections), 1)
        self.assertEqual(result.detections[0].fdi, 11)

    def test_mirror_reflection_left_buccal(self):
        dummy_img = np.zeros((200, 300, 3), dtype=np.uint8)
        result = self.detector.predict(dummy_img, view_label="left_buccal")

        self.assertEqual(len(result.detections), 1)
        # Tooth 18 mirrored should become tooth 28
        self.assertEqual(result.detections[0].fdi, 28)
        # Coordinate x1 should be mirrored: 300 - 150 = 150
        self.assertAlmostEqual(result.detections[0].bbox[0], 150.0)


if __name__ == "__main__":
    unittest.main()

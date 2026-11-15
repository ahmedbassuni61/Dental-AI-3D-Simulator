import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import unittest
import numpy as np
import torch

from dinodental.data.converter_yolo import VIEW_FDI_LABELS
from dinodental.models.fault_encoder import (
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)
from dinodental.models.sam_segmenter import SamToothSegmenter
from dinodental.models.tooth_pipeline import ToothFdiPipeline
from dinodental.models.yolo_detector import ToothDetection, ToothDetectionResult
from dinodental.pipeline import DentalCaseInput, DinoDentalPipeline


class MockViewDetector:
    """Mock detector outputting valid view FDI teeth: front (32), upper (16), lower (16)."""

    def predict(self, image_bgr: np.ndarray, view_label: str = "front") -> ToothDetectionResult:
        h, w = image_bgr.shape[:2]
        if view_label in ("upper", "upper_occlusal"):
            # 16 maxillary teeth
            fdis = [16, 11, 21, 26]
        elif view_label in ("lower", "lower_occlusal"):
            # 16 mandibular teeth
            fdis = [46, 41, 31, 36]
        else:
            # front: 32 teeth
            fdis = [11, 21, 31, 41]

        dets = []
        for i, fdi in enumerate(fdis):
            x1 = w * (0.15 + i * 0.18)
            y1 = h * 0.3
            x2 = x1 + w * 0.12
            y2 = h * 0.6
            dets.append(ToothDetection(bbox=(x1, y1, x2, y2), fdi=fdi, score=0.92, class_id=i))

        return ToothDetectionResult(detections=dets, image_shape=(h, w))


class TestModularPipeline(unittest.TestCase):
    def test_view_fdi_counts_32_16_16(self):
        """Strictly verify front=32, upper=16, lower=16 class counts."""
        self.assertEqual(len(VIEW_FDI_LABELS["front"]), 32)
        self.assertEqual(len(VIEW_FDI_LABELS["upper"]), 16)
        self.assertEqual(len(VIEW_FDI_LABELS["lower"]), 16)

    def test_attach_faults_to_instances(self):
        """Verify attaching detected faults directly to tooth instances via spatial containment."""
        img = np.ones((400, 400, 3), dtype=np.uint8) * 180
        detector = MockViewDetector()
        det_result = detector.predict(img, view_label="upper")

        mock_detected_faults = [
            {"class_name": "caries", "bbox": [det_result.detections[0].bbox[0] + 5, det_result.detections[0].bbox[1] + 5,
                                               det_result.detections[0].bbox[2] - 5, det_result.detections[0].bbox[3] - 5], "score": 0.94}
        ]

        teeth = attach_faults_to_instances(
            instances=det_result.detections,
            image_bgr=img,
            detected_faults=mock_detected_faults,
            threshold=0.5,
            view_label="upper",
        )

        self.assertEqual(len(teeth), len(det_result.detections))
        self.assertEqual(len(teeth[0].faults), 1)
        self.assertEqual(teeth[0].faults[0].fault_name, "caries")
        self.assertAlmostEqual(teeth[0].faults[0].confidence, 0.94)
        for t in teeth:
            self.assertIn(t.fdi, (16, 11, 21, 26))
            self.assertIn("FDI #", t.tooth_name)
            self.assertEqual(t.view_label, "upper")
            self.assertIsInstance(t.faults, list)

    def test_end_to_end_pipeline_multi_view(self):
        """Test full pipeline running a multi-view case with front, upper, and lower images."""
        detector = MockViewDetector()
        segmenter = SamToothSegmenter(weights=None)  # heuristic fallback
        tooth_pipe = ToothFdiPipeline(detector=detector, segmenter=segmenter)

        pipeline = DinoDentalPipeline(
            tooth_pipeline=tooth_pipe,
            fault_threshold=0.5,
        )

        dummy_img = np.zeros((300, 400, 3), dtype=np.uint8)
        case_input = DentalCaseInput(
            case_id="PATIENT_0042",
            images={
                "front": dummy_img,
                "upper": dummy_img,
                "lower": dummy_img,
            },
        )

        output = pipeline.run_case(case_input)

        self.assertEqual(output.case_id, "PATIENT_0042")
        self.assertIsNotNone(output.report)
        self.assertIn("PATIENT_0042", output.report.full_text)
        self.assertGreater(len(output.teeth), 0)
        self.assertIsNotNone(output.odontogram)
        self.assertGreater(len(output.odontogram.present_fdis), 0)

        # Output dict serializability
        out_dict = output.to_dict()
        self.assertIn("case_id", out_dict)
        self.assertIn("report", out_dict)
        self.assertIn("odontogram", out_dict)
        self.assertIn("teeth", out_dict)


if __name__ == "__main__":
    unittest.main()

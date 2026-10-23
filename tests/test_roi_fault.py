import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / 'src') not in sys.path:
    sys.path.insert(0, str(repo_root / 'src'))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

"""Unit tests for DINOv2 Tooth Fault Classifier architecture."""

import unittest
import numpy as np
import torch

from dinodental.models.fault_encoder import ToothFaultClassifier


class TestFaultClassifier(unittest.TestCase):

    def test_fault_classifier_crop_prediction(self):
        model = ToothFaultClassifier(backbone_type="simple", num_faults=5, embed_dim=256, pretrained=False)
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        crop[20:80, 20:80] = 200

        annotations = model.predict_crop(crop, threshold=0.0)
        self.assertEqual(len(annotations), 5)
        self.assertIn(annotations[0].fault_name, model.fault_classes)

    def test_fault_classifier_forward(self):
        model = ToothFaultClassifier(backbone_type="simple", num_faults=5, embed_dim=256, pretrained=False)
        x = torch.randn(2, 3, 128, 128)
        out = model(x)

        self.assertIn("embedding", out)
        self.assertIn("logits", out)
        self.assertIn("probs", out)
        self.assertEqual(out["embedding"].shape, (2, 256))
        self.assertEqual(out["logits"].shape, (2, 5))
        self.assertEqual(out["probs"].shape, (2, 5))
        self.assertTrue((out["probs"] >= 0.0).all() and (out["probs"] <= 1.0).all())


if __name__ == "__main__":
    unittest.main()

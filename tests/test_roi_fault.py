import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / 'src') not in sys.path:
    sys.path.insert(0, str(repo_root / 'src'))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

"""Unit tests for Tooth ROI Extractor and Shared Fault Classifier architecture."""

import unittest
import numpy as np
import torch

from dinodental.models.fault_encoder import ToothFaultClassifier, ToothRoiExtractor


class TestRoiFault(unittest.TestCase):

    def test_roi_extractor(self):
        extractor = ToothRoiExtractor(target_size=(128, 128), padding_ratio=0.10)
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        img[50:150, 50:150] = 200  # square tooth

        mask = np.zeros((300, 300), dtype=bool)
        mask[50:150, 50:150] = True

        patch = extractor.extract_crop(
            image_bgr=img,
            bbox=(50, 50, 150, 150),
            mask=mask,
            fdi=11,
            view_label="frontal",
        )

        self.assertEqual(patch.crop_rgb.shape, (128, 128, 3))
        self.assertEqual(patch.crop_mask.shape, (128, 128))
        self.assertEqual(patch.fdi, 11)
        self.assertEqual(patch.view_label, "frontal")

    def test_fault_classifier_forward(self):
        model = ToothFaultClassifier(backbone_type="simple", num_faults=5, embed_dim=256)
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

import unittest
import numpy as np

from dinodental.data.splits import create_patient_splits
from dinodental.data.converter_yolo import (
    VIEW_FDI_LABELS,
    VIEW_FDI_TO_CLASS,
    VIEW_CLASS_TO_FDI,
    MIRROR_FDI,
)
from dinodental.models.sam_segmenter import SamToothSegmenter
from dinodental.models.yolo_detector import ToothDetection, ToothDetectionResult, YoloToothDetector


class TestViewModels(unittest.TestCase):
    def test_80_10_10_patient_split(self):
        """Verify 800/100/100 patient disjoint split on 1000 patients."""
        patient_keys = [f"Patient_{i:04d}" for i in range(1000)]
        splits = create_patient_splits(
            patient_keys,
            seed=42,
            n_train=800,
            n_val=100,
            n_test=100,
        )
        self.assertEqual(len(splits.train_patients), 800)
        self.assertEqual(len(splits.val_patients), 100)
        self.assertEqual(len(splits.test_patients), 100)

        # Ensure strict disjointness (no data leakage)
        train_set = set(splits.train_patients)
        val_set = set(splits.val_patients)
        test_set = set(splits.test_patients)
        self.assertTrue(train_set.isdisjoint(val_set))
        self.assertTrue(train_set.isdisjoint(test_set))
        self.assertTrue(val_set.isdisjoint(test_set))

    def test_view_class_mappings(self):
        """Verify view FDI subsets and consistent bi-directional mapping (16 for upper/lower, 32 for front, 24 for lateral)."""
        expected_counts = {"upper": 16, "lower": 16, "front": 32, "right": 24}
        for v, expected_n in expected_counts.items():
            fdis = VIEW_FDI_LABELS[v]
            self.assertEqual(len(fdis), expected_n, f"View {v} must have exactly {expected_n} FDI classes")
            self.assertEqual(len(set(fdis)), expected_n, f"View {v} classes must be unique")

            # Check bijection
            fdi_to_cls = VIEW_FDI_TO_CLASS[v]
            cls_to_fdi = VIEW_CLASS_TO_FDI[v]
            self.assertEqual(len(fdi_to_cls), expected_n)
            self.assertEqual(len(cls_to_fdi), expected_n)
            for fdi, idx in fdi_to_cls.items():
                self.assertEqual(cls_to_fdi[idx], fdi)

    def test_sam_segmenter_dual_mode(self):
        """Test SamToothSegmenter fallback and mode detection."""
        # Heuristic fallback mode
        seg_none = SamToothSegmenter(weights=None)
        dummy_img = np.zeros((200, 200, 3), dtype=np.uint8)
        boxes = [(10, 10, 50, 50), (60, 60, 100, 100)]
        masks = seg_none.segment(dummy_img, boxes)
        self.assertEqual(len(masks), 2)
        self.assertEqual(masks[0].shape, (200, 200))

        # ViT-Tiny mode detection
        seg_tiny = SamToothSegmenter(weights="segmentanytooth_vit_tiny.pt")
        seg_tiny._load()
        self.assertIn(seg_tiny._mode, ("hq_tiny", "ultralytics", "fallback"))

    def test_mirror_lateral_remapping(self):
        """Verify lateral mirror mapping preserves bilateral tooth numbering."""
        for fdi_right in (11, 12, 13, 14, 15, 16, 17, 18, 41, 42, 43, 44, 45, 46, 47, 48):
            fdi_left = MIRROR_FDI[fdi_right]
            # Maxillary 1x maps to 2x, Mandibular 4x maps to 3x
            if 11 <= fdi_right <= 18:
                self.assertTrue(21 <= fdi_left <= 28)
            else:
                self.assertTrue(31 <= fdi_left <= 38)
            # Bidirectional inverse check
            self.assertEqual(MIRROR_FDI[fdi_left], fdi_right)

    def test_view_validity_filtering(self):
        """Verify that impossible FDI teeth are pruned for specific views."""
        from dinodental.postprocess.rules import filter_by_view_validity

        dummy_mask = np.ones((50, 50), dtype=bool)
        # In lower occlusal view, upper teeth 11 and 26 are anatomically impossible!
        fdis = [41, 42, 11, 26, 31]
        masks = [dummy_mask] * len(fdis)
        scores = [0.9] * len(fdis)

        clean_m, clean_f, clean_s = filter_by_view_validity(
            masks, fdis, scores, view_label="lower_occlusal"
        )
        self.assertEqual(clean_f, [41, 42, 31])  # 11 and 26 must be pruned!

        # In upper occlusal view, lower teeth 31 and 42 are anatomically impossible!
        clean_m, clean_f, clean_s = filter_by_view_validity(
            masks, fdis, scores, view_label="upper_occlusal"
        )
        self.assertEqual(clean_f, [11, 26])  # 41, 42, 31 must be pruned!

        # In left buccal view, contralateral anterior teeth 11 and 41 are allowed,
        # but contralateral posterior molar 16 is anatomically impossible!
        left_fdis = [21, 26, 11, 41, 16]
        left_masks = [dummy_mask] * len(left_fdis)
        left_scores = [0.9] * len(left_fdis)
        clean_m, clean_f, clean_s = filter_by_view_validity(
            left_masks, left_fdis, left_scores, view_label="left_buccal"
        )
        self.assertEqual(clean_f, [21, 26, 11, 41])  # 16 must be pruned, 11 & 41 preserved!


if __name__ == "__main__":
    unittest.main()


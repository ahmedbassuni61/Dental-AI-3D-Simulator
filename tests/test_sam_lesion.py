"""Tests for lesion-aware fault segmentation in SamToothSegmenter."""

import unittest
import numpy as np

from dinodental.models.sam_segmenter import SamToothSegmenter


class TestSamLesionSegmentation(unittest.TestCase):
    def test_extract_lesion_mask_isolates_cavity(self):
        # Create a synthetic tooth (bright enamel) with a dark cavity in the center
        image = np.full((100, 100, 3), 180, dtype=np.uint8)
        # Add a dark necrotic lesion at (40:60, 40:60)
        image[40:60, 40:60] = 30

        box = (20, 20, 80, 80)
        mask = SamToothSegmenter.extract_lesion_mask(image, box)

        self.assertEqual(mask.shape, (100, 100))
        # The cavity area should be masked
        cavity_slice = mask[42:58, 42:58]
        self.assertTrue(cavity_slice.all())
        # The healthy enamel outside the cavity should NOT be masked
        enamel_slice = mask[20:35, 20:35]
        self.assertFalse(enamel_slice.any())

    def test_segment_faults_with_host_mask(self):
        segmenter = SamToothSegmenter()
        image = np.full((100, 100, 3), 180, dtype=np.uint8)
        image[45:55, 45:55] = 20

        # Host tooth mask
        tooth_mask = np.zeros((100, 100), dtype=bool)
        tooth_mask[30:70, 30:70] = True

        masks = segmenter.segment_faults(
            image_bgr=image,
            fault_boxes=[(40, 40, 60, 60)],
            tooth_masks=[tooth_mask],
        )

        self.assertEqual(len(masks), 1)
        self.assertTrue(masks[0][50, 50])
        # Ensure mask is contained within tooth mask
        self.assertTrue((masks[0] <= tooth_mask).all())


if __name__ == "__main__":
    unittest.main()

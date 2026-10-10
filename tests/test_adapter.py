import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / 'src') not in sys.path:
    sys.path.insert(0, str(repo_root / 'src'))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

"""Unit tests for IOP-Compass dataset adapter using sample Patient_2."""

import unittest
from pathlib import Path

from dinodental.data.adapter import discover_patient, parse_annotation, parse_fdi

SAMPLE_DIR = Path(r"c:\Users\AHMED BASSUNI\Downloads\Patient_2")


class TestAdapter(unittest.TestCase):

    def test_parse_fdi(self):
        self.assertEqual(parse_fdi("11"), 11)
        self.assertEqual(parse_fdi(48), 48)
        self.assertEqual(parse_fdi("23"), 23)
        self.assertIsNone(parse_fdi("invalid"))
        self.assertIsNone(parse_fdi(99))

    def test_discover_patient_sample(self):
        if not SAMPLE_DIR.exists():
            self.skipTest(f"Sample directory not found: {SAMPLE_DIR}")

        prec = discover_patient(SAMPLE_DIR)
        self.assertIsNotNone(prec)
        self.assertEqual(prec.patient_key, "Patient_2")
        self.assertEqual(prec.patient_id, "2")

        # Check all 5 views
        for view in ["frontal", "left_buccal", "right_buccal", "upper_occlusal", "lower_occlusal"]:
            self.assertIn(view, prec.images)
            im_rec = prec.images[view]
            self.assertTrue(im_rec.is_complete)
            self.assertGreater(len(im_rec.instances), 0)

        # Center view has 26 teeth
        center_rec = prec.images["frontal"]
        self.assertEqual(len(center_rec.instances), 26)
        self.assertEqual(center_rec.width, 2020)
        self.assertEqual(center_rec.height, 1096)


if __name__ == "__main__":
    unittest.main()

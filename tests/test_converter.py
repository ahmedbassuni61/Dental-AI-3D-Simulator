import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / 'src') not in sys.path:
    sys.path.insert(0, str(repo_root / 'src'))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

"""Unit tests for YOLO dataset converter and lateral mirroring."""

import tempfile
import unittest
from pathlib import Path

from dinodental.data.adapter import discover_patient
from dinodental.data.converter_yolo import (
    ALL_FDI_LABELS,
    FDI_TO_CLASS,
    MIRROR_FDI,
    export_image_to_yolo,
    tooth_to_yolo_bbox,
    tooth_to_yolo_polygon,
)

SAMPLE_DIR = Path(r"c:\Users\AHMED BASSUNI\Downloads\Patient_2")


class TestConverter(unittest.TestCase):

    def test_fdi_mapping_completeness(self):
        self.assertEqual(len(ALL_FDI_LABELS), 32)
        self.assertEqual(len(FDI_TO_CLASS), 32)
        for fdi in [11, 21, 31, 41, 18, 28, 38, 48]:
            self.assertIn(fdi, FDI_TO_CLASS)

    def test_mirror_fdi_symmetry(self):
        self.assertEqual(MIRROR_FDI[11], 21)
        self.assertEqual(MIRROR_FDI[21], 11)
        self.assertEqual(MIRROR_FDI[34], 44)
        self.assertEqual(MIRROR_FDI[44], 34)

    def test_export_detect_and_seg(self):
        if not SAMPLE_DIR.exists():
            self.skipTest(f"Sample directory not found: {SAMPLE_DIR}")

        prec = discover_patient(SAMPLE_DIR)
        frontal_rec = prec.images["frontal"]

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            img_dir = tmp_path / "images"
            lbl_dir = tmp_path / "labels"

            # 1. Detect export
            ok_det = export_image_to_yolo(frontal_rec, img_dir, lbl_dir, is_segmentation=False)
            self.assertTrue(ok_det)
            lbl_files = list(lbl_dir.glob("*.txt"))
            self.assertEqual(len(lbl_files), 1)
            lines_det = lbl_files[0].read_text().strip().split("\n")
            self.assertEqual(len(lines_det), 26)

            for line in lines_det:
                parts = line.split()
                self.assertEqual(len(parts), 5)
                cls_id = int(parts[0])
                self.assertIn(cls_id, range(32))
                xc, yc, w, h = [float(p) for p in parts[1:]]
                self.assertTrue(0.0 <= xc <= 1.0)
                self.assertTrue(0.0 <= yc <= 1.0)
                self.assertTrue(0.0 < w <= 1.0)
                self.assertTrue(0.0 < h <= 1.0)

            # 2. Seg export
            ok_seg = export_image_to_yolo(frontal_rec, img_dir, lbl_dir, is_segmentation=True)
            self.assertTrue(ok_seg)
            lines_seg = lbl_files[0].read_text().strip().split("\n")
            self.assertEqual(len(lines_seg), 26)
            for line in lines_seg:
                parts = line.split()
                cls_id = int(parts[0])
                self.assertIn(cls_id, range(32))
                coords = [float(p) for p in parts[1:]]
                self.assertGreaterEqual(len(coords), 6)
                for c in coords:
                    self.assertTrue(0.0 <= c <= 1.0)


if __name__ == "__main__":
    unittest.main()

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import unittest
from dinodental.odontogram.fdi import (
    PERMANENT_TEETH_32,
    PERMANENT_TEETH_28,
    THIRD_MOLARS,
    analyze_odontogram,
    get_arch,
    get_quadrant,
    get_side,
    get_tooth_name,
    missing_teeth,
)
from dinodental.odontogram.arch import ArchAlignmentResult, estimate_arch_crowding_from_boxes
from dinodental.report.schema import ToothFaultAnnotation, ToothWithFaults
from dinodental.report.generator import generate_dental_report


class TestOdontogramAndReport(unittest.TestCase):
    def test_fdi_quadrant_and_names(self):
        # 16: Upper Right First Molar (Q1)
        self.assertEqual(get_quadrant(16), 1)
        self.assertEqual(get_arch(16), "maxilla")
        self.assertEqual(get_side(16), "right")
        self.assertIn("First Molar", get_tooth_name(16))

        # 31: Lower Left Central Incisor (Q3)
        self.assertEqual(get_quadrant(31), 3)
        self.assertEqual(get_arch(31), "mandible")
        self.assertEqual(get_side(31), "left")

        # 48: Lower Right Third Molar (Q4)
        self.assertEqual(get_quadrant(48), 4)
        self.assertEqual(get_arch(48), "mandible")
        self.assertEqual(get_side(48), "right")

    def test_missing_teeth_identification(self):
        # Patient missing all 4 third molars (18, 28, 38, 48)
        present = list(PERMANENT_TEETH_28)
        absent = missing_teeth(present, PERMANENT_TEETH_32)
        self.assertEqual(sorted(absent), sorted(list(THIRD_MOLARS)))

        # Odontogram status
        status = analyze_odontogram(present)
        self.assertEqual(status.completeness_pct, 28 / 32 * 100.0)
        self.assertEqual(sorted(status.missing_fdis), sorted(list(THIRD_MOLARS)))
        self.assertEqual(status.missing_excluding_third_molars, [])
        for tm in THIRD_MOLARS:
            self.assertFalse(status.third_molars_present[tm])

    def test_clinical_report_generation(self):
        present_teeth = [11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 31, 32, 41, 42]
        odontogram = analyze_odontogram(present_teeth)

        # Tooth 16 has caries and existing filling
        t16 = ToothWithFaults(
            fdi=16,
            bbox=(100.0, 100.0, 150.0, 150.0),
            score=0.95,
            faults=[
                ToothFaultAnnotation(fault_name="caries", probability=0.91, severity="severe"),
                ToothFaultAnnotation(fault_name="restoration", probability=0.82, severity="moderate"),
            ],
            view_label="upper",
        )
        # Tooth 41 has calculus
        t41 = ToothWithFaults(
            fdi=41,
            bbox=(50.0, 50.0, 80.0, 80.0),
            score=0.93,
            faults=[
                ToothFaultAnnotation(fault_name="calculus", probability=0.74, severity="moderate"),
            ],
            view_label="front",
        )

        arch = ArchAlignmentResult(
            upper_crowding="mild",
            lower_crowding="none",
            midline_displacement_mm=0.2,
            midline_status="Centered",
        )

        report = generate_dental_report(
            case_id="TEST_CASE_01",
            odontogram=odontogram,
            teeth_with_faults=[t16, t41],
            arch_alignment=arch,
            views_examined=["frontal", "upper"],
        )

        self.assertEqual(report.case_id, "TEST_CASE_01")
        self.assertIn("TEST_CASE_01", report.full_text)
        self.assertIn("#16", report.full_text)
        self.assertIn("Caries", report.full_text)
        self.assertIn("#41", report.full_text)
        self.assertIn("Calculus", report.full_text)
        self.assertIn("Dentition Status", report.full_text)
        self.assertIn("Restorative Intervention", report.full_text)
        self.assertIn("Periodontal Maintenance", report.full_text)

        report_dict = report.to_dict()
        self.assertIn("odontogram", report_dict)
        self.assertIn("findings", report_dict)
        self.assertIn("teeth", report_dict)


    def test_zenodo_caries_mapping_and_report(self):
        from types import SimpleNamespace
        from dinodental.models.fault_encoder import assign_detected_faults_to_teeth

        mock_instances = [
            SimpleNamespace(fdi=16, bbox=(100.0, 100.0, 200.0, 200.0), score=0.95),
            SimpleNamespace(fdi=55, bbox=(300.0, 100.0, 400.0, 200.0), score=0.92),
        ]
        # Fault 1: Permanent caries 'D' over tooth 16
        # Fault 2: Deciduous caries 'd' over tooth 55
        mock_faults = [
            {"class_name": "D", "bbox": [110.0, 110.0, 150.0, 150.0], "score": 0.88},
            {"class_name": "d", "bbox": [310.0, 110.0, 350.0, 150.0], "score": 0.84},
        ]
        teeth_with_faults = assign_detected_faults_to_teeth(mock_instances, mock_faults)
        self.assertEqual(len(teeth_with_faults), 2)
        self.assertEqual(teeth_with_faults[0].faults[0].fault_name, "permanent_caries")
        self.assertEqual(teeth_with_faults[1].faults[0].fault_name, "deciduous_caries")

        odontogram = analyze_odontogram([16, 55])
        report = generate_dental_report(
            case_id="CARIES_ZENODO_CASE",
            odontogram=odontogram,
            teeth_with_faults=teeth_with_faults,
            views_examined=["frontal"],
        )
        self.assertIn("Permanent Caries (D)", report.full_text)
        self.assertIn("Deciduous Caries (d)", report.full_text)
        self.assertIn("Restorative Intervention", report.full_text)

if __name__ == "__main__":
    unittest.main()

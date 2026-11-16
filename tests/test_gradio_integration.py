"""Unit tests for integrated DinoDental pipeline, CariesDinoV3Detector, and Gradio UI."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import app_gradio
from dinodental.models.caries_detector import CariesDinoV3Detector
from dinodental.models.sam_segmenter import SamToothSegmenter
from dinodental.models.tooth_pipeline import ToothFdiPipeline
from dinodental.models.yolo_detector import ToothDetection, ToothDetectionResult, YoloToothDetector
from dinodental.pipeline import DinoDentalPipeline
from dinodental.postprocess.rules import PostProcessParams


class _StubYoloDetector:
    """Stub view-specific detector for offline Gradio & pipeline testing."""

    def __init__(self):
        self.conf = 0.15

    def predict(self, image_bgr: np.ndarray, view_label: str = "front") -> ToothDetectionResult:
        h, w = image_bgr.shape[:2]
        fdis = [16, 11, 21, 26] if "upper" in view_label else [46, 41, 31, 36]
        dets = [
            ToothDetection(bbox=(w * (0.1 + i * 0.2), h * 0.25, w * (0.25 + i * 0.2), h * 0.75), fdi=fdi, score=0.9, class_id=i)
            for i, fdi in enumerate(fdis)
        ]
        return ToothDetectionResult(detections=dets, image_shape=(h, w))


class _StubCariesDetector:
    """Stub unified 1-class DINOv3 Caries detector overlapping first tooth."""

    def __init__(self):
        self.score_thr = 0.25

    def predict(self, image_bgr: np.ndarray, score_thr: float | None = None):
        h, w = image_bgr.shape[:2]
        thr = self.score_thr if score_thr is None else score_thr
        if thr > 0.85:
            return []
        return [
            {
                "class_name": "Caries",
                "fault_name": "caries",
                "bbox": [w * 0.13, h * 0.35, w * 0.22, h * 0.65],
                "score": 0.82,
                "confidence": 0.82,
            }
        ]


class TestGradioAndIntegration(unittest.TestCase):
    def test_caries_fault_name_mapping_1cls_and_2cls(self):
        self.assertEqual(CariesDinoV3Detector._map_fault_name("Caries"), "caries")
        self.assertEqual(CariesDinoV3Detector._map_fault_name("d"), "deciduous_caries")
        self.assertEqual(CariesDinoV3Detector._map_fault_name("D"), "permanent_caries")

    def test_caries_resolve_active_classes_ignores_coco_fallback(self):
        class _DummyHead:
            num_classes = 1

        class _DummyRoi:
            bbox_head = _DummyHead()

        class _DummyModel:
            roi_head = _DummyRoi()
            dataset_meta = {"classes": tuple(f"coco_{i}" for i in range(80))}

        self.assertEqual(CariesDinoV3Detector._resolve_active_classes(_DummyModel()), ["Caries"])
        _DummyHead.num_classes = 2
        self.assertEqual(CariesDinoV3Detector._resolve_active_classes(_DummyModel()), ["d", "D"])
        _DummyHead.num_classes = 1
        _DummyModel.dataset_meta = {"classes": ("caries",)}
        self.assertEqual(CariesDinoV3Detector._resolve_active_classes(_DummyModel()), ["caries"])

    def test_caries_resolve_checkpoint_exact_subfolder_match(self):
        files = ["best.pt", "dinov3b_caries/best.pt", "dinov3b_caries/config.py"]

        class _FakeApi:
            def __init__(self, token=None):
                pass

            def list_repo_files(self, repo_id):
                return files

        downloaded = []

        def _fake_download(repo_id, filename, token=None):
            downloaded.append(filename)
            return f"/tmp/cache/{filename}"

        det = CariesDinoV3Detector.__new__(CariesDinoV3Detector)
        det.repo_root = Path("/nonexistent_repo_root")
        det.hf_repo = "ahmedbassuni61/DinoDental"
        with patch.object(det, "_resolve_hf_token", return_value=None), patch.dict(
            sys.modules,
            {
                "huggingface_hub": type(
                    "_M",
                    (),
                    {"HfApi": _FakeApi, "hf_hub_download": staticmethod(_fake_download)},
                )()
            },
        ):
            resolved = det._resolve_checkpoint("dinov3b_caries/best.pt")

        self.assertEqual(downloaded, ["dinov3b_caries/best.pt"])
        self.assertEqual(resolved, Path("/tmp/cache/dinov3b_caries/best.pt"))

    def test_yolo_midline_swap_upper_and_lower(self):
        # Upper central incisors swapped in x -> must be corrected so #11 is left of #21
        d11 = ToothDetection(bbox=(200, 50, 250, 120), fdi=11, score=0.9, class_id=0)
        d21 = ToothDetection(bbox=(100, 50, 150, 120), fdi=21, score=0.9, class_id=1)
        det = YoloToothDetector.__new__(YoloToothDetector)
        det.apply_fdi_postprocessing = True
        fixed = det._apply_fdi_postprocessing([d11, d21], view_label="upper")
        fdi_by_x = [((d.bbox[0] + d.bbox[2]) / 2.0, d.fdi) for d in fixed]
        self.assertEqual([f for _, f in sorted(fdi_by_x)], [11, 21])

    def test_run_image_preserves_front_view_label(self):
        pipe = DinoDentalPipeline(
            tooth_pipeline=ToothFdiPipeline(
                detector=_StubYoloDetector(),
                segmenter=SamToothSegmenter(weights=None),
                postprocess_params=PostProcessParams(overlap_iou_threshold=None),
            ),
            caries_detector=_StubCariesDetector(),
        )
        img_rgb = np.full((120, 180, 3), 150, dtype=np.uint8)
        with patch.object(pipe.view_classifier, "predict_image", side_effect=AssertionError("should not override 'front'")):
            out = pipe.run_image(img_rgb[:, :, ::-1], view_label="front", case_id="FRONT-TEST")
        self.assertIn("front", out.view_predictions)
        self.assertIn("**Views Evaluated:** `front`", out.report.full_text)

    def test_gradio_pipeline_and_render_smoke(self):
        pipe = DinoDentalPipeline(
            tooth_pipeline=ToothFdiPipeline(
                detector=_StubYoloDetector(),
                segmenter=SamToothSegmenter(weights=None),
                postprocess_params=PostProcessParams(overlap_iou_threshold=None),
            ),
            caries_detector=_StubCariesDetector(),
        )
        img_rgb = np.full((240, 360, 3), 180, dtype=np.uint8)
        with patch.object(app_gradio, "get_pipeline", return_value=pipe):
            grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, payload = app_gradio.run_diagnosis(
                image_rgb=img_rgb,
                view_label="upper",
                caries_thr=0.25,
                yolo_conf=0.15,
                case_id="TEST-CASE-01",
                device="cpu",
            )

        self.assertEqual(sam_rgb.shape, img_rgb.shape)
        self.assertEqual(yolo_rgb.shape, img_rgb.shape)
        self.assertEqual(caries_rgb.shape, img_rgb.shape)
        self.assertEqual(grid_rgb.ndim, 3)
        self.assertIn("TEST-CASE-01", report_md)
        self.assertIn("#16", report_md)
        self.assertIn("Dental Caries", report_md)
        self.assertEqual(len(payload["caries_detections"]), 1)

        import gradio as gr
        json_out = gr.JSON().postprocess(payload)
        self.assertIsNotNone(json_out)

    def test_gradio_auto_view_routing(self):
        pipe = DinoDentalPipeline(
            tooth_pipeline=ToothFdiPipeline(
                detector=_StubYoloDetector(),
                segmenter=SamToothSegmenter(weights=None),
                postprocess_params=PostProcessParams(overlap_iou_threshold=None),
            ),
            caries_detector=_StubCariesDetector(),
        )
        img_rgb = np.full((240, 360, 3), 180, dtype=np.uint8)
        with patch.object(app_gradio, "get_pipeline", return_value=pipe):
            grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, payload = app_gradio.run_diagnosis(
                image_rgb=img_rgb,
                view_label="auto",
                caries_thr=0.25,
                yolo_conf=0.15,
                case_id="AUTO-VIEW-TEST",
                device="cpu",
            )
        self.assertIn("view_classification", payload)
        self.assertIn(payload["view_classification"]["selected_view"], ("front", "upper", "lower"))
        self.assertIn("Auto-Routed View", report_md)

    def test_gradio_blocks_build(self):
        demo = app_gradio.create_demo(device="cpu")
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for integrated DinoDental pipeline, CariesDinoV3Detector, and Gradio UI."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import app_gradio
from caries import CariesDinoV3Detector
from sam import SamToothSegmenter
from dinodental.models.tooth_pipeline import ToothFdiPipeline
from yolo import ToothDetection, ToothDetectionResult, YoloToothDetector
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
            grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, payload, carious_fdis = app_gradio.run_diagnosis(
                image_rgb=img_rgb,
                caries_thr=0.25,
                yolo_conf=0.15,
                case_id="TEST-CASE-01",
                device="cpu",
                view_label="upper",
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

    def test_gradio_unified_diagnosis(self):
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
            grid_rgb, sam_rgb, yolo_rgb, caries_rgb, report_md, payload, carious_fdis = app_gradio.run_diagnosis(
                image_rgb=img_rgb,
                caries_thr=0.25,
                yolo_conf=0.15,
                case_id="UNIFIED-TEST",
                device="cpu",
            )
        self.assertIn("Unified 32-Class MoLoRA Detector", report_md)
        self.assertIn("UNIFIED-TEST", report_md)

    def test_gradio_blocks_build(self):
        demo = app_gradio.create_demo(device="cpu")
        self.assertIsNotNone(demo)

    def test_teethsam_checkpoint_resolution(self):
        import tempfile
        from dinodental.surface3d.teethsam_engine import TeethSAMInferenceEngine

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            home_ckpts = tmp_path / "home" / "ckpts"
            home_ckpts.mkdir(parents=True)
            best_pth = home_ckpts / "best.pth"
            sam2_pt = home_ckpts / "sam2.1_hiera_large.pt"
            best_pth.write_bytes(b"stub-best")
            sam2_pt.write_bytes(b"stub-sam2")

            with patch.object(Path, "home", return_value=tmp_path / "home"):
                original_exists = Path.exists

                def _mock_exists(self_path: Path) -> bool:
                    if str(self_path).startswith(str(tmp_path)):
                        return original_exists(self_path)
                    return False

                with patch.object(Path, "exists", _mock_exists):
                    self.assertEqual(TeethSAMInferenceEngine._find_default_checkpoint(), best_pth)
                    self.assertEqual(TeethSAMInferenceEngine._find_sam_checkpoint(), sam2_pt)

    def test_close_tooth_bottom_and_unity_fbx_export(self):
        import tempfile
        import trimesh
        from dinodental.surface3d import close_tooth_bottom, export_unity_grouped_obj

        # Build a multi-part synthetic dental arch: open gum + 2 open-bottom tooth crowns (#11 and #16)
        dome1 = trimesh.creation.icosphere(subdivisions=2, radius=4.5)
        dome1 = dome1.submesh([dome1.triangles_center[:, 2] > -0.5], append=True)
        dome1.apply_translation([-5.0, 0.0, 2.0])

        dome2 = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
        dome2 = dome2.submesh([dome2.triangles_center[:, 2] > -0.5], append=True)
        dome2.apply_translation([12.0, 8.0, 2.0])

        gum = trimesh.creation.box(extents=[30.0, 20.0, 2.0])
        gum.apply_translation([3.0, 4.0, -1.0])

        self.assertFalse(dome1.is_watertight)
        self.assertFalse(dome2.is_watertight)

        # Verify direct close_tooth_bottom seals open dome into watertight closed solid
        cv, cf, stats = close_tooth_bottom(dome1.vertices, dome1.faces)
        self.assertTrue(stats["watertight"])
        self.assertGreater(stats["cap_faces"], 0)
        self.assertGreater(stats["loops_closed"], 0)
        closed_tm = trimesh.Trimesh(vertices=cv, faces=cf, process=False)
        self.assertTrue(closed_tm.is_watertight)
        self.assertGreater(closed_tm.volume, 0.0)

        # Combine into single mesh + vertex labels (0=gum, 11, 16)
        all_verts = np.vstack([gum.vertices, dome1.vertices, dome2.vertices])
        off1 = len(gum.vertices)
        off2 = off1 + len(dome1.vertices)
        all_faces = np.vstack([gum.faces, dome1.faces + off1, dome2.faces + off2])
        labels = np.concatenate([
            np.zeros(len(gum.vertices), dtype=np.int32),
            np.full(len(dome1.vertices), 11, dtype=np.int32),
            np.full(len(dome2.vertices), 16, dtype=np.int32),
        ])
        combined = trimesh.Trimesh(vertices=all_verts, faces=all_faces, process=False)

        with tempfile.TemporaryDirectory() as tmp:
            out_obj = Path(tmp) / "arch_unity_grouped.obj"
            res = export_unity_grouped_obj(
                mesh=combined,
                labels=labels,
                output_obj_path=out_obj,
                scale_to_meters=True,
                write_mtl=True,
                export_glb=True,
                export_fbx=True,
                close_tooth_bottoms=True,
                caries_teeth={16},
            )

            self.assertTrue(res["output_obj"].exists())
            self.assertTrue(res["output_mtl"].exists())
            self.assertTrue(res["output_glb"].exists())
            self.assertTrue(res["output_fbx"].exists())
            self.assertTrue(res["closed_teeth_watertight"]["tooth_11"])
            self.assertTrue(res["closed_teeth_watertight"]["tooth_16"])

            fbx_text = res["output_fbx"].read_text(encoding="utf-8")
            self.assertIn("FBXVersion: 7400", fbx_text)
            self.assertIn('"Model::gum_00", "Mesh"', fbx_text)
            self.assertIn('"Model::tooth_11", "Mesh"', fbx_text)
            self.assertIn('"Model::tooth_16", "Mesh"', fbx_text)
            self.assertIn('"Geometry::tooth_11", "Mesh"', fbx_text)
            self.assertIn('"Material::mat_tooth_16"', fbx_text)
            self.assertIn('P: "UnitScaleFactor", "double", "Number", "",100', fbx_text)
            self.assertIn('C: "OO",1000002,0', fbx_text)

            # Verify GLB loads as multi-node scene with closed tooth sub-meshes
            loaded_scene = trimesh.load(str(res["output_glb"]))
            self.assertIsInstance(loaded_scene, trimesh.Scene)
            self.assertIn("tooth_11", loaded_scene.geometry)
            self.assertIn("tooth_16", loaded_scene.geometry)
            self.assertIn("gum_00", loaded_scene.geometry)
            self.assertTrue(loaded_scene.geometry["tooth_11"].is_watertight)
            self.assertTrue(loaded_scene.geometry["tooth_16"].is_watertight)


if __name__ == "__main__":
    unittest.main()

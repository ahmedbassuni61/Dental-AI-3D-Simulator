import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import tempfile
import pandas as pd
from dinodental.utils.hf_hub import HuggingFaceSync


class TestHuggingFaceSyncHierarchy(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.temp_dir.name) / "run_test_01"
        self.weights_dir = self.run_dir / "weights"
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        (self.weights_dir / "best.pt").write_text("dummy_weight")

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("dinodental.utils.hf_hub.HuggingFaceSync._init_repo")
    @patch("dinodental.utils.hf_hub.HuggingFaceSync._resolve_token", return_value="dummy_token")
    @patch("dinodental.utils.hf_hub.HuggingFaceSync._fetch_remote_overall_best", return_value=0.9350)
    def test_run_best_saved_without_overwriting_overall_best(self, mock_fetch, mock_tok, mock_init):
        sync = HuggingFaceSync(
            run_dir=self.run_dir,
            run_name="run_test_01",
            repo_id="test/repo",
            update_overall_best=True,
            overall_best_map50=0.9350,
        )
        sync.api = MagicMock()

        # Simulate epoch 1 with mAP50 = 0.50 (beats run best -1.0, but inferior to overall best 0.9350)
        df = pd.DataFrame([{"epoch": 1, "metrics/mAP50(B)": 0.50, "metrics/mAP50-95(B)": 0.35}])
        df.to_csv(self.run_dir / "results.csv", index=False)

        res = sync.check_and_upload()
        self.assertTrue(res)

        # Check uploaded files:
        uploaded_paths = [call.kwargs.get("path_in_repo") for call in sync.api.upload_file.call_args_list]

        # Must have uploaded to run folder:
        self.assertIn("runs/run_test_01/best.pt", uploaded_paths)
        self.assertIn("runs/run_test_01/results.csv", uploaded_paths)

        # MUST NOT have overwritten root best.pt or root README.md!
        self.assertNotIn("best.pt", uploaded_paths)
        self.assertNotIn("README.md", uploaded_paths)

    @patch("dinodental.utils.hf_hub.HuggingFaceSync._init_repo")
    @patch("dinodental.utils.hf_hub.HuggingFaceSync._resolve_token", return_value="dummy_token")
    def test_beats_overall_best_updates_both(self, mock_tok, mock_init):
        sync = HuggingFaceSync(
            run_dir=self.run_dir,
            run_name="run_sota",
            repo_id="test/repo",
            update_overall_best=True,
            overall_best_map50=0.9350,
        )
        sync.api = MagicMock()

        # Simulate epoch 10 with mAP50 = 0.9420 (beats overall best 0.9350!)
        df = pd.DataFrame([{"epoch": 10, "metrics/mAP50(B)": 0.9420, "metrics/mAP50-95(B)": 0.89}])
        df.to_csv(self.run_dir / "results.csv", index=False)

        res = sync.check_and_upload()
        self.assertTrue(res)

        uploaded_paths = [call.kwargs.get("path_in_repo") for call in sync.api.upload_file.call_args_list]

        # Both run folder AND root best.pt should be updated!
        self.assertIn("runs/run_sota/best.pt", uploaded_paths)
        self.assertIn("best.pt", uploaded_paths)
        self.assertIn("README.md", uploaded_paths)

    @patch("dinodental.utils.hf_hub.HuggingFaceSync._init_repo")
    @patch("dinodental.utils.hf_hub.HuggingFaceSync._resolve_token", return_value="dummy_token")
    def test_attach_and_epoch_callback(self, mock_tok, mock_init):
        sync = HuggingFaceSync(
            run_dir=self.run_dir,
            run_name="run_callback_test",
            repo_id="test/repo",
            update_overall_best=True,
            overall_best_map50=0.9350,
        )
        sync.api = MagicMock()

        # Mock YOLO model with add_callback
        mock_model = MagicMock()
        registered_callbacks = {}

        def mock_add_callback(name, cb):
            registered_callbacks[name] = cb

        mock_model.add_callback.side_effect = mock_add_callback

        sync.attach(mock_model)
        self.assertIn("on_fit_epoch_end", registered_callbacks)
        self.assertIn("on_train_end", registered_callbacks)

        # Mock trainer finishing an epoch with improved score
        df = pd.DataFrame([{"epoch": 3, "metrics/mAP50(B)": 0.82, "metrics/mAP50-95(B)": 0.65}])
        df.to_csv(self.run_dir / "results.csv", index=False)

        mock_trainer = MagicMock()
        mock_trainer.rank = 0
        mock_trainer.save_dir = str(self.run_dir)

        # Trigger callback directly (as Ultralytics does at epoch end)
        registered_callbacks["on_fit_epoch_end"](mock_trainer)

        uploaded_paths = [call.kwargs.get("path_in_repo") for call in sync.api.upload_file.call_args_list]
        self.assertIn("runs/run_callback_test/best.pt", uploaded_paths)

    @patch("dinodental.utils.hf_hub.HuggingFaceSync._init_repo")
    @patch("dinodental.utils.hf_hub.HuggingFaceSync._resolve_token", return_value="dummy_token")
    def test_fitness_improvement_uploads_even_if_map50_lower(self, mock_tok, mock_init):
        sync = HuggingFaceSync(
            run_dir=self.run_dir,
            run_name="run_fitness_test",
            repo_id="test/repo",
            update_overall_best=False,
        )
        sync.api = MagicMock()

        # Epoch 1: High mAP50 (0.8820), moderate mAP50-95 (0.7000) -> Fitness: 0.7182
        df1 = pd.DataFrame([{"epoch": 1, "metrics/mAP50(B)": 0.8820, "metrics/mAP50-95(B)": 0.7000}])
        df1.to_csv(self.run_dir / "results.csv", index=False)
        self.assertTrue(sync.check_and_upload())
        self.assertEqual(sync.last_uploaded_epoch, 1)

        sync.api.upload_file.reset_mock()

        # Epoch 2: Slightly lower mAP50 (0.8810), but much higher mAP50-95 (0.7600) -> Fitness: 0.7721 (Better overall model!)
        df2 = pd.DataFrame([
            {"epoch": 1, "metrics/mAP50(B)": 0.8820, "metrics/mAP50-95(B)": 0.7000},
            {"epoch": 2, "metrics/mAP50(B)": 0.8810, "metrics/mAP50-95(B)": 0.7600},
        ])
        df2.to_csv(self.run_dir / "results.csv", index=False)

        # Must upload because YOLO fitness improved!
        self.assertTrue(sync.check_and_upload())
        self.assertEqual(sync.last_uploaded_epoch, 2)
        uploaded_paths = [call.kwargs.get("path_in_repo") for call in sync.api.upload_file.call_args_list]
        self.assertIn("runs/run_fitness_test/best.pt", uploaded_paths)


if __name__ == "__main__":
    unittest.main()

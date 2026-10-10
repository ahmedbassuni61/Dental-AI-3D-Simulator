"""Hugging Face automatic model synchronization for DinoDental."""

from __future__ import annotations

import os
import time
import threading
from pathlib import Path
from typing import Optional


class HuggingFaceSync:
    """Monitors training progress and pushes best checkpoint to Hugging Face Hub when mAP50 improves."""

    def __init__(
        self,
        run_dir: str | Path,
        repo_id: str = "ahmedbassuni61/DinoDental",
        repo_name: str = "DinoDental",
        secret_key: str = "Hugging_face",
        private: bool = False,
    ):
        self.run_dir = Path(run_dir)
        self.secret_key = secret_key
        self.repo_name = repo_name
        self.private = private
        self.token = self._resolve_token()
        self.api = None
        self.repo_id = repo_id
        self.best_map50 = -1.0
        self.last_uploaded_epoch = -1
        self._watcher_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        if self.token:
            self._init_repo(repo_id)

    def _resolve_token(self) -> Optional[str]:
        # 1. Try Kaggle UserSecretsClient
        try:
            from kaggle_secrets import UserSecretsClient
            user_secrets = UserSecretsClient()
            token = user_secrets.get_secret(self.secret_key)
            if token:
                return token.strip()
        except Exception:
            pass

        # 2. Try case-insensitive variants from Kaggle secrets if exact name differed
        try:
            from kaggle_secrets import UserSecretsClient
            user_secrets = UserSecretsClient()
            for key_variant in ["Hugging_face", "HUGGING_FACE", "HF_TOKEN", "huggingface"]:
                try:
                    tok = user_secrets.get_secret(key_variant)
                    if tok:
                        return tok.strip()
                except Exception:
                    continue
        except Exception:
            pass

        # 3. Try environment variables
        for key in ["HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", self.secret_key]:
            val = os.environ.get(key)
            if val:
                return val.strip()

        print(
            f"[⚠️ Hugging Face] Could not find secret '{self.secret_key}' in Kaggle secrets or environment.\n"
            "   In Kaggle, go to: Add-ons -> Secrets -> Add Secret with Label: 'Hugging_face' and your HF Write Token."
        )
        return None

    def _init_repo(self, repo_id: Optional[str]):
        try:
            from huggingface_hub import HfApi
            self.api = HfApi(token=self.token)
            if not repo_id:
                user_info = self.api.whoami()
                username = user_info.get("name", user_info.get("preferred_username", "user"))
                self.repo_id = f"{username}/{self.repo_name}"
            else:
                self.repo_id = repo_id

            self.api.create_repo(
                repo_id=self.repo_id,
                repo_type="model",
                exist_ok=True,
                private=self.private,
            )
            print(f"[✅ Hugging Face Connected] Target repo: https://huggingface.co/{self.repo_id}")
        except Exception as e:
            print(f"[⚠️ Hugging Face Init Notice] {e}")
            self.api = None

    def _get_active_run_dir(self) -> Path:
        """Finds the latest active run directory matching pattern (handles auto-incremented folders like -2, -3)."""
        parent = self.run_dir.parent
        if not parent.exists():
            return self.run_dir
        matching = [d for d in parent.glob(f"{self.run_dir.name}*") if d.is_dir()]
        if matching:
            matching.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            return matching[0]
        return self.run_dir

    def check_and_upload(self) -> bool:
        """Inspects results.csv and weights/best.pt; uploads if mAP50 improved."""
        if not self.api or not self.repo_id:
            return False

        with self._lock:
            active_dir = self._get_active_run_dir()
            csv_path = active_dir / "results.csv"
            best_weight = active_dir / "weights" / "best.pt"

            if not csv_path.exists() or not best_weight.exists():
                return False

            try:
                import pandas as pd
                df = pd.read_csv(csv_path)
                if df.empty:
                    return False

                df.columns = [c.strip() for c in df.columns]

                # Locate epoch column
                epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]
                latest_epoch = int(df.iloc[-1][epoch_col])

                # Locate mAP50 column
                map50_candidates = [c for c in df.columns if "mAP50(B)" in c or c == "mAP50" or "metrics/mAP50" in c]
                if not map50_candidates:
                    return False
                map50_col = map50_candidates[0]
                current_map50 = float(df.iloc[-1][map50_col])

                if current_map50 > self.best_map50 and latest_epoch != self.last_uploaded_epoch:
                    prev_best = self.best_map50
                    self.best_map50 = current_map50
                    self.last_uploaded_epoch = latest_epoch

                    print(
                        f"\n[🚀 Hugging Face Push] Epoch {latest_epoch}: New best mAP50 = {current_map50:.4f} "
                        f"(previous: {max(prev_best, 0.0):.4f}). Uploading best.pt..."
                    )

                    # Give filesystem a moment to flush checkpoint
                    time.sleep(1.0)

                    # Upload best.pt
                    self.api.upload_file(
                        path_or_fileobj=str(best_weight),
                        path_in_repo="best.pt",
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=f"Epoch {latest_epoch}: New best mAP50 = {current_map50:.4f}",
                    )

                    # Upload results.csv
                    self.api.upload_file(
                        path_or_fileobj=str(csv_path),
                        path_in_repo="results.csv",
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=f"Epoch {latest_epoch}: Update results.csv",
                    )

                    # Upload results.png if it exists
                    results_png = active_dir / "results.png"
                    if results_png.exists():
                        try:
                            self.api.upload_file(
                                path_or_fileobj=str(results_png),
                                path_in_repo="results.png",
                                repo_id=self.repo_id,
                                repo_type="model",
                                commit_message=f"Epoch {latest_epoch}: Update results.png",
                            )
                        except Exception:
                            pass

                    # Create and upload model card README
                    self._upload_readme(df.iloc[-1], latest_epoch, current_map50)
                    print(f"[✅ Hugging Face Push Success] Successfully pushed: https://huggingface.co/{self.repo_id}")
                    return True

            except Exception as e:
                print(f"[⚠️ HF Sync Error] {e}")

        return False

    def _upload_readme(self, row, epoch: int, map50: float):
        try:
            map50_95_candidates = [c for c in row.index if "mAP50-95" in c]
            map50_95 = float(row[map50_95_candidates[0]]) if map50_95_candidates else 0.0

            p_candidates = [c for c in row.index if "precision" in c.lower()]
            p_val = float(row[p_candidates[0]]) if p_candidates else 0.0

            r_candidates = [c for c in row.index if "recall" in c.lower()]
            r_val = float(row[r_candidates[0]]) if r_candidates else 0.0

            readme_content = f"""---
license: agpl-3.0
tags:
- yolo
- yolo26
- dental
- dentistry
- fdi
- object-detection
- iop-compass
datasets:
- IOP-Compass
---

# DinoDental YOLO26 32-Class FDI Tooth Detector

End-to-end 32-class FDI tooth detector trained on the **IOP-Compass** clinical photographic dataset (700 patients, 3,500 photos).

## Best Checkpoint Metrics (Epoch {epoch})

| Metric | Score |
| :--- | :--- |
| **mAP@50** | **{map50:.4f}** |
| **mAP@50-95** | **{map50_95:.4f}** |
| **Precision** | **{p_val:.4f}** |
| **Recall** | **{r_val:.4f}** |

## Usage

```python
from ultralytics import YOLO

# Load weights directly from this Hugging Face repository
model = YOLO('best.pt')

# Run inference on intraoral photographic views
results = model('path_to_dental_view.png', conf=0.25)
results[0].show()
```
"""
            import tempfile
            with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".md", delete=False) as f:
                f.write(readme_content)
                temp_path = f.name

            self.api.upload_file(
                path_or_fileobj=temp_path,
                path_in_repo="README.md",
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"Update model card (Epoch {epoch}, mAP50 {map50:.4f})",
            )
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        except Exception:
            pass

    def start_watcher(self, poll_interval: float = 10.0) -> threading.Thread:
        """Starts a background daemon thread that checks results every `poll_interval` seconds."""
        self._stop_event.clear()

        def _worker():
            while not self._stop_event.is_set():
                self.check_and_upload()
                self._stop_event.wait(poll_interval)
            # Final check when stopping
            self.check_and_upload()

        self._watcher_thread = threading.Thread(target=_worker, daemon=True, name="HFSyncWatcher")
        self._watcher_thread.start()
        print(f"[*] Hugging Face background watcher active (polling every {poll_interval}s).")
        return self._watcher_thread

    def stop_watcher(self):
        """Signals the background watcher thread to finish and perform a final check."""
        self._stop_event.set()
        if self._watcher_thread and self._watcher_thread.is_alive():
            self._watcher_thread.join(timeout=3.0)

    def on_fit_epoch_end(self, trainer):
        """Called directly by Ultralytics trainer at the end of each validation epoch."""
        self.check_and_upload()

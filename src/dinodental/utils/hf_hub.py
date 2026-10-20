"""Hugging Face automatic model synchronization and experiment registry for DinoDental."""

from __future__ import annotations

import io
import os
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional


class HuggingFaceSync:
    """Monitors training progress and pushes checkpoints to Hugging Face Hub.

    Distinguishes between:
    1. Specific Run Best: Saved in `runs/<run_name>/best.pt` whenever this run improves.
    2. Overall Best: Saved at root `best.pt` ONLY when this run exceeds the all-time
       record across all runs (e.g. beating 0.9356 mAP50).
    """

    def __init__(
        self,
        run_dir: str | Path,
        repo_id: str = "ahmedbassuni61/DinoDental",
        run_name: Optional[str] = None,
        repo_name: str = "DinoDental",
        secret_key: str = "Hugging_face",
        private: bool = False,
        save_to_run_folder: bool = True,
        runs_prefix: str = "runs",
        update_overall_best: bool = True,
        overall_best_map50: Optional[float] = None,
        branch: str = "main",
        ignore_remote_best: bool = False,
        **kwargs,
    ):
        self.run_dir = Path(run_dir)
        self.run_name = run_name or self.run_dir.name
        self.repo_name = repo_name
        self.secret_key = secret_key
        self.private = private
        self.save_to_run_folder = save_to_run_folder
        self.runs_prefix = runs_prefix.strip("/")
        self.update_overall_best = update_overall_best
        self.branch = branch
        self.ignore_remote_best = ignore_remote_best

        # Run-specific folder in repository (e.g., 'runs/yolo26m_teeth_fdi_full_cohort-2')
        if save_to_run_folder:
            self.run_folder = f"{self.runs_prefix}/{self.run_name}".strip("/")
        else:
            self.run_folder = ""

        self.token = self._resolve_token()
        self.api = None
        self.repo_id = repo_id

        # Track best score for this specific destination folder (initialized from remote if exists)
        if not ignore_remote_best and self.run_folder:
            remote_fitness, remote_map50 = self._fetch_remote_folder_best(self.run_folder)
            self.run_best_fitness = remote_fitness
            self.run_best_map50 = remote_map50
        else:
            self.run_best_fitness = -1.0
            self.run_best_map50 = -1.0

        self.last_uploaded_epoch = -1
        self.last_best_mtime = 0.0

        # Track overall champion score across all runs
        if overall_best_map50 is not None:
            self.overall_best_map50 = float(overall_best_map50)
        else:
            self.overall_best_map50 = self._fetch_remote_overall_best()

        self._watcher_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        if self.token:
            self._init_repo(repo_id)

    @property
    def best_map50(self) -> float:
        """Backward compatibility property returning the overall best mAP50."""
        return self.overall_best_map50

    @best_map50.setter
    def best_map50(self, val: float):
        self.overall_best_map50 = float(val)

    def __getstate__(self):
        """Prepares state for pickling (PyTorch DDP multiprocessing safety)."""
        state = self.__dict__.copy()
        # Exclude unpicklable threading locks, events, threads, and network clients
        state["_lock"] = None
        state["_stop_event"] = None
        state["_watcher_thread"] = None
        state["api"] = None
        return state

    def __setstate__(self, state):
        """Restores state after unpickling across DDP child processes."""
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._watcher_thread = None
        if self.token:
            try:
                from huggingface_hub import HfApi
                self.api = HfApi(token=self.token)
            except Exception:
                self.api = None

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
            f"[HF Warning] Could not find secret '{self.secret_key}' in Kaggle secrets or environment.\n"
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
            print(f"[HF Connected] Target repo: https://huggingface.co/{self.repo_id}")
            if self.run_folder:
                print(f"[*] Run experiment destination: {self.run_folder}/")
            print(f"[*] Overall champion threshold: {self.overall_best_map50:.4f} mAP50")
        except Exception as e:
            print(f"[HF Init Notice] {e}")
            self.api = None

    def _fetch_remote_overall_best(self) -> float:
        """Attempts to retrieve the current overall best mAP50 from the remote repository's results.csv."""
        if not self.repo_id:
            return 0.0
        try:
            import pandas as pd
            url = f"https://huggingface.co/{self.repo_id}/raw/{self.branch}/results.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "DinoDental-Sync"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                content = resp.read().decode("utf-8")
                df = pd.read_csv(io.StringIO(content))
                df.columns = [c.strip() for c in df.columns]
                map50_candidates = [c for c in df.columns if "mAP50(B)" in c or c == "mAP50" or "metrics/mAP50" in c]
                if map50_candidates:
                    val = float(df[map50_candidates[0]].max())
                    return val
        except Exception:
            pass
        return 0.0

    def _fetch_remote_folder_best(self, folder: str) -> tuple[float, float]:
        """Retrieves the highest existing fitness and mAP50 from remote folder/results.csv on Hugging Face.

        Returns (best_fitness, best_map50). Defaults to (-1.0, -1.0) if no remote results exist.
        """
        if not self.repo_id or not folder:
            return -1.0, -1.0
        try:
            import pandas as pd
            csv_path = f"{folder.strip('/')}/results.csv"
            url = f"https://huggingface.co/{self.repo_id}/raw/{self.branch}/{csv_path}"
            req = urllib.request.Request(url, headers={"User-Agent": "DinoDental-Sync"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                content = resp.read().decode("utf-8")
                df = pd.read_csv(io.StringIO(content))
                if df.empty:
                    return -1.0, -1.0
                df.columns = [c.strip() for c in df.columns]
                map50_candidates = [c for c in df.columns if "mAP50(B)" in c or c == "mAP50" or "metrics/mAP50" in c]
                map95_candidates = [c for c in df.columns if "mAP50-95(B)" in c or "mAP50-95" in c or "metrics/mAP50-95" in c]

                if not map50_candidates:
                    return -1.0, -1.0

                m50_series = df[map50_candidates[0]].astype(float)
                best_map50 = float(m50_series.max())

                if map95_candidates:
                    m95_series = df[map95_candidates[0]].astype(float)
                    fitness_series = 0.1 * m50_series + 0.9 * m95_series
                    best_fitness = float(fitness_series.max())
                else:
                    best_fitness = best_map50

                print(f"[HF Remote Guard] Found existing champion in '{csv_path}': Peak mAP50 = {best_map50:.4f}, Fitness = {best_fitness:.4f}")
                print(f"[*] New checkpoints will ONLY replace remote 'best.pt' if they beat this score.")
                return best_fitness, best_map50
        except Exception:
            pass
        return -1.0, -1.0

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

    def create_tag(self, tag: str, message: Optional[str] = None) -> bool:
        """Freezes the current repository state into a persistent Git tag."""
        if not self.api or not self.repo_id:
            return False
        try:
            self.api.create_tag(
                repo_id=self.repo_id,
                tag=tag,
                tag_message=message or f"Release tag {tag}",
                repo_type="model",
            )
            print(f"[HF Tag Created] https://huggingface.co/{self.repo_id}/tree/{tag}")
            return True
        except Exception as e:
            print(f"[HF Tag Notice] {e}")
            return False

    def create_branch(self, branch: str) -> bool:
        """Creates a new branch on the Hugging Face repository."""
        if not self.api or not self.repo_id:
            return False
        try:
            self.api.create_branch(
                repo_id=self.repo_id,
                branch=branch,
                repo_type="model",
            )
            print(f"[HF Branch Created] https://huggingface.co/{self.repo_id}/tree/{branch}")
            return True
        except Exception as e:
            print(f"[HF Branch Notice] {e}")
            return False

    def archive_current_root_to_run(self, run_name: Optional[str] = None) -> bool:
        """Copies the existing root best.pt and results.csv into runs/<run_name>/ on Hugging Face."""
        if not self.api or not self.repo_id:
            return False
        dest_run = run_name or self.run_name
        dest_dir = f"{self.runs_prefix}/{dest_run}".strip("/")
        try:
            from huggingface_hub import hf_hub_download
            cached_best = hf_hub_download(repo_id=self.repo_id, filename="best.pt", revision=self.branch)
            self.api.upload_file(
                path_or_fileobj=cached_best,
                path_in_repo=f"{dest_dir}/best.pt",
                repo_id=self.repo_id,
                repo_type="model",
                revision=self.branch,
                commit_message=f"Archive current champion to {dest_dir}/best.pt",
            )
            try:
                cached_csv = hf_hub_download(repo_id=self.repo_id, filename="results.csv", revision=self.branch)
                self.api.upload_file(
                    path_or_fileobj=cached_csv,
                    path_in_repo=f"{dest_dir}/results.csv",
                    repo_id=self.repo_id,
                    repo_type="model",
                    revision=self.branch,
                    commit_message=f"Archive current results.csv to {dest_dir}/results.csv",
                )
            except Exception:
                pass
            print(f"[HF Archived Champion] Archived root best.pt into https://huggingface.co/{self.repo_id}/tree/{self.branch}/{dest_dir}")
            return True
        except Exception as e:
            print(f"[HF Archive Notice] {e}")
            return False

    def check_and_upload(self) -> bool:
        """Inspects results.csv and weights/best.pt; uploads if mAP50 improved."""
        if not self.api:
            if self.token:
                try:
                    from huggingface_hub import HfApi
                    self.api = HfApi(token=self.token)
                except Exception:
                    return False
            else:
                return False

        if not self.repo_id:
            return False

        if self._lock is None:
            self._lock = threading.Lock()

        with self._lock:
            active_dir = self._get_active_run_dir()
            csv_path = active_dir / "results.csv"
            weight_candidates = [
                active_dir / "weights" / "best.pt",
                active_dir / "checkpoint_best_total.pth",
                active_dir / "checkpoint_best_ema.pth",
                active_dir / "best.pth",
                active_dir / "best.pt",
            ]
            best_weight = next((w for w in weight_candidates if w.exists()), None)

            if not csv_path.exists() or best_weight is None:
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

                # Locate mAP50-95 column to compute official YOLO fitness: fitness = 0.1 * mAP50 + 0.9 * mAP50-95
                map50_95_candidates = [c for c in df.columns if "mAP50-95(B)" in c or "mAP50-95" in c or "metrics/mAP50-95" in c]
                current_map50_95 = float(df.iloc[-1][map50_95_candidates[0]]) if map50_95_candidates else 0.0

                # Official Ultralytics fitness metric: 0.1 * mAP50 + 0.9 * mAP50-95
                current_fitness = 0.1 * current_map50 + 0.9 * current_map50_95

                # Strictly govern champion status by official Ultralytics composite Fitness:
                fitness_improved = (current_fitness - getattr(self, "run_best_fitness", -1.0)) > 1e-4
                is_new_best = fitness_improved

                if is_new_best and latest_epoch != self.last_uploaded_epoch:
                    prev_run_best = self.run_best_map50
                    prev_fitness = getattr(self, "run_best_fitness", -1.0)
                    self.run_best_fitness = max(prev_fitness, current_fitness)
                    self.run_best_map50 = max(self.run_best_map50, current_map50)
                    self.last_uploaded_epoch = latest_epoch
                    self.last_best_mtime = best_weight.stat().st_mtime if best_weight.exists() else 0.0

                    time.sleep(1.0)
                    results_png = active_dir / "results.png"

                    # -------------------------------------------------------------
                    # 1. SPECIFIC RUN BEST: Upload to runs/<run_name>/
                    # -------------------------------------------------------------
                    if self.run_folder:
                        dest_ext = best_weight.suffix or ".pt"
                        dest_weight = f"{self.run_folder}/best{dest_ext}"
                        dest_csv = f"{self.run_folder}/results.csv"
                        dest_png = f"{self.run_folder}/results.png"
                        run_commit = (
                            f"[{self.run_name}] Epoch {latest_epoch}: Best model "
                            f"(Fitness: {current_fitness:.4f}, mAP50: {current_map50:.4f}, mAP50-95: {current_map50_95:.4f})"
                        )

                        print(
                            f"\n[HF Run Best Update] Epoch {latest_epoch}: Best model updated "
                            f"(Fitness: {current_fitness:.4f}, mAP50: {current_map50:.4f}, mAP50-95: {current_map50_95:.4f}). "
                            f"Uploading to '{self.run_folder}/'..."
                        )

                        self.api.upload_file(
                            path_or_fileobj=str(best_weight),
                            path_in_repo=dest_weight,
                            repo_id=self.repo_id,
                            repo_type="model",
                            revision=self.branch,
                            commit_message=run_commit,
                        )
                        if best_weight.name != f"best{dest_ext}":
                            try:
                                self.api.upload_file(
                                    path_or_fileobj=str(best_weight),
                                    path_in_repo=f"{self.run_folder}/{best_weight.name}",
                                    repo_id=self.repo_id,
                                    repo_type="model",
                                    revision=self.branch,
                                    commit_message=run_commit,
                                )
                            except Exception:
                                pass
                        self.api.upload_file(
                            path_or_fileobj=str(csv_path),
                            path_in_repo=dest_csv,
                            repo_id=self.repo_id,
                            repo_type="model",
                            revision=self.branch,
                            commit_message=f"[{self.run_name}] Epoch {latest_epoch}: Update results.csv",
                        )
                        if results_png.exists():
                            try:
                                self.api.upload_file(
                                    path_or_fileobj=str(results_png),
                                    path_in_repo=dest_png,
                                    repo_id=self.repo_id,
                                    repo_type="model",
                                    revision=self.branch,
                                    commit_message=f"[{self.run_name}] Epoch {latest_epoch}: Update results.png",
                                )
                            except Exception:
                                pass

                        self._upload_run_readme(df.iloc[-1], latest_epoch, current_map50)
                        print(f"[HF Run Best Saved] https://huggingface.co/{self.repo_id}/tree/{self.branch}/{self.run_folder}")

                    # -------------------------------------------------------------
                    # 2. OVERALL BEST: Upload to root best.pt ONLY if SOTA record is beaten
                    # -------------------------------------------------------------
                    if self.update_overall_best and current_map50 > self.overall_best_map50:
                        prev_overall = self.overall_best_map50
                        self.overall_best_map50 = current_map50
                        champion_commit = (
                            f"[HF New Overall SOTA] Run '{self.run_name}' Epoch {latest_epoch}: "
                            f"mAP50 = {current_map50:.4f} (Beat previous best {prev_overall:.4f})"
                        )

                        print(
                            f"\n[HF NEW OVERALL SOTA RECORD!] Epoch {latest_epoch}: mAP50 = {current_map50:.4f} "
                            f"beat previous overall champion ({prev_overall:.4f})! Updating root best.pt & README..."
                        )

                        self.api.upload_file(
                            path_or_fileobj=str(best_weight),
                            path_in_repo="best.pt",
                            repo_id=self.repo_id,
                            repo_type="model",
                            revision=self.branch,
                            commit_message=champion_commit,
                        )
                        self.api.upload_file(
                            path_or_fileobj=str(csv_path),
                            path_in_repo="results.csv",
                            repo_id=self.repo_id,
                            repo_type="model",
                            revision=self.branch,
                            commit_message=champion_commit,
                        )
                        if results_png.exists():
                            try:
                                self.api.upload_file(
                                    path_or_fileobj=str(results_png),
                                    path_in_repo="results.png",
                                    repo_id=self.repo_id,
                                    repo_type="model",
                                    revision=self.branch,
                                    commit_message=champion_commit,
                                )
                            except Exception:
                                pass

                        self._upload_overall_readme(df.iloc[-1], latest_epoch, current_map50)
                        print(f"[HF Overall SOTA Champion Pushed] https://huggingface.co/{self.repo_id}")
                    elif self.update_overall_best:
                        print(
                            f"[HF Root Champion Protected] Root 'best.pt' remains protected at overall best "
                            f"{self.overall_best_map50:.4f} mAP50."
                        )

                    return True

            except Exception as e:
                print(f"[HF Sync Error] {e}")

        return False

    def _upload_run_readme(self, row, epoch: int, map50: float):
        """Uploads a run-specific markdown overview to runs/<run_name>/README.md."""
        try:
            import tempfile
            map50_95_candidates = [c for c in row.index if "mAP50-95" in c]
            map50_95 = float(row[map50_95_candidates[0]]) if map50_95_candidates else 0.0

            p_candidates = [c for c in row.index if "precision" in c.lower()]
            p_val = float(row[p_candidates[0]]) if p_candidates else 0.0

            r_candidates = [c for c in row.index if "recall" in c.lower()]
            r_val = float(row[r_candidates[0]]) if r_candidates else 0.0

            fitness = 0.1 * map50 + 0.9 * map50_95

            is_rfdetr = "rfdetr" in self.runs_prefix.lower() or "rfdetr" in self.run_name.lower()
            model_family_label = "RF-DETR Medium" if is_rfdetr else ("YOLO26m" if "26m" in self.runs_prefix else "YOLO26")
            loader_code = (
                f'from dinodental.models import RfDetrToothDetector\n'
                f'detector = RfDetrToothDetector.from_hf_views(repo_id="{self.repo_id}", subfolder="{self.runs_prefix}")'
                if is_rfdetr else
                f'from ultralytics import YOLO\n'
                f'from huggingface_hub import hf_hub_download\n\n'
                f'checkpoint_path = hf_hub_download(repo_id="{self.repo_id}", filename="{self.run_folder}/best.pt")\n'
                f'model = YOLO(checkpoint_path)'
            )

            lines = [
                f"# {model_family_label} FDI Tooth Detector: `{self.run_name}` View",
                "",
                f"- **Model Family**: `{model_family_label}`",
                f"- **Arch View**: `{self.run_name.upper()}`",
                f"- **Champion Epoch**: **{epoch}**",
                f"- **Composite Fitness**: **{fitness:.4f}**",
                "",
                "### Validation Benchmark Summary",
                "",
                "| Metric | Score | Percentage |",
                "| :--- | :---: | :---: |",
                f"| **Precision** | `{p_val:.4f}` | **{p_val * 100:.1f}%** |",
                f"| **Recall** | `{r_val:.4f}` | **{r_val * 100:.1f}%** |",
                f"| **mAP@50** | `{map50:.4f}` | **{map50 * 100:.1f}%** |",
                f"| **mAP@50-95** | `{map50_95:.4f}` | **{map50_95 * 100:.1f}%** |",
                f"| **Composite Fitness** | `{fitness:.4f}` | **{fitness * 100:.1f}%** |",
                "",
                "### How to Load This Checkpoint",
                "",
                "```python",
                loader_code,
                "```",
                "",
            ]
            content = "\n".join(lines)

            with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".md", delete=False) as f:
                f.write(content)
                temp_path = f.name

            self.api.upload_file(
                path_or_fileobj=temp_path,
                path_in_repo=f"{self.run_folder}/README.md",
                repo_id=self.repo_id,
                repo_type="model",
                revision=self.branch,
                commit_message=f"[{self.run_name}] Update run card (Epoch {epoch}, Fitness {fitness:.4f}, mAP50 {map50:.4f})",
            )
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        except Exception:
            pass

    def finish_training(self, save_dir: Optional[str | Path] = None):
        """Finalizes training synchronization, uploads final results.csv, README card, and champion weights."""
        if save_dir:
            self.run_dir = Path(save_dir)

        # 1. Check if the final model state qualifies as a new champion
        self.check_and_upload()

        # 2. Always ensure the full final results.csv and updated README.md are pushed to Hugging Face
        if not self.api:
            if self.token:
                try:
                    from huggingface_hub import HfApi
                    self.api = HfApi(token=self.token)
                except Exception:
                    return
            else:
                return

        if not self.repo_id or not self.run_folder:
            return

        active_dir = self._get_active_run_dir()
        csv_path = active_dir / "results.csv"
        results_png = active_dir / "results.png"

        if not csv_path.exists():
            return

        try:
            import pandas as pd
            df = pd.read_csv(csv_path)
            if df.empty:
                return
            df.columns = [c.strip() for c in df.columns]
            epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]
            latest_epoch = int(df.iloc[-1][epoch_col])

            map50_cols = [c for c in df.columns if "mAP50(B)" in c or c == "mAP50" or "metrics/mAP50" in c]
            map95_cols = [c for c in df.columns if "mAP50-95(B)" in c or "mAP50-95" in c or "metrics/mAP50-95" in c]

            current_map50 = float(df.iloc[-1][map50_cols[0]]) if map50_cols else 0.0
            current_map95 = float(df.iloc[-1][map95_cols[0]]) if map95_cols else 0.0
            current_fitness = 0.1 * current_map50 + 0.9 * current_map95

            # Upload final complete results.csv
            self.api.upload_file(
                path_or_fileobj=str(csv_path),
                path_in_repo=f"{self.run_folder}/results.csv",
                repo_id=self.repo_id,
                repo_type="model",
                revision=self.branch,
                commit_message=f"[{self.run_name}] Final results.csv (Epoch {latest_epoch}, Fitness: {current_fitness:.4f}, mAP50: {current_map50:.4f})",
            )

            # Upload final updated README.md card
            self._upload_run_readme(df.iloc[-1], latest_epoch, current_map50)

            # Upload results.png if available
            if results_png.exists():
                try:
                    self.api.upload_file(
                        path_or_fileobj=str(results_png),
                        path_in_repo=f"{self.run_folder}/results.png",
                        repo_id=self.repo_id,
                        repo_type="model",
                        revision=self.branch,
                        commit_message=f"[{self.run_name}] Final metric curves (Epoch {latest_epoch})",
                    )
                except Exception:
                    pass

            print(f"[+] Hugging Face final sync complete for [{self.run_name.upper()}]: https://huggingface.co/{self.repo_id}/tree/{self.branch}/{self.run_folder}")
        except Exception as e:
            print(f"[!] HF final sync notice: {e}")

    def _upload_overall_readme(self, row, epoch: int, map50: float):
        """Uploads the repository root README.md for the overall champion model."""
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

End-to-end 32-class FDI tooth detector trained on the **IOP-Compass** clinical photographic dataset (1,000 patients, 17,629 annotated teeth).

## Current Overall Champion: `{self.run_name}` (Epoch {epoch})

| Metric | Score |
| :--- | :--- |
| **mAP@50** | **{map50:.4f}** |
| **mAP@50-95** | **{map50_95:.4f}** |
| **Precision** | **{p_val:.4f}** |
| **Recall** | **{r_val:.4f}** |

## Model Registry Structure

- **Overall Best Checkpoint**: `best.pt` (at repository root)
- **Run-Specific Experiments**: Saved under `{self.runs_prefix}/<run_name>/best.pt`

## Usage

```python
from ultralytics import YOLO

# 1. Load the Overall Champion checkpoint
model = YOLO('best.pt')

# Run inference on intraoral photographic views
results = model('path_to_dental_view.png', conf=0.25)
results[0].show()
```
"""
            with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".md", delete=False) as f:
                f.write(readme_content)
                temp_path = f.name

            self.api.upload_file(
                path_or_fileobj=temp_path,
                path_in_repo="README.md",
                repo_id=self.repo_id,
                repo_type="model",
                revision=self.branch,
                commit_message=f"Update overall champion card: '{self.run_name}' (Epoch {epoch}, mAP50 {map50:.4f})",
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

    def attach(self, model) -> HuggingFaceSync:
        """Registers epoch-end callbacks directly onto an Ultralytics YOLO model.

        This eliminates background polling timers and uploads immediately when an epoch finishes.
        """
        if hasattr(model, "add_callback"):
            model.add_callback("on_fit_epoch_end", self.on_fit_epoch_end)
            model.add_callback("on_train_end", self.on_train_end)
            print("[HF] Registered 'on_fit_epoch_end' and 'on_train_end' callbacks to YOLO model.")
        else:
            print("[HF Warning] Provided model object does not support add_callback.")
        return self

    def on_fit_epoch_end(self, trainer=None):
        """Called directly by Ultralytics trainer at the end of each validation epoch."""
        if trainer is not None:
            # Multi-GPU safety: only Rank 0 uploads
            rank = getattr(trainer, "rank", -1)
            if rank not in (-1, 0):
                return
            if hasattr(trainer, "save_dir") and trainer.save_dir:
                self.run_dir = Path(trainer.save_dir)
                if self.save_to_run_folder and not self.run_name:
                    self.run_name = self.run_dir.name
                    self.run_folder = f"{self.runs_prefix}/{self.run_name}".strip("/")

        self.check_and_upload()

    def on_train_end(self, trainer=None):
        """Called directly by Ultralytics trainer when full training concludes."""
        self.check_and_upload()


def download_view_weights(
    repo_id: str = "ahmedbassuni61/DinoDental",
    subfolder: str = "yolo26n_views",
    views: tuple[str, ...] = ("front", "upper", "lower", "right"),
    revision: str = "main",
) -> dict[str, str]:
    """Download the 4 view-specific YOLO checkpoints from Hugging Face subfolder.

    Returns a dict mapping view name ('front', 'upper', 'lower', 'right') to
    the local cached weight path.
    """
    from huggingface_hub import hf_hub_download

    weights_by_view: dict[str, str] = {}
    for v in views:
        # Look for standard subfolder naming conventions
        candidates = [
            f"{subfolder}/{v}/checkpoint_best_total.pth",
            f"{subfolder}/{v}/checkpoint_best_ema.pth",
            f"{subfolder}/{v}/best.pth",
            f"{subfolder}/{v}/best.pt",
            f"{subfolder}/best_{v}.pth",
            f"{subfolder}/best_{v}.pt",
            f"{subfolder}/{v}.pth",
            f"{subfolder}/{v}.pt",
        ]
        found_path = None
        for filename in candidates:
            try:
                found_path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
                break
            except Exception:
                continue

        if found_path is not None:
            weights_by_view[v] = found_path
        else:
            print(f"[!] Notice: View weights for '{v}' not yet in '{repo_id}/{subfolder}'.")

    return weights_by_view


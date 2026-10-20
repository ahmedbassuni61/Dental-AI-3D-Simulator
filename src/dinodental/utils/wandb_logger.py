"""Weights & Biases (W&B) experiment logging utilities for DinoDental.

Streams live numerical training loss curves, precision, recall, mAP, and fitness metrics directly
from Ultralytics results.csv across both single-GPU and multi-GPU DDP runs.
Zero media/image computing or uploading: purely lightweight, fast, and metric-focused.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Set


class WandbDentalLogger:
    """Monitors Ultralytics YOLO training and synchronizes numerical metric curves and summary to W&B."""

    def __init__(
        self,
        run_dir: str | Path,
        view_name: str,
        project: str = "DinoDental",
        group: str = "yolo26m_views",
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        poll_interval: float = 3.0,
        enabled: bool = True,
    ):
        self.run_dir = Path(run_dir)
        self.view_name = view_name
        self.project = project
        self.group = group
        self.run_name = run_name
        self.config = config or {}
        self.poll_interval = poll_interval
        self.enabled = enabled

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._logged_epochs: Set[int] = set()
        self._wb: Any = None
        self._run: Any = None

        if self.enabled:
            self._init_wandb()

    def _init_wandb(self):
        """Initializes or binds to the active Weights & Biases run."""
        try:
            import wandb
            self._wb = wandb

            prefix = self.group.split("_")[0] if self.group else "experiment"
            run_name = self.run_name or f"{prefix}_{self.view_name}"
            if wandb.run is None:
                self._run = wandb.init(
                    project=self.project,
                    name=run_name,
                    group=self.group,
                    tags=[self.view_name, prefix, "teeth_fdi"],
                    config=self.config,
                    reinit=True,
                )
            else:
                self._run = wandb.run
                if self.config:
                    self._run.config.update(self.config, allow_val_change=True)

            print(f"[+] W&B Live Sync active for [{self.view_name.upper()}]! Run: {self._run.name} ({self._run.url})")
        except Exception as e:
            print(f"[!] WandbDentalLogger initialization notice: {e}")
            self.enabled = False

    def _resolve_active_dir(self) -> Path:
        """Finds active run folder matching pattern (handles auto-incremented folders like front2, front3)."""
        parent = self.run_dir.parent
        if parent.exists():
            matches = [d for d in parent.glob(f"{self.run_dir.name}*") if d.is_dir()]
            if matches:
                matches.sort(key=lambda d: d.stat().st_mtime, reverse=True)
                return matches[0]
        return self.run_dir

    def sync_step(self):
        """Reads results.csv and logs any new epoch metrics to W&B (pure numeric, zero media)."""
        if not self.enabled or not self._wb or not getattr(self._wb, "run", None):
            return

        active_dir = self._resolve_active_dir()
        csv_file = active_dir / "results.csv"

        if csv_file.exists():
            try:
                import pandas as pd
                df = pd.read_csv(csv_file)
                if not df.empty:
                    df.columns = [c.strip() for c in df.columns]
                    epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]

                    for _, row in df.iterrows():
                        try:
                            epoch = int(row[epoch_col])
                        except (ValueError, TypeError):
                            continue

                        if epoch in self._logged_epochs:
                            continue

                        log_dict: Dict[str, Any] = {"epoch": epoch}
                        for col in df.columns:
                            if col == epoch_col:
                                continue
                            val = row[col]
                            if pd.notna(val):
                                try:
                                    log_dict[col] = float(val)
                                except (ValueError, TypeError):
                                    pass

                        # Compute composite fitness: 0.1 * mAP50 + 0.9 * mAP50-95 (supports YOLO & RF-DETR columns)
                        m50 = 0.0
                        for k, v in log_dict.items():
                            kc = k.lower().replace(" ", "").replace("_", "").replace("-", "")
                            if ("map50" in kc or "ap50" in kc) and "95" not in kc:
                                try:
                                    m50 = float(v)
                                    break
                                except (ValueError, TypeError):
                                    pass

                        m95 = 0.0
                        for k, v in log_dict.items():
                            kc = k.lower().replace(" ", "").replace("_", "").replace("-", "")
                            if "map5095" in kc or "ap5095" in kc or (kc.endswith("map") and "50" not in kc) or (kc.endswith("ap") and "50" not in kc):
                                try:
                                    m95 = float(v)
                                    break
                                except (ValueError, TypeError):
                                    pass

                        log_dict["metrics/fitness"] = 0.1 * m50 + 0.9 * m95

                        self._wb.log(log_dict, step=epoch)
                        self._logged_epochs.add(epoch)
            except Exception:
                pass

    def start_watcher(self) -> WandbDentalLogger:
        """Starts background daemon thread polling results.csv during training."""
        if not self.enabled:
            return self

        self._stop_event.clear()

        def _loop():
            while not self._stop_event.is_set():
                self.sync_step()
                self._stop_event.wait(self.poll_interval)
            # Final sweep
            self.sync_step()

        self._thread = threading.Thread(
            target=_loop,
            daemon=True,
            name=f"WandbWatcher-{self.view_name}",
        )
        self._thread.start()
        return self

    def finish_training(self, weights_path: Optional[str | Path] = None):
        """Finalizes training synchronization, updates summary metrics, and cleanly finishes W&B run."""
        if not self.enabled:
            return

        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

        # Final sweep across results.csv
        self.sync_step()

        if not self._wb or not getattr(self._wb, "run", None):
            return

        active_dir = self._resolve_active_dir()
        csv_file = active_dir / "results.csv"

        if csv_file.exists():
            try:
                import pandas as pd
                df = pd.read_csv(csv_file)
                if not df.empty:
                    df.columns = [c.strip() for c in df.columns]
                    epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]
                    map50_cols = [c for c in df.columns if ("map50" in c.lower().replace("_", "").replace("-", "") or "ap50" in c.lower().replace("_", "").replace("-", "")) and "95" not in c]
                    map95_cols = [c for c in df.columns if "map5095" in c.lower().replace("_", "").replace("-", "") or "ap5095" in c.lower().replace("_", "").replace("-", "") or (c.lower().replace("_", "").replace("-", "").endswith("map") and "50" not in c)]
                    p_cols = [c for c in df.columns if "precision" in c.lower() or c.lower().endswith("/p")]
                    r_cols = [c for c in df.columns if "recall" in c.lower() or c.lower().endswith("/r")]

                    if map50_cols and map95_cols:
                        m50_series = df[map50_cols[0]].astype(float)
                        m95_series = df[map95_cols[0]].astype(float)
                        fitness_series = 0.1 * m50_series + 0.9 * m95_series
                        best_idx = fitness_series.idxmax()

                        self._wb.run.summary["best/epoch"] = int(df.loc[best_idx, epoch_col])
                        self._wb.run.summary["best/fitness"] = float(fitness_series.loc[best_idx])
                        self._wb.run.summary["best/mAP50"] = float(m50_series.loc[best_idx])
                        self._wb.run.summary["best/mAP50-95"] = float(m95_series.loc[best_idx])

                        if p_cols:
                            self._wb.run.summary["best/precision"] = float(df.loc[best_idx, p_cols[0]])
                        if r_cols:
                            self._wb.run.summary["best/recall"] = float(df.loc[best_idx, r_cols[0]])

                    # Log entire progression dataframe as an interactive numeric W&B Table
                    self._wb.log({"tables/training_metrics": self._wb.Table(dataframe=df)})
            except Exception as e:
                print(f"[!] W&B final summary notice: {e}")

        # Finish run cleanly
        try:
            self._wb.finish()
            print(f"[+] W&B run yolo26m_{self.view_name} successfully finalized with numeric curves and metrics!")
        except Exception:
            pass


def log_test_benchmark_to_wandb(
    view: str,
    metrics: Any,
    test_images: int = 100,
    project: str = "DinoDental",
    group: str = "yolo26m_views",
    run_name: Optional[str] = None,
):
    """Logs test evaluation numeric metrics and per-tooth FDI breakdown table to Weights & Biases (no media)."""
    try:
        import wandb
        if not os.environ.get("WANDB_API_KEY"):
            return

        prefix = group.split("_")[0] if group else "experiment"
        resolved_run_name = run_name or f"{prefix}_{view}"
        run = wandb.init(
            project=project,
            name=resolved_run_name,
            group=group,
            tags=[view, prefix, "test_benchmark", "unseen_patients"],
            reinit=True,
            resume="allow",
        )

        if isinstance(metrics, dict):
            mp = float(metrics.get("precision", metrics.get("mp", 0.0)))
            mr = float(metrics.get("recall", metrics.get("mr", 0.0)))
            map50 = float(metrics.get("mAP50", metrics.get("map50", metrics.get("AP50", 0.0))))
            map50_95 = float(metrics.get("mAP50-95", metrics.get("map", metrics.get("AP", 0.0))))
            fitness = float(metrics.get("fitness", 0.1 * map50 + 0.9 * map50_95))
            num_instances = int(metrics.get("instances", 0))
            fdi_breakdown = metrics.get("per_tooth_fdi", None)
        else:
            mp = float(metrics.box.mp)
            mr = float(metrics.box.mr)
            map50 = float(metrics.box.map50)
            map50_95 = float(metrics.box.map)
            fitness = 0.1 * map50 + 0.9 * map50_95
            num_instances = int(sum(metrics.nt_per_class)) if getattr(metrics, "nt_per_class", None) is not None else 0
            fdi_breakdown = None

        # Log numeric test metrics
        test_payload = {
            f"test/{view}/precision": mp,
            f"test/{view}/recall": mr,
            f"test/{view}/mAP50": map50,
            f"test/{view}/mAP50-95": map50_95,
            f"test/{view}/fitness": fitness,
            f"test/{view}/instances": num_instances,
            f"test/{view}/images": test_images,
        }
        wandb.log(test_payload)

        # Update run summary
        run.summary["test_mAP50"] = map50
        run.summary["test_mAP50_95"] = map50_95
        run.summary["test_fitness"] = fitness

        # Per-Tooth FDI Metrics Table (pure numeric table, no image media)
        if hasattr(metrics, "box") and hasattr(metrics.box, "p") and metrics.box.p is not None:
            names = metrics.names
            table_data = []
            for c_idx, c_name in names.items():
                p_c = float(metrics.box.p[c_idx]) if c_idx < len(metrics.box.p) else 0.0
                r_c = float(metrics.box.r[c_idx]) if c_idx < len(metrics.box.r) else 0.0
                ap50_c = float(metrics.box.ap50[c_idx]) if c_idx < len(metrics.box.ap50) else 0.0
                ap_c = float(metrics.box.ap[c_idx]) if c_idx < len(metrics.box.ap) else 0.0
                inst_c = int(metrics.nt_per_class[c_idx]) if getattr(metrics, "nt_per_class", None) is not None and c_idx < len(metrics.nt_per_class) else 0
                table_data.append([str(c_name), f"#{c_name}", inst_c, round(p_c, 4), round(r_c, 4), round(ap50_c, 4), round(ap_c, 4)])

            fdi_table = wandb.Table(
                data=table_data,
                columns=["Class", "FDI", "Instances", "Precision", "Recall", "mAP50", "mAP50-95"],
            )
            wandb.log({f"test_tables/{view}_per_tooth_fdi": fdi_table})
        elif isinstance(fdi_breakdown, list):
            fdi_table = wandb.Table(
                data=fdi_breakdown,
                columns=["Class", "FDI", "Instances", "Precision", "Recall", "mAP50", "mAP50-95"],
            )
            wandb.log({f"test_tables/{view}_per_tooth_fdi": fdi_table})

        wandb.finish()
        print(f"[+] Successfully logged [{view.upper()}] test benchmark numeric results to W&B!")
    except Exception as e:
        print(f"[!] W&B test benchmark logging notice: {e}")

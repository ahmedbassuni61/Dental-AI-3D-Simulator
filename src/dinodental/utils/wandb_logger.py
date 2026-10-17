"""Weights & Biases (W&B) experiment logging utilities for DinoDental.

Streams live training loss curves, precision, recall, mAP, and fitness metrics directly
from Ultralytics results.csv across both single-GPU and multi-GPU DDP runs.
Automatically captures diagnostic visual plots (confusion matrices, PR/F1 curves,
validation batch predictions) and logs per-tooth FDI evaluation breakdowns.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


class WandbDentalLogger:
    """Monitors Ultralytics YOLO training and synchronizes all metrics and graphs to Weights & Biases."""

    def __init__(
        self,
        run_dir: str | Path,
        view_name: str,
        project: str = "DinoDental",
        group: str = "yolo26m_views",
        config: Optional[Dict[str, Any]] = None,
        poll_interval: float = 3.0,
        enabled: bool = True,
    ):
        self.run_dir = Path(run_dir)
        self.view_name = view_name
        self.project = project
        self.group = group
        self.config = config or {}
        self.poll_interval = poll_interval
        self.enabled = enabled

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._logged_epochs: Set[int] = set()
        self._logged_plots: Set[str] = set()
        self._wb: Any = None
        self._run: Any = None

        if self.enabled:
            self._init_wandb()

    def _init_wandb(self):
        """Initializes or binds to the active Weights & Biases run."""
        try:
            import wandb
            self._wb = wandb

            run_name = f"yolo26m_{self.view_name}"
            # Check if active run exists with the same name, or initialize a new one
            if wandb.run is None:
                self._run = wandb.init(
                    project=self.project,
                    name=run_name,
                    group=self.group,
                    tags=[self.view_name, "yolo26m", "teeth_fdi"],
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
        """Reads results.csv and logs any new epoch metrics and newly generated plot images to W&B."""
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

                        # Compute composite fitness: 0.1 * mAP50 + 0.9 * mAP50-95
                        m50 = log_dict.get("metrics/mAP50(B)", log_dict.get("metrics/mAP50", 0.0))
                        m95 = log_dict.get("metrics/mAP50-95(B)", log_dict.get("metrics/mAP50-95", 0.0))
                        log_dict["metrics/fitness"] = 0.1 * m50 + 0.9 * m95

                        self._wb.log(log_dict, step=epoch)
                        self._logged_epochs.add(epoch)
            except Exception:
                pass

        # Check and log visual plots as interactive W&B Images
        diagnostic_plots = [
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "F1_curve.png",
            "PR_curve.png",
            "P_curve.png",
            "R_curve.png",
            "labels.png",
            "labels_correlogram.png",
            "val_batch0_labels.jpg",
            "val_batch0_pred.jpg",
            "val_batch1_labels.jpg",
            "val_batch1_pred.jpg",
            "val_batch2_labels.jpg",
            "val_batch2_pred.jpg",
        ]

        for plot_name in diagnostic_plots:
            plot_file = active_dir / plot_name
            if plot_file.exists() and plot_name not in self._logged_plots:
                try:
                    if plot_file.stat().st_size > 1000:
                        self._wb.log({f"plots/{plot_file.stem}": self._wb.Image(str(plot_file))})
                        self._logged_plots.add(plot_name)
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
        """Finalizes training synchronization, updates summary metrics, logs model artifact, and finishes W&B run."""
        if not self.enabled:
            return

        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

        # Final sweep across all files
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
                    map50_cols = [c for c in df.columns if "mAP50(B)" in c or "mAP50" in c]
                    map95_cols = [c for c in df.columns if "mAP50-95(B)" in c or "mAP50-95" in c]
                    p_cols = [c for c in df.columns if "precision" in c.lower()]
                    r_cols = [c for c in df.columns if "recall" in c.lower()]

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

                    # Log entire progression dataframe as an interactive W&B Table
                    self._wb.log({"tables/training_metrics": self._wb.Table(dataframe=df)})
            except Exception as e:
                print(f"[!] W&B final summary notice: {e}")

        # Log best weights artifact if available
        weight_to_log = Path(weights_path) if weights_path else (active_dir / "weights" / "best.pt")
        if weight_to_log.exists():
            try:
                art = self._wb.Artifact(
                    name=f"yolo26m_{self.view_name}_champion",
                    type="model",
                    description=f"Best YOLO26m FDI detector checkpoint for {self.view_name.upper()} arch view",
                    metadata=dict(self._wb.run.summary),
                )
                art.add_file(str(weight_to_log))
                self._wb.log_artifact(art, aliases=["best", "champion"])
            except Exception as e:
                print(f"[!] W&B model artifact notice: {e}")

        # Finish run cleanly
        try:
            self._wb.finish()
            print(f"[+] W&B run yolo26m_{self.view_name} successfully finalized with all graphs and metrics!")
        except Exception:
            pass


def log_test_benchmark_to_wandb(
    view: str,
    metrics: Any,
    test_images: int = 100,
    project: str = "DinoDental",
    group: str = "yolo26m_views",
):
    """Logs test evaluation metrics and per-tooth FDI breakdown charts to Weights & Biases."""
    try:
        import wandb
        if not os.environ.get("WANDB_API_KEY"):
            return

        run_name = f"yolo26m_{view}"
        # Attach or init run for test logging
        run = wandb.init(
            project=project,
            name=run_name,
            group=group,
            tags=[view, "test_benchmark", "unseen_patients"],
            reinit=True,
            resume="allow",
        )

        mp = float(metrics.box.mp)
        mr = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        fitness = 0.1 * map50 + 0.9 * map50_95
        num_instances = int(sum(metrics.nt_per_class)) if getattr(metrics, "nt_per_class", None) is not None else 0

        # Log summary test metrics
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
        run.summary[f"test_mAP50"] = map50
        run.summary[f"test_mAP50_95"] = map50_95
        run.summary[f"test_fitness"] = fitness

        # Per-Tooth FDI Metrics Table and Bar Chart
        if hasattr(metrics.box, "p") and metrics.box.p is not None:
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
            bar_chart = wandb.plot.bar(
                fdi_table,
                "FDI",
                "mAP50",
                title=f"Holdout Test mAP50 by FDI Tooth [{view.upper()}] (100 Unseen Patients)",
            )
            wandb.log({
                f"test_tables/{view}_per_tooth_fdi": fdi_table,
                f"test_charts/{view}_mAP50_per_tooth": bar_chart,
            })

        wandb.finish()
        print(f"[+] Successfully logged [{view.upper()}] test benchmark results and per-tooth charts to W&B!")
    except Exception as e:
        print(f"[!] W&B test benchmark logging notice: {e}")

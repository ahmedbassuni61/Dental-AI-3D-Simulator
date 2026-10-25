#!/usr/bin/env python3
"""
Evaluation, Telemetry, and Hugging Face Hub Synchronization for DINOv3-Base Caries Benchmark.

Usage:
    python tools/evaluate_zenodo_caries.py \
        --work-dir /kaggle/working/work_dirs/dinov3b_caries_zenodo \
        --config detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py \
        --sync-hf \
        --log-wandb
"""

import argparse
import glob
import os
import re
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DINOv3 Caries model, log to W&B, and sync to HF")
    parser.add_argument(
        "--config",
        type=str,
        default="detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py",
        help="Path to MMDetection config file",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="/kaggle/working/work_dirs/dinov3b_caries_zenodo",
        help="Training working directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint. If omitted, automatically resolves best checkpoint.",
    )
    parser.add_argument("--sync-hf", action="store_true", default=True, help="Upload champion to Hugging Face Hub")
    parser.add_argument("--log-wandb", action="store_true", default=True, help="Log metrics to Weights & Biases")
    parser.add_argument("--hf-repo", type=str, default="ahmedbassuni61/DinoDental", help="Hugging Face repo ID")
    parser.add_argument("--hf-subfolder", type=str, default="dinov3b_caries", help="Hugging Face repo subfolder")
    return parser.parse_args()


def resolve_best_checkpoint(work_dir: Path) -> Path:
    bests = sorted(work_dir.glob("best_coco_bbox_mAP_*.pth"), key=os.path.getmtime, reverse=True)
    if bests:
        return bests[0]
    epochs = sorted(work_dir.glob("epoch_*.pth"), key=os.path.getmtime, reverse=True)
    if epochs:
        return epochs[0]
    raise FileNotFoundError(f"No checkpoint (*.pth) found in {work_dir}")


def extract_coco_metrics_from_log(log_path: Path) -> dict:
    metrics = {}
    if not log_path.exists():
        return metrics

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # Look for COCO evaluation summary block
    # Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.354
    patterns = {
        "bbox_mAP": r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
        "bbox_mAP_50": r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
        "bbox_mAP_75": r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.75\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
        "bbox_mAP_s": r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*small\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
        "bbox_mAP_m": r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*medium\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
        "bbox_mAP_l": r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*large\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
        "bbox_mAR_100": r"Average Recall\s+\(AR\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
    }

    for key, pat in patterns.items():
        matches = re.findall(pat, content)
        if matches:
            metrics[key] = float(matches[-1])

    # Per-class AP matching if logged: 'coco/bbox_mAP_copypaste': ...
    return metrics


def main():
    args = parse_args()
    work_dir = Path(args.work_dir)
    config_path = Path(args.config)

    if not config_path.exists():
        # Fallback search inside repo
        alt_config = Path("/kaggle/working/DinoDental") / args.config
        if alt_config.exists():
            config_path = alt_config

    print("=" * 80)
    print("🦷 DINODENTAL: DINOv3-BASE CARIES BENCHMARK EVALUATION")
    print(f"   • Work Dir: {work_dir}")
    print(f"   • Config:   {config_path}")
    print("=" * 80)

    # 1. Resolve Checkpoint
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else resolve_best_checkpoint(work_dir)
    print(f"[*] Champion Checkpoint: {checkpoint_path} ({checkpoint_path.stat().st_size / 1e6:.1f} MB)")

    # 2. Run Test Evaluation via detection/tools/test.py
    env = os.environ.copy()
    env["DINOV3_PATH"] = env.get("DINOV3_PATH", "/kaggle/working/dinov3")
    detection_dir = Path("/kaggle/working/DinoDental/detection")
    repo_dir = Path("/kaggle/working/DinoDental")
    env["PYTHONPATH"] = f"{detection_dir}:{repo_dir}:{env.get('PYTHONPATH', '')}"

    test_script = detection_dir / "tools" / "test.py"
    if not test_script.exists():
        test_script = Path("detection/tools/test.py")

    cmd = [
        sys.executable,
        str(test_script),
        str(config_path),
        str(checkpoint_path),
        "--work-dir",
        str(work_dir),
        "--out",
        str(work_dir / "test_results.pkl"),
    ]
    print(f"\n[*] Executing Test Evaluation: {' '.join(cmd)}")
    subprocess.run(cmd, env=env, check=True)

    # 3. Extract and Format Benchmark Summary
    log_files = sorted(work_dir.glob("*.log"), key=os.path.getmtime, reverse=True)
    metrics = {}
    if log_files:
        metrics = extract_coco_metrics_from_log(log_files[0])

    map_val = metrics.get("bbox_mAP", 0.0)
    map50 = metrics.get("bbox_mAP_50", 0.0)
    map75 = metrics.get("bbox_mAP_75", 0.0)
    map_s = metrics.get("bbox_mAP_s", 0.0)
    map_m = metrics.get("bbox_mAP_m", 0.0)
    map_l = metrics.get("bbox_mAP_l", 0.0)
    mar = metrics.get("bbox_mAR_100", 0.0)

    report_lines = [
        "# Zenodo Dental Caries Benchmark Results (DINOv3-Base)\n",
        f"- **Model:** `Faster R-CNN + Meta DINOv3 ViT-Base/16 (LoRA rank=8)`",
        f"- **Dataset:** *Annotated intraoral image dataset for dental caries detection* (Zenodo 14827784)",
        f"- **Classes:** `d` (Primary / Deciduous caries), `D` (Permanent / Secondary caries)",
        f"- **Checkpoint:** `{checkpoint_path.name}`\n",
        "## Overall Bounding-Box Detection Metrics\n",
        "| Metric | Value | Description |",
        "| :--- | :---: | :--- |",
        f"| **mAP@50** | **{map50:.4f}** ({map50*100:.2f}%) | Primary clinical threshold |",
        f"| **mAP@50-95** | **{map_val:.4f}** ({map_val*100:.2f}%) | Strict COCO primary metric |",
        f"| **mAP@75** | **{map75:.4f}** ({map75*100:.2f}%) | High-precision boundary alignment |",
        f"| **mAP (Small)** | **{map_s:.4f}** ({map_s*100:.2f}%) | Pit-and-fissure early cavities |",
        f"| **mAP (Medium)** | **{map_m:.4f}** ({map_m*100:.2f}%) | Moderate tooth decay lesions |",
        f"| **mAP (Large)** | **{map_l:.4f}** ({map_l*100:.2f}%) | Extensive cavitated decay |",
        f"| **mAR@100** | **{mar:.4f}** ({mar*100:.2f}%) | Detection recall |",
    ]
    report_text = "\n".join(report_lines)
    report_path = work_dir / "benchmark_results.md"
    report_path.write_text(report_text, encoding="utf-8")

    print("\n" + "=" * 80)
    print(report_text)
    print("=" * 80)

    # 4. Weights & Biases Telemetry
    if args.log_wandb:
        try:
            import wandb
            # Check secrets
            wandb_key = os.environ.get("WANDB_API_KEY")
            try:
                from kaggle_secrets import UserSecretsClient
                wandb_key = wandb_key or UserSecretsClient().get_secret("WANDB_API_KEY")
            except Exception:
                pass

            if wandb_key:
                wandb.login(key=wandb_key)
                run = wandb.init(
                    project="DinoDental",
                    group="zenodo_caries",
                    name="dinov3b_caries_zenodo",
                    reinit=True,
                )
                wandb.log({
                    "test/bbox_mAP": map_val,
                    "test/bbox_mAP_50": map50,
                    "test/bbox_mAP_75": map75,
                    "test/bbox_mAP_s": map_s,
                    "test/bbox_mAP_m": map_m,
                    "test/bbox_mAP_l": map_l,
                    "test/bbox_mAR": mar,
                })
                if report_path.exists():
                    wandb.save(str(report_path))
                wandb.finish()
                print("✅ Successfully logged evaluation metrics to Weights & Biases!")
        except Exception as e:
            print(f"[!] W&B logging notice: {e}")

    # 5. Hugging Face Hub Upload
    if args.sync_hf:
        try:
            from huggingface_hub import HfApi
            hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            try:
                from kaggle_secrets import UserSecretsClient
                hf_token = hf_token or UserSecretsClient().get_secret("Hugging_face") or UserSecretsClient().get_secret("HUGGINGFACE_HUB_TOKEN")
            except Exception:
                pass

            if hf_token:
                api = HfApi(token=hf_token)
                subfolder = args.hf_subfolder
                repo_id = args.hf_repo

                print(f"\n[*] Uploading champion weights to Hugging Face: {repo_id}/{subfolder}/best.pth...")
                api.upload_file(
                    path_or_fileobj=str(checkpoint_path),
                    path_in_repo=f"{subfolder}/best.pth",
                    repo_id=repo_id,
                    commit_message=f"Sync DINOv3-Base Caries champion checkpoint ({checkpoint_path.name})",
                )
                if config_path.exists():
                    api.upload_file(
                        path_or_fileobj=str(config_path),
                        path_in_repo=f"{subfolder}/config.py",
                        repo_id=repo_id,
                        commit_message="Sync DINOv3-Base Caries configuration",
                    )
                if report_path.exists():
                    api.upload_file(
                        path_or_fileobj=str(report_path),
                        path_in_repo=f"{subfolder}/benchmark_results.md",
                        repo_id=repo_id,
                        commit_message="Sync DINOv3-Base Caries benchmark report",
                    )
                print(f"✅ Synced to Hugging Face Hub: https://huggingface.co/{repo_id}/tree/main/{subfolder}")
            else:
                print("[!] Hugging Face token not found; skipped Hub upload.")
        except Exception as e:
            print(f"[!] Hugging Face sync notice: {e}")


if __name__ == "__main__":
    main()

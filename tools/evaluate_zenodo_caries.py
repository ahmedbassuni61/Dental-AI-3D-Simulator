#!/usr/bin/env python3
"""
Evaluation, Telemetry, and Hugging Face Hub Synchronization for DINOv3-Base Caries Benchmark.

Supports:
- Local checkpoint resolution and automated download from Hugging Face Hub
- Per-class metric extraction for 'd' (deciduous) and 'D' (permanent) caries
- Markdown report generation (benchmark_results.md and test_benchmark_results.md)
- Weights & Biases metric & table logging
- Hugging Face Hub champion synchronization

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
        help="Path to checkpoint. If omitted, automatically resolves best checkpoint locally or from Hugging Face.",
    )
    parser.add_argument("--sync-hf", action="store_true", default=True, help="Upload champion to Hugging Face Hub")
    parser.add_argument("--log-wandb", action="store_true", default=True, help="Log metrics to Weights & Biases")
    parser.add_argument("--hf-repo", type=str, default="ahmedbassuni61/DinoDental", help="Hugging Face repo ID")
    parser.add_argument("--hf-subfolder", type=str, default="dinov3b_caries", help="Hugging Face repo subfolder")
    return parser.parse_args()


def get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("Hugging_face")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            user_secrets = UserSecretsClient()
            token = user_secrets.get_secret("Hugging_face") or user_secrets.get_secret("HUGGINGFACE_HUB_TOKEN") or user_secrets.get_secret("HF_TOKEN")
        except Exception:
            pass
    return token


def resolve_best_checkpoint(work_dir: Path, hf_repo: str = "ahmedbassuni61/DinoDental", hf_token: str | None = None) -> Path:
    # 1. Search local work_dir
    bests = sorted(work_dir.glob("best_coco_bbox_mAP_*.pth"), key=os.path.getmtime, reverse=True)
    if bests:
        return bests[0]
    epochs = sorted(work_dir.glob("epoch_*.pth"), key=os.path.getmtime, reverse=True)
    if epochs:
        return epochs[0]
    pts = sorted(work_dir.glob("best*.pt*"), key=os.path.getmtime, reverse=True)
    if pts:
        return pts[0]

    # Check parent work_dirs
    for alt_dir in [Path("/kaggle/working/work_dirs"), Path("work_dirs")]:
        alt_bests = sorted(alt_dir.glob("**/best_coco_bbox_mAP_*.pth"), key=os.path.getmtime, reverse=True)
        if alt_bests:
            return alt_bests[0]

    # 2. Download champion checkpoint from Hugging Face Hub
    print(f"[*] Local checkpoint not found in {work_dir}. Searching Hugging Face Hub: {hf_repo}...")
    try:
        from huggingface_hub import HfApi, hf_hub_download
        token = hf_token or get_hf_token()
        api = HfApi(token=token)
        files = api.list_repo_files(repo_id=hf_repo)

        # Priority search for caries weights, prioritizing epoch_12 or highest epoch
        caries_candidates = [
            f for f in files
            if ("caries" in f.lower() or "dinov3" in f.lower())
            and ("best" in f.lower() or f.endswith(".pth") or f.endswith(".pt"))
        ]

        def get_epoch_num(fn: str) -> int:
            m = re.search(r"epoch_(\d+)", fn)
            return int(m.group(1)) if m else -1

        # Prefer explicitly dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth if present
        if "dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth" in files:
            target_file = "dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth"
        elif caries_candidates:
            target_file = max(caries_candidates, key=get_epoch_num)
        else:
            target_file = None

        if not target_file:
            all_bests = [f for f in files if "best" in f.lower() and (f.endswith(".pth") or f.endswith(".pt"))]
            target_file = all_bests[-1] if all_bests else None

        if target_file:
            print(f"[*] Downloading champion weights from Hugging Face: {hf_repo}/{target_file}...")
            dl_path = hf_hub_download(repo_id=hf_repo, filename=target_file, token=token)
            return Path(dl_path)
    except Exception as e:
        print(f"[!] Could not download from Hugging Face Hub: {e}")

    raise FileNotFoundError(f"No checkpoint (*.pth / *.pt) found in {work_dir} or on Hugging Face {hf_repo}")


def extract_coco_metrics_from_log(log_path: Path) -> dict:
    metrics = {}
    if not log_path.exists():
        return metrics

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # Look for COCO evaluation summary block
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

    # Per-class AP from classwise table if present:
    # | d | 0.350 |
    # | D | 0.420 |
    match_d = re.findall(r"\|\s*d\s*\|\s*([\d\.]+)\s*\|", content)
    if match_d:
        metrics["d_mAP"] = float(match_d[-1])
    match_D = re.findall(r"\|\s*D\s*\|\s*([\d\.]+)\s*\|", content)
    if match_D:
        metrics["D_mAP"] = float(match_D[-1])

    return metrics


def main():
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config)

    if not config_path.exists():
        for candidate in [
            Path("/kaggle/working/DinoDental") / args.config,
            Path("DinoDental") / args.config,
            Path("/kaggle/working/custom_caries_config.py"),
        ]:
            if candidate.exists():
                config_path = candidate
                break

    print("=" * 80)
    print("🦷 DINODENTAL: DINOv3-BASE CARIES BENCHMARK EVALUATION")
    print(f"   • Work Dir: {work_dir}")
    print(f"   • Config:   {config_path}")
    print("=" * 80)

    # 1. Resolve Checkpoint
    checkpoint_path = None
    if args.checkpoint:
        cand = Path(args.checkpoint)
        if cand.exists():
            checkpoint_path = cand
        else:
            # Try HF download if filename was provided
            try:
                from huggingface_hub import hf_hub_download
                token = get_hf_token()
                print(f"[*] Downloading specified checkpoint from Hugging Face: {args.hf_repo}/{args.checkpoint}...")
                dl = hf_hub_download(repo_id=args.hf_repo, filename=args.checkpoint, token=token)
                checkpoint_path = Path(dl)
            except Exception as e:
                print(f"[!] Warning on checkpoint download: {e}")

    if not checkpoint_path or not checkpoint_path.exists():
        checkpoint_path = resolve_best_checkpoint(work_dir, hf_repo=args.hf_repo)

    print(f"[*] Champion Checkpoint: {checkpoint_path} ({checkpoint_path.stat().st_size / 1e6:.1f} MB)")

    # 2. Run Test Evaluation via detection/tools/test.py
    env = os.environ.copy()
    env["DINOV3_PATH"] = env.get("DINOV3_PATH", "/kaggle/working/dinov3")
    detection_dir = Path("/kaggle/working/DinoDental/detection")
    repo_dir = Path("/kaggle/working/DinoDental")
    if not detection_dir.exists():
        detection_dir = Path("detection")
        repo_dir = Path(".")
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
    d_map = metrics.get("d_mAP", map_val)
    D_map = metrics.get("D_mAP", map_val)

    report_lines = [
        "# Zenodo Dental Caries Benchmark Results (DINOv3-Base)\n",
        f"- **Model:** `Faster R-CNN + Meta DINOv3 ViT-Base/16 (LoRA rank=8)`",
        f"- **Dataset:** *Annotated intraoral image dataset for dental caries detection* (Zenodo 14827784)",
        f"- **Classes:** `d` (Primary / Deciduous caries), `D` (Permanent / Secondary caries)",
        f"- **Checkpoint:** `{checkpoint_path.name}`\n",
        "## Overall Bounding-Box Detection Metrics\n",
        "| Metric | Value | Description |",
        "| :--- | :---: | :--- |",
        f"| **mAP@50** | **{map50:.4f}** ({map50*100:.2f}%) | Primary clinical detection threshold |",
        f"| **mAP@50-95** | **{map_val:.4f}** ({map_val*100:.2f}%) | Strict COCO primary benchmark |",
        f"| **mAP@75** | **{map75:.4f}** ({map75*100:.2f}%) | High-precision boundary alignment |",
        f"| **mAP (Small)** | **{map_s:.4f}** ({map_s*100:.2f}%) | Pit-and-fissure early cavities (< 32²) |",
        f"| **mAP (Medium)** | **{map_m:.4f}** ({map_m*100:.2f}%) | Moderate enamel/dentin decay |",
        f"| **mAP (Large)** | **{map_l:.4f}** ({map_l*100:.2f}%) | Extensive cavitated decay (> 96²) |",
        f"| **mAR@100** | **{mar:.4f}** ({mar*100:.2f}%) | Average detection recall sensitivity |\n",
        "## Per-Class Breakdown\n",
        "| Class Code | Anatomical Category | Target Population | BBox mAP@50-95 |",
        "| :---: | :--- | :--- | :---: |",
        f"| **d** | Deciduous / Primary Caries | Pediatric Dentition | **{d_map:.4f}** ({d_map*100:.2f}%) |",
        f"| **D** | Permanent / Secondary Caries | Adult Permanent Dentition | **{D_map:.4f}** ({D_map*100:.2f}%) |",
    ]
    report_text = "\n".join(report_lines)

    # Save to both standard report filenames
    for fname in ["test_benchmark_results.md", "benchmark_results.md"]:
        out_f = work_dir / fname
        out_f.write_text(report_text, encoding="utf-8")

    print("\n" + "=" * 80)
    print(report_text)
    print("=" * 80)

    # 4. Weights & Biases Telemetry
    if args.log_wandb:
        try:
            import wandb
            wandb_key = os.environ.get("WANDB_API_KEY")
            if not wandb_key:
                try:
                    from kaggle_secrets import UserSecretsClient
                    wandb_key = UserSecretsClient().get_secret("WANDB_API_KEY")
                except Exception:
                    pass

            if wandb_key:
                wandb.login(key=wandb_key)
                run = wandb.init(
                    project="DinoDental",
                    group="zenodo_caries",
                    name="dinov3b_caries_zenodo_eval",
                    reinit=True,
                )
                wandb.log({
                    "eval/bbox_mAP": map_val,
                    "eval/bbox_mAP_50": map50,
                    "eval/bbox_mAP_75": map75,
                    "eval/bbox_mAP_s": map_s,
                    "eval/bbox_mAP_m": map_m,
                    "eval/bbox_mAP_l": map_l,
                    "eval/bbox_mAR": mar,
                    "eval/d_deciduous_mAP": d_map,
                    "eval/D_permanent_mAP": D_map,
                })
                report_path = work_dir / "test_benchmark_results.md"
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
            hf_token = get_hf_token()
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
                # Also upload under best.pt alias if requested by user convention
                try:
                    api.upload_file(
                        path_or_fileobj=str(checkpoint_path),
                        path_in_repo=f"{subfolder}/best.pt",
                        repo_id=repo_id,
                        commit_message=f"Sync DINOv3-Base Caries best.pt alias ({checkpoint_path.name})",
                    )
                except Exception:
                    pass

                if config_path.exists():
                    api.upload_file(
                        path_or_fileobj=str(config_path),
                        path_in_repo=f"{subfolder}/config.py",
                        repo_id=repo_id,
                        commit_message="Sync DINOv3-Base Caries configuration",
                    )
                report_path = work_dir / "test_benchmark_results.md"
                if report_path.exists():
                    api.upload_file(
                        path_or_fileobj=str(report_path),
                        path_in_repo=f"{subfolder}/test_benchmark_results.md",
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

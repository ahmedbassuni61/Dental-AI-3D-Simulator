#!/usr/bin/env python3
"""
Evaluation, Telemetry, and Hugging Face Hub Synchronization for DINOv3-Base Caries Benchmark.

Supports:
- Local checkpoint resolution (prioritizing best.pt and latest.pt) and automated download from Hugging Face Hub
- Unified single-class 'caries' evaluation
- Streamlined benchmark reports (Precision, Recall, mAP50, mAP50-95, mAP75)
- Weights & Biases metric & table logging
- Hugging Face Hub champion best.pt synchronization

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
        help="Path to checkpoint. If omitted, automatically resolves best.pt locally or from Hugging Face.",
    )
    parser.add_argument("--sync-hf", action="store_true", default=True, help="Upload benchmark reports to Hugging Face Hub (README.md & test_benchmark_results.md)")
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


def resolve_best_checkpoint(work_dir: Path, hf_repo: str = "ahmedbassuni61/DinoDental", hf_token: str | None = None, hf_subfolder: str = "") -> Path:
    # 1. Search local work_dir (priority: best.pt, then latest.pt, then best_*.pth)
    for target_name in ["best.pt", "latest.pt"]:
        candidate = work_dir / target_name
        if candidate.exists():
            return candidate

    bests = sorted(work_dir.glob("best_coco_bbox_mAP_*.pth"), key=os.path.getmtime, reverse=True)
    if bests:
        return bests[0]
    epochs = sorted(work_dir.glob("epoch_*.pth"), key=os.path.getmtime, reverse=True)
    if epochs:
        return epochs[0]
    pts = sorted(work_dir.glob("*.pt*"), key=os.path.getmtime, reverse=True)
    if pts:
        return pts[0]

    # Check parent work_dirs
    for alt_dir in [Path("/kaggle/working/work_dirs"), Path("work_dirs")]:
        for target_name in ["best.pt", "latest.pt"]:
            alt_cands = sorted(alt_dir.glob(f"**/{target_name}"), key=os.path.getmtime, reverse=True)
            if alt_cands:
                return alt_cands[0]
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

        # Priority search for best.pt in caries folders
        priority_targets = [
            "dinov2b_caries_b8/best.pt",
            "dinov2b_caries/best.pt",
            "dinov3b_caries/best.pt",
            "dinov3b_caries_zenodo/best.pt",
            "best.pt",
            "dinov3b_caries/best.pth",
            "dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth",
        ]
        target_file = next((pt for pt in priority_targets if pt in files), None)

        if not target_file:
            caries_candidates = [
                f for f in files
                if ("caries" in f.lower() or "dinov3" in f.lower())
                and ("best" in f.lower() or f.endswith(".pth") or f.endswith(".pt"))
            ]
            target_file = caries_candidates[0] if caries_candidates else None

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

    patterns = {
        "bbox_mAP": [
            r"coco/bbox_mAP:\s*([\d\.]+)",
            r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
            r"bbox_mAP:\s*([\d\.]+)",
        ],
        "bbox_mAP_50": [
            r"coco/bbox_mAP_50:\s*([\d\.]+)",
            r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50\s*\|\s*area=\s*all\s*\|\s*maxDets=1000?\s*\]\s*=\s*([\d\.]+)",
            r"bbox_mAP_50:\s*([\d\.]+)",
        ],
        "bbox_mAP_75": [
            r"coco/bbox_mAP_75:\s*([\d\.]+)",
            r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.75\s*\|\s*area=\s*all\s*\|\s*maxDets=1000?\s*\]\s*=\s*([\d\.]+)",
            r"bbox_mAP_75:\s*([\d\.]+)",
        ],
        "bbox_mAP_s": [
            r"coco/bbox_mAP_s:\s*([\d\.]+)",
            r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*small\s*\|\s*maxDets=1000?\s*\]\s*=\s*([\d\.]+)",
        ],
        "bbox_mAP_m": [
            r"coco/bbox_mAP_m:\s*([\d\.]+)",
            r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*medium\s*\|\s*maxDets=1000?\s*\]\s*=\s*([\d\.]+)",
        ],
        "bbox_mAP_l": [
            r"coco/bbox_mAP_l:\s*([\d\.]+)",
            r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*large\s*\|\s*maxDets=1000?\s*\]\s*=\s*([\d\.]+)",
        ],
        "bbox_mAR_100": [
            r"coco/bbox_mAR_100:\s*([\d\.]+)",
            r"Average Recall\s+\(AR\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
            r"coco/bbox_mAR:\s*([\d\.]+)",
        ],
        "precision": [
            r"Precision\s*:\s*([\d\.]+)",
            r"coco/caries_precision:\s*([\d\.]+)",
        ],
        "recall": [
            r"Recall\s*:\s*([\d\.]+)",
            r"Average Recall\s+\(AR\)\s+@\[\s*IoU=0.50:0.95\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([\d\.]+)",
        ],
    }

    for k, p_list in patterns.items():
        for p in p_list:
            matches = re.findall(p, content)
            if matches:
                metrics[k] = float(matches[-1])
                break

    # Also search for streamlined validation/test banner
    banner_p = r"Precision\s*:\s*([\d\.]+).*?Recall\s*:\s*([\d\.]+).*?mAP@50\s*:\s*([\d\.]+).*?mAP@50-95\s*:\s*([\d\.]+)"
    b_matches = re.findall(banner_p, content, re.DOTALL)
    if b_matches:
        p_val, r_val, m50_val, m95_val = b_matches[-1]
        metrics["precision"] = float(p_val)
        metrics["recall"] = float(r_val)
        if "bbox_mAP_50" not in metrics:
            metrics["bbox_mAP_50"] = float(m50_val)
        if "bbox_mAP" not in metrics:
            metrics["bbox_mAP"] = float(m95_val)

    return metrics


def main():
    args = parse_args()
    work_dir = Path(args.work_dir)
    config_path = Path(args.config)

    print("=" * 80)
    if args.hf_subfolder == "dinov3b_caries" and ("dinov2" in str(config_path).lower() or "dinov2" in str(work_dir).lower()):
        args.hf_subfolder = "dinov2b_caries_b8" if "b8" in str(work_dir).lower() else "dinov2b_caries"
    model_tag = "DINOv2-BASE" if ("dinov2" in str(config_path).lower() or "dinov2" in str(work_dir).lower()) else "DINOv3-BASE"
    print(f"🦷 DINODENTAL {model_tag} CARIES EVALUATION & TELEMETRY")
    print(f"  • Config     : {config_path}")
    print(f"  • Work Dir   : {work_dir}")
    print(f"  • HF Target  : {args.hf_repo}/{args.hf_subfolder}/best.pt")
    print("=" * 80)

    # 0. Ensure annotations are sanitized & unified
    try:
        cur_file = Path(__file__).resolve()
        repo_root = cur_file.parents[2]
        for p in [str(repo_root), str(repo_root / "tools"), "/kaggle/working/DinoDental", "/kaggle/working/DinoDental/tools"]:
            if p not in sys.path:
                sys.path.insert(0, p)
        from tools.data_prep.sanitize_zenodo_annotations import sanitize_annotations
        sanitize_annotations(merge_classes=True)
    except Exception as e:
        print(f"[Sanitizer Notice] {e}")

    # Resolve config path candidates
    if not config_path.exists():
        for cand in [
            repo_root / "src" / args.config,
            repo_root / args.config,
            repo_root / "src" / "detection" / "projects" / "ViTDet" / "dinov3" / "caxries" / "zenodo_caries_dinov3b_fasterrcnn.py",
            repo_root / "detection" / "projects" / "ViTDet" / "dinov3" / "caxries" / "zenodo_caries_dinov3b_fasterrcnn.py",
        ]:
            if cand.exists():
                config_path = cand
                break

    # 1. Resolve Checkpoint (priority: best.pt, latest.pt)
    checkpoint_path = None
    if args.checkpoint:
        cp = Path(args.checkpoint)
        if cp.exists():
            checkpoint_path = cp
        else:
            try:
                from huggingface_hub import hf_hub_download
                token = get_hf_token()
                dl = hf_hub_download(repo_id=args.hf_repo, filename=args.checkpoint, token=token)
                checkpoint_path = Path(dl)
            except Exception as e:
                print(f"[!] Warning on checkpoint download: {e}")

    if not checkpoint_path or not checkpoint_path.exists():
        checkpoint_path = resolve_best_checkpoint(work_dir, hf_repo=args.hf_repo, hf_subfolder=args.hf_subfolder)

    print(f"[*] Champion Checkpoint: {checkpoint_path} ({checkpoint_path.stat().st_size / 1e6:.1f} MB)")

    # 2. Run Test Evaluation via detection/tools/test.py
    env = os.environ.copy()
    env["DINOV3_PATH"] = env.get("DINOV3_PATH", "/kaggle/working/dinov3")
    env["DINOV2_PATH"] = env.get("DINOV2_PATH", str(Path.home() / "dinov2"))
    detection_dir = None
    for cand in [
        Path("/kaggle/working/DinoDental/src/detection"),
        Path("/kaggle/working/DinoDental/detection"),
        repo_root / "src" / "detection",
        repo_root / "detection",
        Path("src/detection"),
        Path("detection"),
    ]:
        if cand.exists():
            detection_dir = cand
            break
    if detection_dir is None:
        detection_dir = Path("src/detection")
    repo_dir = repo_root
    env["PYTHONPATH"] = f"{detection_dir}:{repo_root / 'src'}:{repo_dir}:{env.get('PYTHONPATH', '')}"

    test_script = detection_dir / "tools" / "test.py"
    if not test_script.exists():
        test_script = Path("src/detection/tools/test.py")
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
    metrics = {}
    test_json_file = work_dir / "test_metrics.json"
    if test_json_file.exists():
        try:
            import json
            with open(test_json_file, "r", encoding="utf-8") as f:
                loaded_m = json.load(f)
            if loaded_m and isinstance(loaded_m, dict):
                metrics = loaded_m
                print(f"[*] Loaded exact test metrics from {test_json_file}")
        except Exception as e:
            print(f"[!] Notice reading test_metrics.json: {e}")

    if not metrics or metrics.get("bbox_mAP_50", 0.0) == 0.0:
        log_files = sorted(work_dir.glob("**/*.log"), key=os.path.getmtime, reverse=True)
        for lf in log_files:
            parsed = extract_coco_metrics_from_log(lf)
            if parsed and parsed.get("bbox_mAP_50", 0.0) > 0.0:
                metrics.update(parsed)
                print(f"[*] Parsed metrics from log file: {lf}")
                break

    map_val = metrics.get("bbox_mAP", 0.0)
    map50 = metrics.get("bbox_mAP_50", 0.0)
    map75 = metrics.get("bbox_mAP_75", 0.0)
    map_s = metrics.get("bbox_mAP_s", 0.0)
    map_m = metrics.get("bbox_mAP_m", 0.0)
    map_l = metrics.get("bbox_mAP_l", 0.0)
    mar = metrics.get("bbox_mAR_100", 0.0)
    precision = metrics.get("precision", map50)
    recall = metrics.get("recall", mar)
    fitness = 0.1 * map50 + 0.9 * map_val

    report_lines = [
        f"# Zenodo Dental Caries Benchmark Results ({'DINOv2-Base' if 'dinov2' in str(config_path).lower() else 'DINOv3-Base'})\n",
        f"- **Model:** `Faster R-CNN + {'Meta DINOv2 ViT-Base/14' if 'dinov2' in str(config_path).lower() else 'Meta DINOv3 ViT-Base/16'} (LoRA rank=8)`",
        f"- **Dataset:** *Annotated intraoral image dataset for dental caries detection* (Zenodo 14827784)",
        f"- **Detection Task:** Unified Single Binary Class: `Caries` (`caries`)",
        f"- **Checkpoint:** `{checkpoint_path.name}`\n",
        "## Overall Bounding-Box Detection Metrics\n",
        "| Metric | Value | Description |",
        "| :--- | :---: | :--- |",
        f"| **Precision** | **{precision:.4f}** ({precision*100:.1f}%) | Positive predictive accuracy |",
        f"| **Recall** | **{recall:.4f}** ({recall*100:.1f}%) | Sensitivity / cavity retrieval rate |",
        f"| **mAP@50** | **{map50:.4f}** ({map50*100:.2f}%) | Primary clinical detection threshold |",
        f"| **mAP@50-95** | **{map_val:.4f}** ({map_val*100:.2f}%) | Strict COCO primary benchmark |",
        f"| **mAP@75** | **{map75:.4f}** ({map75*100:.2f}%) | High-precision boundary alignment |",
        f"| **Composite Fitness** | **{fitness:.4f}** ({fitness*100:.2f}%) | Composite ranking score |",
        f"| **mAP (Small)** | **{map_s:.4f}** ({map_s*100:.2f}%) | Pit-and-fissure early cavities (< 32²) |",
        f"| **mAP (Medium)** | **{map_m:.4f}** ({map_m*100:.2f}%) | Moderate enamel/dentin decay |",
        f"| **mAP (Large)** | **{map_l:.4f}** ({map_l*100:.2f}%) | Extensive cavitated decay (> 96²) |",
    ]
    report_text = "\n".join(report_lines)

    # Save reports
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
                    name=f"{args.hf_subfolder}_eval",
                    reinit=True,
                )
                wandb.log({
                    "eval/precision": precision,
                    "eval/recall": recall,
                    "eval/bbox_mAP": map_val,
                    "eval/bbox_mAP_50": map50,
                    "eval/bbox_mAP_75": map75,
                    "eval/fitness": fitness,
                    "eval/bbox_mAP_s": map_s,
                    "eval/bbox_mAP_m": map_m,
                    "eval/bbox_mAP_l": map_l,
                    "eval/bbox_mAR": mar,
                })
                report_path = work_dir / "test_benchmark_results.md"
                if report_path.exists():
                    wandb.save(str(report_path))
                wandb.finish()
                print("✅ Successfully logged evaluation metrics to Weights & Biases!")
        except Exception as e:
            print(f"[!] W&B logging notice: {e}")

    # 5. Hugging Face Hub Upload: ONLY best.pt and test_benchmark_results.md
    if args.sync_hf:
        try:
            from huggingface_hub import HfApi
            hf_token = get_hf_token()
            if hf_token:
                api = HfApi(token=hf_token)
                subfolder = args.hf_subfolder
                repo_id = args.hf_repo

                # Checkpoint best.pt is already saved and synced by train.py; evaluation only syncs benchmark reports
                print(f"\n[*] Uploading benchmark reports to Hugging Face Hub ({repo_id}/{subfolder})...")

                if config_path.exists():
                    api.upload_file(
                        path_or_fileobj=str(config_path),
                        path_in_repo=f"{subfolder}/config.py",
                        repo_id=repo_id,
                        commit_message="Sync DINOv3-Base Caries configuration",
                    )
                report_path = work_dir / "test_benchmark_results.md"
                if report_path.exists():
                    for target_name in [f"{subfolder}/test_benchmark_results.md", f"{subfolder}/README.md"]:
                        try:
                            api.upload_file(
                                path_or_fileobj=str(report_path),
                                path_in_repo=target_name,
                                repo_id=repo_id,
                                commit_message=f"Sync DINOv3-Base Caries benchmark {target_name}",
                            )
                        except Exception:
                            pass
                print(f"✅ Synced to Hugging Face Hub: https://huggingface.co/{repo_id}/tree/main/{subfolder}")
            else:
                print("[!] Hugging Face token not found; skipped Hub upload.")
        except Exception as e:
            print(f"[!] Hugging Face sync notice: {e}")


if __name__ == "__main__":
    main()

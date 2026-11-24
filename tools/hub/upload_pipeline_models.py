#!/usr/bin/env python3
"""Upload DinoDental pipeline models to Hugging Face Hub (ahmedbassuni61/DinoDental).

Organizes weights into clean model-centric subfolders on Hugging Face:
  - yolo/best.pt (YOLO26m-MoLoRA 32-Class Champion, 94.62% DSC)
  - yolo/front_template_32class.pt (Baseline view model)
  - yolo/config.yaml (Unified 32-class configuration)
  - sam/mobile_sam.pt (MobileSAM instance segmenter)
  - sam/postprocessing.yaml (Postprocessing morphology & deduplication config)
  - caries/best.pt (Meta DINOv3 Caries detector)
  - teethsam_3d/teethsam.pth (3D TeethSAM PEGNet + SAM2 checkpoint, if present)
  - view_classifier/view.pt (Legacy EfficientNet-B3 3-view classifier, if present)

Usage:
  python tools/hub/upload_pipeline_models.py --dry-run
  python tools/hub/upload_pipeline_models.py --token <HF_TOKEN>
  python tools/hub/upload_pipeline_models.py --models yolo sam
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


def get_repo_root() -> Path:
    """Find repository root containing pyproject.toml or .git."""
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return Path(__file__).resolve().parents[2]


REPO_ROOT = get_repo_root()


def get_hf_token(token_arg: str | None = None) -> str | None:
    """Resolve Hugging Face API token from argument, Kaggle secrets, or env vars."""
    if token_arg:
        return token_arg

    # Try Kaggle Secrets
    try:
        from kaggle_secrets import UserSecretsClient

        user_secrets = UserSecretsClient()
        token = user_secrets.get_secret("Hugging_face")
        if token:
            print("[HF] Retrieved token from Kaggle Secret 'Hugging_face'.")
            return token
    except Exception:
        pass

    # Try Environment Variables
    for env_var in ["HF_TOKEN", "HUGGING_FACE", "HUGGING_FACE_HUB_TOKEN", "Hugging_face"]:
        val = os.environ.get(env_var)
        if val:
            print(f"[HF] Retrieved token from environment variable '{env_var}'.")
            return val

    return None


@dataclass
class ModelArtifact:
    """Descriptor for a pipeline model artifact to upload."""

    category: str
    destination_path: str
    candidate_sources: list[Path]
    description: str
    required_for_pipeline: bool = False

    def resolve_source(self) -> Path | None:
        """Find the first existing source candidate."""
        for cand in self.candidate_sources:
            if cand.exists() and cand.is_file():
                return cand
        return None


def get_pipeline_artifacts(weights_root: Path) -> list[ModelArtifact]:
    """Define canonical artifact mapping for all DinoDental pipeline models."""
    return [
        # --- YOLO26-MoLoRA Detector ---
        ModelArtifact(
            category="yolo",
            destination_path="yolo/best.pt",
            candidate_sources=[
                weights_root / "molora" / "best.pt",
                weights_root / "yolo_molora_32class" / "best.pt",
                Path("/nfs/slurm/alexgp008/DinoDental/weights/molora/best.pt"),
            ],
            description="Official YOLO26m-MoLoRA 32-Class Champion Checkpoint (94.62% DSC)",
            required_for_pipeline=True,
        ),
        ModelArtifact(
            category="yolo",
            destination_path="yolo/front_template_32class.pt",
            candidate_sources=[
                weights_root / "yolo_views" / "front" / "best.pt",
                Path("/nfs/slurm/alexgp008/DinoDental/weights/yolo_views/front/best.pt"),
            ],
            description="Preserved View Baseline & MoE Transplanting Template Checkpoint",
            required_for_pipeline=False,
        ),
        ModelArtifact(
            category="yolo",
            destination_path="yolo/config.yaml",
            candidate_sources=[
                REPO_ROOT / "src" / "models" / "yolo" / "configs" / "yolo_unified_32class.yaml",
                REPO_ROOT / "src" / "yolo" / "configs" / "yolo_unified_32class.yaml",
                REPO_ROOT / "yolo" / "configs" / "yolo_unified_32class.yaml",
                REPO_ROOT / "configs" / "yolo_unified_32class.yaml",
            ],
            description="Unified 32-Class FDI Taxonomy Configuration",
            required_for_pipeline=True,
        ),
        # --- MobileSAM Instance Segmenter ---
        ModelArtifact(
            category="sam",
            destination_path="sam/mobile_sam.pt",
            candidate_sources=[
                weights_root / "sam" / "mobile_sam.pt",
                weights_root / "mobile_sam.pt",
                Path("/nfs/slurm/alexgp008/DinoDental/weights/sam/mobile_sam.pt"),
                Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "mobile_sam.pt",
            ],
            description="MobileSAM Sub-Millimeter Tooth Instance Segmenter (TinyViT)",
            required_for_pipeline=True,
        ),
        ModelArtifact(
            category="sam",
            destination_path="sam/postprocessing.yaml",
            candidate_sources=[
                REPO_ROOT / "src" / "models" / "sam" / "configs" / "postprocessing.yaml",
                REPO_ROOT / "src" / "sam" / "configs" / "postprocessing.yaml",
                REPO_ROOT / "sam" / "configs" / "postprocessing.yaml",
                REPO_ROOT / "configs" / "postprocessing.yaml",
            ],
            description="Clinical Postprocessing Morphology & Parabolic Arch Rules Configuration",
            required_for_pipeline=True,
        ),
        # --- DINOv3 Caries Detector ---
        ModelArtifact(
            category="caries",
            destination_path="caries/best.pt",
            candidate_sources=[
                weights_root / "dinov3_caries" / "best.pt",
                Path("/nfs/slurm/alexgp008/DinoDental/weights/dinov3_caries/best.pt"),
                Path("/nfs/slurm/alexgp008/DinoDental/src/detection/work_dirs/zenodo_caries/best.pt"),
                Path("/nfs/slurm/alexgp008/DinoDental/detection/work_dirs/zenodo_caries/best.pt"),
            ],
            description="Meta DINOv3-Base Faster R-CNN Caries Detector Checkpoint (93.5% mAP@50)",
            required_for_pipeline=True,
        ),
        # --- 3D TeethSAM Subsystem ---
        ModelArtifact(
            category="teethsam_3d",
            destination_path="teethsam_3d/teethsam.pth",
            candidate_sources=[
                weights_root / "teethsam" / "teethsam.pth",
                Path("/nfs/slurm/alexgp008/DinoDental/weights/teethsam/teethsam.pth"),
                Path("/nfs/slurm/alexgp008/DinoDental/src/models/teethsam_3d/teethsam.pth"),
                Path("/nfs/slurm/alexgp008/DinoDental/src/surface3d/teethsam/checkpoints/teethsam.pth"),
                Path("/nfs/slurm/alexgp008/DinoDental/dinodental/surface3d/teethsam/checkpoints/teethsam.pth"),
            ],
            description="AAAI-2026 3DTeethSAM PEGNet + SAM2 Mesh Segmentation Checkpoint",
            required_for_pipeline=False,
        ),
        # --- Legacy View Classifier ---
        ModelArtifact(
            category="view_classifier",
            destination_path="view_classifier/view.pt",
            candidate_sources=[
                weights_root / "view_classifier" / "view.pt",
                Path("/nfs/slurm/alexgp008/DinoDental/weights/view_classifier/view.pt"),
            ],
            description="Legacy EfficientNet-B3 3-View Auto-Routing Classifier Checkpoint",
            required_for_pipeline=False,
        ),
    ]


def run_upload(
    repo_id: str = "ahmedbassuni61/DinoDental",
    token: str | None = None,
    selected_categories: Sequence[str] | None = None,
    weights_dir: str | Path | None = None,
    dry_run: bool = False,
) -> bool:
    """Execute organized model upload to Hugging Face Hub."""
    weights_root = Path(weights_dir).resolve() if weights_dir else REPO_ROOT / "weights"
    artifacts = get_pipeline_artifacts(weights_root)

    if selected_categories and "all" not in selected_categories:
        categories_set = set(selected_categories)
        artifacts = [a for a in artifacts if a.category in categories_set]

    print("\n" + "=" * 78)
    print(f" DinoDental Hugging Face Model Hub Sync -> {repo_id}")
    print("=" * 78)
    print(f"[*] Repository root: {REPO_ROOT}")
    print(f"[*] Weights search root: {weights_root}")
    print(f"[*] Dry run mode: {'ENABLED' if dry_run else 'DISABLED'}")
    print(f"[*] Target artifact count: {len(artifacts)}\n")

    # Audit file availability
    available: list[tuple[ModelArtifact, Path]] = []
    missing: list[ModelArtifact] = []

    for art in artifacts:
        resolved = art.resolve_source()
        if resolved:
            size_mb = resolved.stat().st_size / (1024 * 1024)
            available.append((art, resolved))
            print(f"  [FOUND]     {art.destination_path:<32} ({size_mb:>6.2f} MB) <- {resolved}")
        else:
            missing.append(art)
            status = "CRITICAL" if art.required_for_pipeline else "OPTIONAL"
            print(f"  [NOT FOUND] {art.destination_path:<32} [{status}] <- searched {len(art.candidate_sources)} paths")

    print("\n" + "-" * 78)
    print(f"Summary: {len(available)} available to upload, {len(missing)} not found.")
    print("-" * 78)

    if dry_run:
        print("[*] Dry run complete. No files were uploaded.")
        return True

    if not available:
        print("[!] No artifacts found on disk to upload. Exiting.")
        return False

    auth_token = get_hf_token(token)
    if not auth_token:
        print("\n[Error] Could not find Hugging Face API token.")
        print("Please set the HF_TOKEN environment variable or pass --token <your_token>.")
        return False

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("\n[Error] huggingface_hub is not installed. Please run: pip install huggingface_hub")
        return False

    api = HfApi(token=auth_token)

    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        print(f"\n[+] Verified / created repository: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"[!] Warning verifying repo: {e}")

    uploaded_count = 0
    failed_count = 0

    print("\n[*] Starting uploads to Hugging Face Hub...")
    for art, local_path in available:
        dest = art.destination_path
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"\n[HF] Uploading: {dest} ({size_mb:.2f} MB)...")
        print(f"     Source: {local_path}")
        print(f"     Description: {art.description}")
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=dest,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {dest}: {art.description}",
            )
            print(f"  [+] SUCCESS: https://huggingface.co/{repo_id}/blob/main/{dest}")
            uploaded_count += 1
        except Exception as e:
            print(f"  [!] FAILED: {e}")
            failed_count += 1

    print("\n" + "=" * 78)
    print(f" Upload Complete: {uploaded_count} uploaded, {failed_count} failed.")
    print(f" Model Hub: https://huggingface.co/{repo_id}")
    print("=" * 78 + "\n")

    return failed_count == 0


def main():
    parser = argparse.ArgumentParser(
        description="Upload organized DinoDental pipeline models to Hugging Face Hub",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="ahmedbassuni61/DinoDental",
        help="Hugging Face repository ID",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face API token",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "yolo", "sam", "caries", "teethsam_3d", "view_classifier"],
        help="Model categories to upload",
    )
    parser.add_argument(
        "--weights-dir",
        type=str,
        default=None,
        help="Custom weights root directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate upload and inspect file presence without network transfer",
    )
    args = parser.parse_args()

    success = run_upload(
        repo_id=args.repo_id,
        token=args.token,
        selected_categories=args.models,
        weights_dir=args.weights_dir,
        dry_run=args.dry_run,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
DinoDental: Setup DINOv2 Repository & Pretrained Checkpoints
Clones Meta facebookresearch/dinov2 and downloads official foundation model weights.
"""

import argparse
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

# Official Meta DINOv2 Pretrained Weights URLs
WEIGHT_URLS = {
    'dinov2_vits14': [
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',
    ],
    'dinov2_vitb14': [
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth',
    ],
    'dinov2_vitl14': [
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth',
    ],
    'dinov2_vitg14': [
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth',
    ],
}

FILENAME_MAP = {
    'dinov2_vits14': 'dinov2_vits14_pretrain.pth',
    'dinov2_vitb14': 'dinov2_vitb14_pretrain.pth',
    'dinov2_vitl14': 'dinov2_vitl14_pretrain.pth',
    'dinov2_vitg14': 'dinov2_vitg14_pretrain.pth',
}


def download_file(url: str, target_path: str) -> bool:
    print(f"Downloading {url} -> {target_path}...")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (DinoDental)'})
        with urllib.request.urlopen(req) as resp, open(target_path, 'wb') as out_f:
            total_size = int(resp.headers.get('Content-Length', 0))
            downloaded = 0
            chunk_size = 2 * 1024 * 1024  # 2 MB chunks
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    print(f"\r  -> Progress: {pct:5.1f}% ({downloaded / 1e6:6.1f} / {total_size / 1e6:6.1f} MB)", end="")
        print(f"\n[Success] Pretrained weights downloaded: {target_path}")
        return True
    except Exception as e:
        print(f"\n[Warning] Failed to download {url}: {e}")
        return False


def setup_dinov2_repo(repo_dir: Path):
    if (repo_dir / 'hubconf.py').exists():
        print(f"[DINOv2] Repository already exists at {repo_dir}")
        return

    print(f"[DINOv2] Cloning facebookresearch/dinov2 into {repo_dir}...")
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'git', 'clone', '--depth', '1', 'https://github.com/facebookresearch/dinov2.git', str(repo_dir)
    ], check=True)
    print("[DINOv2] Repository clone complete!")


def main():
    default_repo = "/kaggle/working/dinov2" if os.path.exists("/kaggle/working") else "./dinov2"
    default_ckpts = "/kaggle/working/ckpts" if os.path.exists("/kaggle/working") else "./ckpts"

    parser = argparse.ArgumentParser(description="Setup DINOv2 repo and download foundation weights")
    parser.add_argument('--repo-dir', type=str, default=default_repo,
                        help="Directory where DINOv2 repo should be cloned")
    parser.add_argument('--weights-dir', type=str, default=default_ckpts,
                        help="Directory where pretrained weights should be saved")
    parser.add_argument('--models', nargs='+', default=['dinov2_vitb14'],
                        choices=['dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14'],
                        help="List of model variants to download weights for")
    args = parser.parse_args()

    repo_path = Path(args.repo_dir).resolve()
    weights_path = Path(args.weights_dir).resolve()
    weights_path.mkdir(parents=True, exist_ok=True)

    # 1. Setup repository
    setup_dinov2_repo(repo_path)

    # 2. Download weights
    for model_name in args.models:
        fn = FILENAME_MAP[model_name]
        dest_file = weights_path / fn
        if dest_file.exists() and dest_file.stat().st_size > 1024 * 1024:
            print(f"[Skip] Weight file already exists: {dest_file} ({dest_file.stat().st_size / 1e6:.1f} MB)")
            continue

        success = False
        for url in WEIGHT_URLS.get(model_name, []):
            if download_file(url, str(dest_file)):
                success = True
                break

        if not success:
            print(f"[Notice] Could not download {model_name} from primary mirror. Please place '{fn}' in {weights_path}.")

    print("\n==================================================")
    print("🎉 DINOv2 Setup Complete!")
    print(f"  Repository : {repo_path}")
    print(f"  Checkpoints: {weights_path}")
    print("==================================================")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Utility script to clone the official Meta DINOv3 repository and download
pretrained checkpoints for downstream fine-tuning and benchmarking.
"""

import argparse
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

# Pretrained weight URLs (tested working mirrors)
WEIGHT_URLS = {
    'dinov3_vits16': [
        'https://huggingface.co/REPA-E/iREPA-collections/resolve/main/pretrained_models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    ],
    'dinov3_vitb16': [
        'https://huggingface.co/REPA-E/iREPA-collections/resolve/main/pretrained_models/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
    ],
    'dinov3_vitl16': [
        'https://huggingface.co/REPA-E/iREPA-collections/resolve/main/pretrained_models/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
    ],
}

FILENAME_MAP = {
    'dinov3_vits16': 'dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    'dinov3_vitb16': 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
    'dinov3_vitl16': 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
}


def download_file(url, target_path):
    print(f"Downloading from {url} to {target_path}...")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as resp, open(target_path, 'wb') as out_f:
            total_size = int(resp.headers.get('Content-Length', 0))
            downloaded = 0
            chunk_size = 1024 * 1024  # 1 MB
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    print(f"\r  -> Progress: {pct:.1f}% ({downloaded / 1e6:.1f}/{total_size / 1e6:.1f} MB)", end="")
        print(f"\n[Success] Downloaded: {target_path}")
        return True
    except Exception as e:
        print(f"\n[Warning] Failed to download from {url}: {e}")
        return False


def patch_dinov3_repo(repo_dir: Path):
    clean_code = (
        "# Clean DINOv3 hubconf for DinoDental\n"
        "from dinov3.hub.backbones import (\n"
        "    dinov3_convnext_base,\n"
        "    dinov3_convnext_large,\n"
        "    dinov3_convnext_small,\n"
        "    dinov3_convnext_tiny,\n"
        "    dinov3_vit7b16,\n"
        "    dinov3_vitb16,\n"
        "    dinov3_vith16plus,\n"
        "    dinov3_vitl16,\n"
        "    dinov3_vitl16plus,\n"
        "    dinov3_vits16,\n"
        "    dinov3_vits16plus,\n"
        ")\n\n"
        "dependencies = ['torch', 'numpy']\n"
    )
    hubconf_file = repo_dir / 'hubconf.py'
    if hubconf_file.exists():
        try:
            content = hubconf_file.read_text(encoding='utf-8')
            if '# Clean DINOv3 hubconf for DinoDental' not in content:
                hubconf_file.write_text(clean_code, encoding='utf-8')
                print(f"[Compatibility] Cleaned {hubconf_file} for downstream ViT backbone loading.")
        except Exception as e:
            print(f"[Warning] Could not clean {hubconf_file}: {e}")

    for block_f in [repo_dir / 'dinov3' / 'layers' / 'block.py', repo_dir / 'layers' / 'block.py']:
        if block_f.exists():
            try:
                btext = block_f.read_text(encoding='utf-8')
                if 'torch._dynamo.config.accumulated_cache_size_limit = 1024' in btext and 'try:' not in btext:
                    btext = btext.replace(
                        'torch._dynamo.config.accumulated_cache_size_limit = 1024',
                        'try:\n    torch._dynamo.config.accumulated_cache_size_limit = 1024\nexcept Exception:\n    pass'
                    )
                    block_f.write_text(btext, encoding='utf-8')
                    print(f"[Compatibility] Patched {block_f} for PyTorch < 2.4.")
            except Exception as e:
                print(f"[Warning] Could not patch {block_f}: {e}")


def setup_dinov3_repo(repo_dir: Path):
    if (repo_dir / 'hubconf.py').exists():
        print(f"DINOv3 repository already exists at {repo_dir}")
        patch_dinov3_repo(repo_dir)
        return

    print(f"Cloning official facebookresearch/dinov3 into {repo_dir}...")
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'git', 'clone', 'https://github.com/facebookresearch/dinov3.git', str(repo_dir)
    ], check=True)
    print("Cloning complete!")
    patch_dinov3_repo(repo_dir)




def main():
    default_repo = "/kaggle/working/dinov3" if os.path.exists("/kaggle/working") else "./dinov3"
    default_ckpts = "/kaggle/working/ckpts" if os.path.exists("/kaggle/working") else "./ckpts"

    parser = argparse.ArgumentParser(description="Setup DINOv3 repo and download model weights")
    parser.add_argument('--repo-dir', type=str, default=default_repo,
                        help="Directory where DINOv3 should be cloned")
    parser.add_argument('--weights-dir', type=str, default=default_ckpts,
                        help="Directory where pretrained weights should be saved")
    parser.add_argument('--models', nargs='+', default=['dinov3_vits16', 'dinov3_vitb16'],
                        choices=['dinov3_vits16', 'dinov3_vitb16', 'dinov3_vitl16'],
                        help="List of model variants to download weights for")
    args = parser.parse_args()

    repo_path = Path(args.repo_dir).resolve()
    weights_path = Path(args.weights_dir).resolve()
    weights_path.mkdir(parents=True, exist_ok=True)

    # 1. Setup repository
    setup_dinov3_repo(repo_path)

    # 2. Download weights
    for model_name in args.models:
        fn = FILENAME_MAP[model_name]
        dest_file = weights_path / fn
        if dest_file.exists():
            print(f"Weight file already exists: {dest_file}")
            continue

        success = False
        for url in WEIGHT_URLS.get(model_name, []):
            if download_file(url, str(dest_file)):
                success = True
                break

        if not success:
            print(f"[Notice] Direct download URL failed for {model_name}. Please place '{fn}' in {weights_path}.")

    print("\n[Setup Complete]")
    print(f"DINOV3_PATH={repo_path}")
    print(f"Weights folder={weights_path}")


if __name__ == '__main__':
    main()

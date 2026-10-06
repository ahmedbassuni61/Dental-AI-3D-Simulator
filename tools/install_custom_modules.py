#!/usr/bin/env python3
"""
Install DinoDental's custom backbones, datasets, heads, and losses
directly into the active environment's mmdet and mmpretrain site-packages.

This mirrors the author's local setup (where mmdet and mmpretrain were installed in editable mode).
"""

import os
import shutil
import sys
from pathlib import Path


def install_detection_modules(repo_root: Path):
    try:
        import mmdet
    except ImportError:
        print("[Warning] mmdet is not installed in the current environment.")
        return False

    mmdet_site = Path(mmdet.__file__).resolve().parent
    local_backbones = repo_root / "detection" / "mmdet" / "models" / "backbones"
    target_backbones = mmdet_site / "models" / "backbones"

    if not local_backbones.exists():
        print(f"[Warning] Local backbones dir not found: {local_backbones}")
        return False

    target_backbones.mkdir(parents=True, exist_ok=True)
    count = 0
    for src_file in local_backbones.glob("*.py"):
        if src_file.name == "__init__.py":
            continue
        dest_file = target_backbones / src_file.name
        shutil.copy2(src_file, dest_file)
        count += 1

    print(f"[Success] Copied {count} custom detection backbones into {target_backbones}")
    return True


def install_classification_modules(repo_root: Path):
    try:
        import mmpretrain
    except ImportError:
        print("[Warning] mmpretrain is not installed in the current environment.")
        return False

    mmpretrain_site = Path(mmpretrain.__file__).resolve().parent
    local_mmpretrain = repo_root / "classification" / "mmpretrain"

    if not local_mmpretrain.exists():
        print(f"[Warning] Local mmpretrain dir not found: {local_mmpretrain}")
        return False

    count = 0
    for root, dirs, files in os.walk(local_mmpretrain):
        rel_path = Path(root).relative_to(local_mmpretrain)
        dest_dir = mmpretrain_site / rel_path
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.endswith(".py") and f != "__init__.py":
                src_path = Path(root) / f
                dest_path = dest_dir / f
                shutil.copy2(src_path, dest_path)
                count += 1

    print(f"[Success] Copied {count} custom classification files into {mmpretrain_site}")
    return True


def patch_dinov3_hubconf():
    for d in ['dinov3', '../dinov3', '/kaggle/working/dinov3', os.environ.get('DINOV3_PATH', '')]:
        if not d:
            continue
        hubconf = Path(d) / 'hubconf.py'
        if hubconf.exists():
            try:
                content = hubconf.read_text(encoding='utf-8')
                lines = content.splitlines()
                new_lines = []
                changed = False
                for l in lines:
                    if any(l.strip().startswith(p) for p in [
                        'from dinov3.hub.classifiers',
                        'from dinov3.hub.depthers',
                        'from dinov3.hub.detectors',
                        'from dinov3.hub.dinotxt',
                        'from dinov3.hub.segmentors',
                    ]) and not l.strip().startswith('#'):
                        new_lines.extend(['try:', f'    {l}', 'except Exception:', '    pass'])
                        changed = True
                    else:
                        new_lines.append(l)
                if changed:
                    hubconf.write_text('\n'.join(new_lines), encoding='utf-8')
                    print(f"[Success] Patched DINOv3 hubconf at {hubconf}")
            except Exception as e:
                print(f"[Warning] Could not patch {hubconf}: {e}")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    print(f"=== Installing DinoDental custom modules from {repo_root} ===")
    install_detection_modules(repo_root)
    install_classification_modules(repo_root)
    patch_dinov3_hubconf()
    print("=== Done ===")


if __name__ == "__main__":
    main()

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

    # Also install custom losses if present
    local_losses = repo_root / "detection" / "mmdet" / "models" / "losses"
    target_losses = mmdet_site / "models" / "losses"
    if local_losses.exists():
        target_losses.mkdir(parents=True, exist_ok=True)
        loss_count = 0
        for src_file in local_losses.glob("*.py"):
            if src_file.name == "__init__.py":
                continue
        print(f"[Success] Copied {loss_count} custom detection losses into {target_losses}")

    # Also install custom dense_heads if present
    local_dense_heads = repo_root / "detection" / "mmdet" / "models" / "dense_heads"
    target_dense_heads = mmdet_site / "models" / "dense_heads"
    if local_dense_heads.exists():
        target_dense_heads.mkdir(parents=True, exist_ok=True)
        head_count = 0
        for src_file in local_dense_heads.glob("*.py"):
            if src_file.name == "__init__.py":
                continue
            dest_file = target_dense_heads / src_file.name
            shutil.copy2(src_file, dest_file)
            head_count += 1
        print(f"[Success] Copied {head_count} custom detection dense heads into {target_dense_heads}")

        # Ensure UETrackCenterHead is auto-exported in mmdet.models.dense_heads
        dense_head_init = target_dense_heads / "__init__.py"
        if dense_head_init.exists():
            init_text = dense_head_init.read_text(encoding="utf-8")
            if "UETrackCenterHead" not in init_text:
                init_text += "\ntry:\n    from .uetrack_center_head import UETrackCenterHead\nexcept Exception:\n    pass\n"
                dense_head_init.write_text(init_text, encoding="utf-8")
                print(f"[Success] Exported UETrackCenterHead in {dense_head_init}")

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
    for d in ['dinov3', '../dinov3', '/kaggle/working/dinov3', os.environ.get('DINOV3_PATH', '')]:
        if not d:
            continue
        base = Path(d)
        hubconf = base / 'hubconf.py'
        if hubconf.exists():
            try:
                content = hubconf.read_text(encoding='utf-8')
                if '# Clean DINOv3 hubconf for DinoDental' not in content:
                    hubconf.write_text(clean_code, encoding='utf-8')
                    print(f"[Success] Cleaned DINOv3 hubconf at {hubconf}")
            except Exception as e:
                print(f"[Warning] Could not clean {hubconf}: {e}")
        for block_f in [base / 'dinov3' / 'layers' / 'block.py', base / 'layers' / 'block.py']:
            if block_f.exists():
                try:
                    btext = block_f.read_text(encoding='utf-8')
                    if 'torch._dynamo.config.accumulated_cache_size_limit = 1024' in btext and 'try:' not in btext:
                        btext = btext.replace(
                            'torch._dynamo.config.accumulated_cache_size_limit = 1024',
                            'try:\n    torch._dynamo.config.accumulated_cache_size_limit = 1024\nexcept Exception:\n    pass'
                        )
                        block_f.write_text(btext, encoding='utf-8')
                        print(f"[Success] Patched DINOv3 {block_f} for PyTorch < 2.4")
                except Exception as e:
                    print(f"[Warning] Could not patch {block_f}: {e}")




def patch_mmcv_nms():
    try:
        import mmcv
        mmcv_nms_file = Path(mmcv.__file__).resolve().parent / "ops" / "nms.py"
        if mmcv_nms_file.exists():
            text = mmcv_nms_file.read_text(encoding="utf-8")
            target = "scores_after_nms[mask[keep]] = dets[:, -1]"
            replacement = "scores_after_nms[mask[keep]] = dets[:, -1].to(scores_after_nms.dtype)"
            if target in text and ".to(scores_after_nms.dtype)" not in text:
                text = text.replace(target, replacement)
                mmcv_nms_file.write_text(text, encoding="utf-8")
                print(f"[Success] Patched {mmcv_nms_file} for AMP Half/Float compatibility")
    except Exception as e:
        print(f"[Warning] Could not patch mmcv nms: {e}")


def link_kaggle_secrets():
    """Ensure kaggle_secrets is importable inside custom conda environment."""
    try:
        import kaggle_secrets
        return
    except ImportError:
        pass

    for p in [
        "/opt/conda/lib/python3.10/site-packages/kaggle_secrets",
        "/opt/conda/lib/python3.11/site-packages/kaggle_secrets"
    ]:
        src = Path(p)
        if src.exists() and src.is_dir():
            try:
                import site
                target_dirs = site.getsitepackages()
                if target_dirs:
                    dest = Path(target_dirs[0]) / "kaggle_secrets"
                    if not dest.exists():
                        shutil.copytree(src, dest)
                        print(f"[Success] Copied kaggle_secrets into {dest}")
                        return
            except Exception as e:
                print(f"[Warning] Could not copy kaggle_secrets: {e}")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    print(f"=== Installing DinoDental custom modules from {repo_root} ===")
    install_detection_modules(repo_root)
    install_classification_modules(repo_root)
    patch_dinov3_hubconf()
    patch_mmcv_nms()
    link_kaggle_secrets()
    print("=== Done ===")


if __name__ == "__main__":
    main()

from pathlib import Path

def patch_file(p):
    path = Path(p)
    text = path.read_text(encoding="utf-8")
    
    # 1. OptimWrapper without Amp
    old_amp = """optim_wrapper = dict(
    type='AmpOptimWrapper',       # Automatic Mixed Precision (FP16) cuts VRAM by ~45%
    loss_scale='dynamic',
    accumulative_counts=2,"""
    new_opt = """optim_wrapper = dict(
    type='OptimWrapper',
    accumulative_counts=2,"""
    text = text.replace(old_amp, new_opt)

    old_amp_2 = """optim_wrapper = dict(
    type='AmpOptimWrapper',
    loss_scale='dynamic',
    accumulative_counts=2,"""
    text = text.replace(old_amp_2, new_opt)

    # 2. score_thr in test_cfg
    text = text.replace("score_thr=0.05,", "score_thr=0.01,")

    # 3. filter_empty_gt
    text = text.replace("filter_cfg=dict(filter_empty_gt=True, min_size=16),", "filter_cfg=dict(filter_empty_gt=False),")

    path.write_text(text, encoding="utf-8")
    print(f"Patched {path}")

patch_file("detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py")

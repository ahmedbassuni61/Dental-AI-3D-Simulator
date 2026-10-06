import os

_base_ = ['./alphadent_kaggle_vits_lora.py']

pretrained_ckpt = os.environ.get(
    'DINOV3_VITB_CKPT',
    '/kaggle/working/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
)
work_dir = os.environ.get('WORK_DIR', '/kaggle/working/work_dirs/alphadent_vitb_lora')

model = dict(
    backbone=dict(
        model_name='dinov3_vitb16',
        pretrained=pretrained_ckpt,
    ),
    neck=dict(
        in_channels=[768, 768, 768, 768],
    ),
)

# Batch size 2 on ViT-Base for VRAM safety on Kaggle T4/P100 (16GB)
train_dataloader = dict(
    batch_size=2,
    num_workers=2,
)

val_dataloader = dict(
    batch_size=2,
    num_workers=2,
)

test_dataloader = val_dataloader

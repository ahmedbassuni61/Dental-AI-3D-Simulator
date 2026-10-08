_base_ = ['./alphadent_kaggle_vits_lora_4cls.py']

pretrained_ckpt = '/kaggle/working/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
work_dir = '/kaggle/working/work_dirs/alphadent_det_vitb_lora_4cls'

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

_base_ = ['./alphadent_kaggle_vitb_lora_4cls.py']

pretrained_ckpt = '/kaggle/working/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
work_dir = '/kaggle/working/work_dirs/alphadent_cls_vits_lora_4cls'

model = dict(
    backbone=dict(
        model_name='dinov3_vits16',
        pretrained=pretrained_ckpt,
    ),
    head=dict(
        in_channels=384,  # vits16 embed_dim = 384
    ),
)

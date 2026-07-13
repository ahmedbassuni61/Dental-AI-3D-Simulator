_base_ = ['./MaskRCNN-true-dinov3vitb_1xLR_trueLora.py']

model = dict(
    backbone=dict(
        lora=dict(
            r=4,
            alpha=8,
        ),
    ),
)

work_dir = "/data/tangkun/project/dinov3/mmdetection/work_dirs/lora/kouQianNineClassvitb16_lora_r4_frozen_800"

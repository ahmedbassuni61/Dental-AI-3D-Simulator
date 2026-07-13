'''
Author: kun1166b 10347743+kun1166b@user.noreply.gitee.com
Date: 2025-12-27 19:50:34
LastEditors: kun1166b 10347743+kun1166b@user.noreply.gitee.com
LastEditTime: 2025-12-28
FilePath: mmsegmentation/projects/dinov3/Impacted_backbones/impacted_upernet_twins_pcpvt_base.py
'''

_base_ = ['../Impacted/dinov3_Impacted_finetune.py']

# =========================
# Basic
# =========================
num_classes = 2

# 你要求：下面尺度不能变
img_scale = (1024, 1024)
crop_size = (512, 512)

# pad 相关统一在 data_preprocessor 处理，避免 Pad(transform) 参数不兼容
pad_val = 0
seg_pad_val = 255

# Twins 官方 PCPVT-Base (classification pretrain)
# PCPVT-Base / Twins-PCPVT-B 权重（ImageNet 分类预训练）
# 如果你无法直连 Google Drive：请下载到本地后改成本地路径
num_classes = 2
pcpvt_ckpt = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/twins/pcpvt_small_20220308-e638c41c.pth'  # optional: set to PCPVT-S checkpoint
norm_cfg = dict(type='SyncBN', requires_grad=True)
backbone_norm_cfg = dict(type='LN')

model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=32,
),
    backbone=dict(
        _delete_=True,
        type='PCPVT',
        init_cfg=dict(type='Pretrained', checkpoint=pcpvt_ckpt) if pcpvt_ckpt else None,
        in_channels=3,
        embed_dims=[64, 128, 320, 512],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[4, 2, 2, 2],
        strides=[4, 2, 2, 2],
        mlp_ratios=[8, 8, 4, 4],
        out_indices=(0, 1, 2, 3),
        qkv_bias=True,
        norm_cfg=backbone_norm_cfg,
        depths=[3, 4, 6, 3],
        sr_ratios=[8, 4, 2, 1],
        norm_after_stage=False,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.2,
    ),
    neck=None,
    decode_head=dict(
        _delete_=True,
        type='UPerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=256,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),
    auxiliary_head=dict(
        _delete_=True,
        type='FCNHead',
        in_channels=320,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4),
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# =========================
# Optim
# =========================
optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
            'norm': dict(decay_mult=0.0),
            'bias': dict(decay_mult=0.0),
        }
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

# =========================
# Work dir
# =========================
work_dir = '/data/tangkun/project/mmsegmentation/work_dirs/dinov3_Impacted_backbones/upernet_twins_pcpvt_small'


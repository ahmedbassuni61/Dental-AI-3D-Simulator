# =========================================================
# Base
# =========================================================
_base_ = [
    'mmseg::_base_/default_runtime.py',
    'mmseg::_base_/schedules/schedule_20k.py',
]

# =========================================================
# DINOv2 settings
# =========================================================
repo_dir = '/NAS/tangkun/dinoOfficial/dinov2/dinov2/'   # dinov2 本地 repo（torch.hub local）
pretrained_path = '/NAS/tangkun/dinoOfficial/dinov2/dinov2_vitb14_pretrain.pth'
# 你也可以换成：
# pretrained_path = '/NAS/tangkun/dinoOfficial/dinov2/dinov2_vits14_pretrain.pth'
# pretrained_path = '/NAS/tangkun/dinoOfficial/dinov2/dinov2_vitl14_pretrain.pth'

data_root = '/data/tangkun/pXray/Multi-center Dataset for 3/segmentation/Periodontitis'

# =========================================================
# 数据集设定：二分类语义分割（背景 / Impacted_teeth）
# =========================================================
dataset_type = 'DentalPeriodontitisDataset'   # ⭐ 用 SegDataset，而不是 CustomDataset
metainfo = dict(
    classes=('background', 'Periodontitis'),
    palette=[(0, 0, 0), (255, 255, 255)]
)

# =========================================================
# Dataset: 2-class semantic segmentation
# =========================================================

img_scale = (1022, 1022)
crop_size = (518, 518)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        type='RandomResize',
        scale=img_scale,
        ratio_range=(0.5, 2.0),
        keep_ratio=True
    ),
    dict(
        type='RandomCrop',
        crop_size=crop_size,
        cat_max_ratio=0.75
    ),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations'),
    # ✅ 关键：验证/测试也必须保证 14 倍数
    dict(type='Pad', size_divisor=14, pad_val=dict(img=0, seg=255)),
    dict(type='PackSegInputs'),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(
            img_path='img_dir/train',
            seg_map_path='ann_dir/train'
        ),
        pipeline=train_pipeline,
        reduce_zero_label=False,
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(
            img_path='img_dir/val',
            seg_map_path='ann_dir/val'
        ),
        pipeline=test_pipeline,
        reduce_zero_label=False,
    )
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU', 'mDice', 'mFscore'],
    prefix='val'
)
test_evaluator = val_evaluator

# =========================================================
# Data preprocessor
# =========================================================
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=14,
)



# =========================================================
# Model: DINOv2STAs + FPN + UPerHead
# =========================================================
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,

    backbone=dict(
        type='DINOv2STAs',
        repo_or_dir=repo_dir,
        model_name='dinov2_vitb14',         # <- 可换 vits14/vitl14
        patch_size=14,                      # dinov2 默认 p14
        out_indices=(3, 6, 9, 11),          # 取 4 个中间层（你也可以改）
        out_channels=256,
        frozen=False,
        fp16=False,
        hub_pretrained=False,               # 不走 hub 预训练（避免下载），用 init_cfg 加载本地 ckpt
        pretrained=None,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained_path),
    ),

    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],
        out_channels=256,
        num_outs=4,
    ),

    decode_head=dict(
        type='UPerHead',
        in_channels=[256, 256, 256, 256],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=128,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        ignore_index=255,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0
        ),
    ),

    auxiliary_head=dict(
        type='FCNHead',
        in_channels=256,
        in_index=3,
        channels=128,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        ignore_index=255,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4
        ),
    ),

    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# =========================================================
# Optimizer & LR schedule
# =========================================================
optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
            'norm': dict(decay_mult=0.0),
            'bias': dict(decay_mult=0.0),
            'absolute_pos_embed': dict(decay_mult=0.0),
            'relative_position_bias_table': dict(decay_mult=0.0),
        }
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-6,
        power=0.9,
        begin=0,
        end=20000,
        by_epoch=False
    )
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=2000,
        save_best='val/mDice',
        rule='greater',
        max_keep_ckpts=1
    )
)

# =========================================================
# Train loop
# =========================================================
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=2000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

work_dir = '/data/tangkun/project/mmsegmentation/work_dirs/dinov3_Periodontitis_backbones/dinov2_vitb14_finetune_1022'

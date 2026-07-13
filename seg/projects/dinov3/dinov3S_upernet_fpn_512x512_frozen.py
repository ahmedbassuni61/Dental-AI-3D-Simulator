# ----------------------
# 完整修复代码：移除 torch.tensor 避免报错，改用 FocalLoss
# ----------------------

# ==================================================================
# 1. Default Runtime
# ==================================================================
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(by_epoch=True, window_size=10, type='LogProcessor')
log_level = 'INFO'
load_from = None
resume = False

# ==================================================================
# 2. Paths & dataset
# ==================================================================
repo_dir = '/data/tangkun/project/dinov3/'
pretrained_path = '/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
data_root = '/data/tangkun/PXray1/pXray/seg_mmseg/Dental_caries/'

dataset_type = 'BaseSegDataset'
img_suffix = '.png'
seg_map_suffix = '.png'

# ======================
# ✅ Binary segmentation
# ======================
num_classes = 1
metainfo = dict(
    classes=('Dental_caries',),
    palette=[(255, 0, 0)]
)

# ----------------------
# Pipelines
# ----------------------
crop_size = (512, 512)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    
    # ✅ 保持大尺度输入，避免病灶丢失
    dict(type='RandomResize', scale=(2048, 1024), ratio_range=(0.8, 1.2), keep_ratio=True),

    # ✅ 强制采样包含前景的区域
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),

    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'), 
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

# ----------------------
# Model
# ----------------------
model = dict(
    type='EncoderDecoder',
    pretrained=None,
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        size_divisor=1,
        pad_val=0,
        seg_pad_val=0,
    ),
    backbone=dict(
        type='DINOv3STAs',
        repo_or_dir=repo_dir,
        model_name='dinov3_vits16',
        pretrained=None,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained_path),
        out_indices=(3, 6, 9, 11),
        out_channels=256,
        
        # ✅ 保持冻结
        frozen=True, 
        fp16=False,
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
        channels=256,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,

        # ⭐【关键修复】使用 FocalLoss 替代带 pos_weight 的 CE Loss
        # FocalLoss 自动处理样本不平衡，且不需要 torch.tensor，不会报错
        loss_decode=[
            dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5, loss_weight=1.0),
            dict(type='DiceLoss', use_sigmoid=True, loss_weight=3.0),
        ],
    ),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=256,
        in_index=3,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=[
            dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5, loss_weight=1.0),
            dict(type='DiceLoss', use_sigmoid=True, loss_weight=3.0),
        ],
    ),

    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(341, 341)),
)

# ----------------------
# Data loaders
# ----------------------
train_dataloader = dict(
    batch_size=16,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        reduce_zero_label=False,
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        data_prefix=dict(img_path='img_dir/train', seg_map_path='ann_dir/train'),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        reduce_zero_label=False,
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        pipeline=test_pipeline,
    ),
)
test_dataloader = val_dataloader

# ----------------------
# Evaluators
# ----------------------
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mDice'])
test_evaluator = val_evaluator

# ----------------------
# Optimization / schedule
# ----------------------
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=3e-4, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.0),
            'norm': dict(decay_mult=0.0),
        }
    ),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=True, begin=0, end=2),
    dict(type='CosineAnnealingLR', eta_min=1e-5, by_epoch=True, begin=2, end=60),
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=True,
        interval=1,
        max_keep_ckpts=3,
        save_best='mDice',
        rule='greater'
    ),
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=60, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

work_dir = "/data/tangkun/project/mmsegmentation/work_dirs/seg_Mutil_center_3class/dinov3_vits/vits_frozen_focal_loss"
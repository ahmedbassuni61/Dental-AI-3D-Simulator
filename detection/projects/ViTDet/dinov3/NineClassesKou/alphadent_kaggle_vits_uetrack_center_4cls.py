# ==============================================================================
# DinoDental: Single-Stage UETrack Anchor-Free Center Detector (Option A)
#
# Completely replaces two-stage Mask R-CNN with UETrack's CenterPredictor head:
# - Backbone: DINOv3-Small (LVD-1689M) + LoRA (r=8)
# - Subspace Adapter: Token-Pooling Mixture of Experts (TP-MoE) on Layer 11
# - Neck: Multi-scale ConvSwiGLU Rescaling Neck + FPN (Stride 4)
# - Head: UETrack CenterPredictor (Center Heatmap + Sub-pixel Offset + Size)
# - Anchor-Free: No RPN, no anchors, no RoIAlign, zero anchor IoU mismatch.
# ==============================================================================

_base_ = [
    '../../../../configs/_base_/default_runtime.py',
    '../../../../configs/_base_/schedules/schedule_1x.py',
    '../../../../configs/_base_/datasets/coco_instance.py',
]

custom_imports = dict(
    imports=[
        'mmdet.models.backbones.dinov3_uetrack',
        'mmdet.models.dense_heads.uetrack_center_head',
    ],
    allow_failed_imports=False
)

# ================== Paths & Runtime ==================
data_root = '/kaggle/working/data/alphadent_coco_4cls/'
train_img_prefix = '/kaggle/input/competitions/alpha-dent/AlphaDent/images/train/'
val_img_prefix = '/kaggle/input/competitions/alpha-dent/AlphaDent/images/valid/'
pretrained_ckpt = '/kaggle/working/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
dinov3_repo = '/kaggle/working/dinov3'
work_dir = '/kaggle/working/work_dirs/alphadent_det_vits_uetrack_center_4cls'
find_unused_parameters = True
model_wrapper_cfg = dict(type='MMDistributedDataParallel', find_unused_parameters=True)

# ================== Model ==================
model = dict(
    type='SingleStageDetector',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),
    backbone=dict(
        type='DINOv3UETrackBackbone',
        repo_or_dir=dinov3_repo,
        model_name='dinov3_vits16',
        pretrained=pretrained_ckpt,
        out_indices=(3, 6, 9, 11),
        frozen=True,
        fp16=True,
        fpn=True,
        num_experts=4,          # 4 specialized SwiGLU experts
        use_tp_moe=True,        # Token-Pooling MoE adapter on Layer 11
        use_convswiglu=True,    # ConvSwiGLU local refinement neck
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=['qkv', 'proj', 'fc1', 'fc2'],
        ),
    ),
    neck=dict(
        type='FPN',
        in_channels=[384, 384, 384, 384],
        out_channels=256,
        num_outs=4,
    ),
    bbox_head=dict(
        type='UETrackCenterHead',
        num_classes=4,
        in_channels=256,
        feat_channels=256,
        feat_stride=4,          # Stride 4 for dense micro-lesion localization
        loss_center_weight=1.0,
        loss_offset_weight=1.0,
        loss_size_weight=2.0,
        score_thr=0.05,
        test_topk=100,
    ),
    train_cfg=None,
    test_cfg=dict(
        score_thr=0.05,
        topk=100,
        max_per_img=30,
    ),
)

dataset_type = 'CocoDataset'
metainfo = dict(
    classes=(
        'Abrasion',
        'Filling',
        'Crown',
        'Caries',
    ),
    palette=[
        (119, 11, 32),    # Abrasion
        (0, 102, 204),    # Filling
        (255, 153, 51),   # Crown
        (220, 20, 60),    # Caries
    ]
)

# ================== Data Pipelines ==================
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img=train_img_prefix),
        filter_cfg=dict(filter_empty_gt=True, min_size=4),
        pipeline=train_pipeline)
)

val_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img=val_img_prefix),
        test_mode=True,
        pipeline=test_pipeline)
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val.json',
    metric=['bbox'],
    format_only=False
)
test_evaluator = val_evaluator

# ================== Optimizer & Training Schedule ==================
optim_wrapper = dict(
    _delete_=True,
    type='AmpOptimWrapper',
    loss_scale='dynamic',
    accumulative_counts=2,
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            'lora_A': dict(lr_mult=3.0, decay_mult=0.0),
            'lora_B': dict(lr_mult=3.0, decay_mult=0.0),
            'tp_moe': dict(lr_mult=2.0),
            'rescale_ops': dict(lr_mult=1.0),
            'neck': dict(lr_mult=1.0),
            'bbox_head': dict(lr_mult=1.0),
        },
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

max_epochs = 24

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-3,
        by_epoch=True,
        begin=0,
        end=1,
        convert_to_iter_based=True
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-6,
        by_epoch=True,
        begin=1,
        end=12,
    ),
    # Phase 2 (Epochs 12-24): Fine-Tuning Cosine Annealing Restart
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-6,
        by_epoch=True,
        begin=12,
        end=max_epochs,
    )
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='coco/bbox_mAP',
        rule='greater',
        max_keep_ckpts=1
    ),
    logger=dict(type='LoggerHook', interval=50)
)

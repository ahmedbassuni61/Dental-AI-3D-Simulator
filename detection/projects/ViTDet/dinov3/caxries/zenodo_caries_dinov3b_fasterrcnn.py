"""DinoDental: DINOv3-Base Caries Faster R-CNN on Zenodo Intraoral Dataset.

Model: Meta DINOv3 ViT-Base 16 (dinov3_vitb16) with LoRA + 5-Level FPN + Faster R-CNN
Classes: 2 Classes: 'd' (Primary / Deciduous caries) & 'D' (Permanent / Secondary caries)
Task: Bounding-box object detection (with_mask=False)
Early Stopping: Automatically halts training after 10 epochs without bbox mAP improvement.
"""

import os
from pathlib import Path

_base_ = [
    '../../../../configs/_base_/default_runtime.py',
    '../../../../configs/_base_/schedules/schedule_1x.py',
]

custom_imports = dict(
    imports=['mmdet.models.backbones.dinov3_lora'],
    allow_failed_imports=False,
)

# ==============================================================================
# Dynamic Dataset & Runtime Path Resolution
# ==============================================================================
possible_roots = [
    Path('/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'),
    Path('/kaggle/input/caries-dataset/Benchmarking Dataset'),
    Path('/kaggle/input/datasets/ahmedbassuni/caries-dataset'),
    Path('/kaggle/input/caries-dataset'),
]

dataset_root = os.environ.get('DATASET_ROOT', None)
if not dataset_root or not Path(dataset_root).exists():
    for p in possible_roots:
        if p.exists():
            dataset_root = str(p / 'Benchmarking Dataset') if (p / 'Benchmarking Dataset').exists() else str(p)
            break

if not dataset_root:
    dataset_root = '/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'

dinov3_repo = os.environ.get('DINOV3_PATH', '/kaggle/working/dinov3')
pretrained_ckpt = os.environ.get(
    'PRETRAINED_CKPT',
    '/kaggle/working/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
)
work_dir = os.environ.get('WORK_DIR', '/kaggle/working/work_dirs/dinov3b_caries_zenodo')

# ==============================================================================
# Model Architecture: Faster R-CNN + DINOv3 ViT-Base 16 LoRA + FPN
# ==============================================================================
model = dict(
    type='FasterRCNN',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_mask=False,
        pad_size_divisor=32,
    ),
    backbone=dict(
        type='DINOv3Backbonelora',
        repo_or_dir=dinov3_repo,
        model_name='dinov3_vitb16',
        pretrained=pretrained_ckpt,
        out_indices=(3, 6, 9, 11),
        frozen=True,
        fp16=False,
        fpn=True,
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=['qkv', 'proj', 'fc1', 'fc2'],
        ),
    ),
    neck=dict(
        type='FPN',
        in_channels=[768, 768, 768, 768],
        out_channels=256,
        num_outs=5,
    ),
    rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[8],
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64],
        ),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[.0, .0, .0, .0],
            target_stds=[1.0, 1.0, 1.0, 1.0],
        ),
        loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=1.0),
    ),
    roi_head=dict(
        type='StandardRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32],
        ),
        bbox_head=dict(
            type='Shared2FCBBoxHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=2,  # 'd' (primary caries) & 'D' (permanent caries)
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0., 0., 0., 0.],
                target_stds=[0.1, 0.1, 0.2, 0.2],
            ),
            reg_class_agnostic=False,
            loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            loss_bbox=dict(type='L1Loss', loss_weight=1.0),
        ),
    ),
    train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.7,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                match_low_quality=True,
                ignore_iof_thr=-1,
            ),
            sampler=dict(
                type='RandomSampler',
                num=256,
                pos_fraction=0.5,
                neg_pos_ub=-1,
                add_gt_as_proposals=False,
            ),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
        rpn_proposal=dict(
            nms_pre=2000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0,
        ),
        rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=False,
                ignore_iof_thr=-1,
            ),
            sampler=dict(
                type='RandomSampler',
                num=512,
                pos_fraction=0.25,
                neg_pos_ub=-1,
                add_gt_as_proposals=True,
            ),
            pos_weight=-1,
            debug=False,
        ),
    ),
    test_cfg=dict(
        rpn=dict(
            nms_pre=1000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0,
        ),
        rcnn=dict(
            score_thr=0.05,
            nms=dict(type='nms', iou_threshold=0.5),
            max_per_img=50,
        ),
    ),
)

# ==============================================================================
# Dataset, Dataloaders & Annotations (BBox Only)
# ==============================================================================
dataset_type = 'CocoDataset'
metainfo = dict(
    classes=('d', 'D'),
    palette=[(220, 20, 60), (0, 102, 204)],
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'),
    ),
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
        data_root=dataset_root,
        ann_file='train/coco/train.json',
        data_prefix=dict(img='train/images/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=16),
        pipeline=train_pipeline,
    ),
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
        data_root=dataset_root,
        ann_file='valid/coco/valid.json',
        data_prefix=dict(img='valid/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=dataset_root,
        ann_file='test/coco/test.json',
        data_prefix=dict(img='test/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(
    type='CocoMetric',
    ann_file=dataset_root + '/valid/coco/valid.json',
    metric=['bbox'],
    format_only=False,
)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=dataset_root + '/test/coco/test.json',
    metric=['bbox'],
    format_only=False,
)

# ==============================================================================
# Optimizer, Schedule & Early Stopping
# ==============================================================================
optim_wrapper = dict(
    _delete_=True,
    type='AmpOptimWrapper',       # Automatic Mixed Precision (FP16) cuts VRAM by 45%
    loss_scale='dynamic',
    accumulative_counts=2,        # Accumulate gradients over 2 iterations (effective batch = 4)
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            'lora_A': dict(lr_mult=3.0, decay_mult=0.0),
            'lora_B': dict(lr_mult=3.0, decay_mult=0.0),
            'neck': dict(lr_mult=1.0),
            'rpn_head': dict(lr_mult=1.0),
            'roi_head': dict(lr_mult=1.0),
        },
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

# Extended epochs with Cosine Annealing schedule
max_epochs = 100
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=True, begin=0, end=1, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=1e-6, by_epoch=True, begin=1, end=max_epochs),
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='coco/bbox_mAP',
        rule='greater',
        max_keep_ckpts=1,
    ),
    early_stopping=dict(
        type='EarlyStoppingHook',
        monitor='coco/bbox_mAP',
        rule='greater',
        min_delta=0.002,   # Minimum improvement to count as progress
        patience=10,        # Stops training after 10 epochs without improvement
        strict=False,
    ),
    logger=dict(type='LoggerHook', interval=50),
)

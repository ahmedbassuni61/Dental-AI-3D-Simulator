# DinoDental: Self-Contained Faster R-CNN with DINOv3-Base LoRA
# Dataset: Annotated intraoral image dataset for dental caries detection (Zenodo 14827784)
# Classes: 1 Single Binary Class: 'caries' (Consolidated primary & permanent caries)

default_scope = 'mmdet'

custom_imports = dict(
    imports=['mmdet.models.backbones.dinov3_lora'],
    allow_failed_imports=False,
)

# ==============================================================================
# Paths & Runtime Settings
# ==============================================================================
import os
from pathlib import Path

dataset_root = '/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'
if not os.path.exists(dataset_root) and os.path.exists('/kaggle/input/caries-dataset/Benchmarking Dataset'):
    dataset_root = '/kaggle/input/caries-dataset/Benchmarking Dataset'

dinov3_repo = '/kaggle/working/dinov3'
pretrained_ckpt = '/kaggle/working/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
clean_coco = '/kaggle/working/caries_coco'

# If clean_coco annotations exist, use them; otherwise, point to raw dataset root
train_ann = clean_coco + '/train.json' if os.path.exists(clean_coco + '/train.json') else dataset_root + '/train/coco/train.json'
val_ann = clean_coco + '/valid.json' if os.path.exists(clean_coco + '/valid.json') else (clean_coco + '/val.json' if os.path.exists(clean_coco + '/val.json') else dataset_root + '/valid/coco/valid.json')
test_ann = clean_coco + '/test.json' if os.path.exists(clean_coco + '/test.json') else dataset_root + '/test/coco/test.json'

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
            num_classes=1,  # 'caries' (unified binary caries)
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
            score_thr=0.01,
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
    classes=('caries',),
    palette=[(220, 20, 60)],
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'),
    ),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root='',
        ann_file=train_ann,
        data_prefix=dict(img=dataset_root + '/train/images/'),
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root='',
        ann_file=val_ann,
        data_prefix=dict(img=dataset_root + '/valid/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root='',
        ann_file=test_ann,
        data_prefix=dict(img=dataset_root + '/test/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(
    type='CocoMetric',
    ann_file=val_ann,
    metric=['bbox'],
    format_only=False,
    classwise=True,
)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=test_ann,
    metric=['bbox'],
    format_only=False,
    classwise=True,
)

# ==============================================================================
# Optimizer, Schedule & Early Stopping
# ==============================================================================
optim_wrapper = dict(
    type='OptimWrapper',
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

max_epochs = 100
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=True, begin=0, end=1, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=1e-6, by_epoch=True, begin=1, end=max_epochs),
]

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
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
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

find_unused_parameters = True
model_wrapper_cfg = dict(type='MMDistributedDataParallel', find_unused_parameters=True)

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer',
)
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False

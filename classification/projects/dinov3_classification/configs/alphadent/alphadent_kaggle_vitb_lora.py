import os

_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

default_scope = 'mmpretrain'

# ================== Paths & Runtime ==================
data_root = os.environ.get('DATA_ROOT', '/kaggle/working/data/alphadent_cls/')
train_img_prefix = os.environ.get('TRAIN_IMG_PREFIX', '/kaggle/input/competitions/alpha-dent/AlphaDent/images/train/')
val_img_prefix = os.environ.get('VAL_IMG_PREFIX', '/kaggle/input/competitions/alpha-dent/AlphaDent/images/valid/')
pretrained_ckpt = os.environ.get(
    'DINOV3_VITB_CKPT',
    '/kaggle/working/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
)
dinov3_repo = os.environ.get('DINOV3_PATH', '/kaggle/working/dinov3')
work_dir = os.environ.get('WORK_DIR', '/kaggle/working/work_dirs/alphadent_cls_vitb_lora')

# ================== Model ==================
model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='DINOv3ClsBackboneLoRA',
        repo_or_dir=dinov3_repo,
        model_name='dinov3_vitb16',
        out_indices=(11,),
        fp16=False,
        frozen=True,
        use_fpn=False,
        use_cls_token=True,
        pretrained=pretrained_ckpt,
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=['qkv', 'proj', 'fc1', 'fc2'],
        ),
    ),
    neck=None,
    head=dict(
        type='MultiLabelLinearClsHead',
        num_classes=9,
        in_channels=768,  # vitb16 embed_dim = 768
        loss=dict(type='AsymmetricLoss', gamma_neg=4, gamma_pos=1, clip=0.05),
        topk=1,
    ),
    data_preprocessor=dict(
        num_classes=9,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True
    ),
)

metainfo = dict(
    classes=(
        'Abrasion',
        'Filling',
        'Crown',
        'Caries 1 class',
        'Caries 2 class',
        'Caries 3 class',
        'Caries 4 class',
        'Caries 5 class',
        'Caries 6 class',
    )
)

# ================== Data Pipelines ==================
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=512),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='ResizeEdge', scale=512, edge='short'),
    dict(type='CenterCrop', crop_size=512),
    dict(type='PackInputs'),
]

train_dataloader = dict(
    batch_size=16,
    num_workers=2,
    dataset=dict(
        type='MultiLabelDataset',
        data_root=data_root,
        ann_file="annotations/train.json",
        data_prefix=dict(img_path=train_img_prefix),
        metainfo=metainfo,
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=16,
    num_workers=2,
    dataset=dict(
        type='MultiLabelDataset',
        data_root=data_root,
        ann_file="annotations/val.json",
        data_prefix=dict(img_path=val_img_prefix),
        metainfo=metainfo,
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True)

val_evaluator = [
    dict(type='AveragePrecision', average='macro'),
    dict(
        type='MultiLabelMetric',
        thr=0.5,
        items=['precision', 'recall', 'f1-score'],
        average='macro'
    ),
]
test_dataloader = val_dataloader
test_evaluator = val_evaluator

# ================== Training Schedule ==================
train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='multi-label/mAP',
        rule='greater',
        max_keep_ckpts=1
    )
)

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            'lora_A': dict(lr_mult=3.0, decay_mult=0.0),
            'lora_B': dict(lr_mult=3.0, decay_mult=0.0),
        },
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

param_scheduler = dict(
    _delete_=True,
    type='CosineAnnealingLR',
    T_max=50,
    eta_min=1e-6,
    by_epoch=True
)

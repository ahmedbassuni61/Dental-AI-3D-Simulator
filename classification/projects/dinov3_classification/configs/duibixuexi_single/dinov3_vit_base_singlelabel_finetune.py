_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='VisionTransformer',
        arch='b',
        img_size=512,
        patch_size=16,
        drop_rate=0.1,
        init_cfg=[
            dict(
                type='Kaiming',
                layer='Conv2d',
                mode='fan_in',
                nonlinearity='linear'),
            dict(
                type='Pretrained',
                checkpoint='https://download.openmmlab.com/mmclassification/v0/vit/finetune/vit-base-p16_in21k-pre-3rdparty_ft-64xb64_in1k-384_20210928-98e8652b.pth',
                 prefix='backbone')
        ]),
    neck=None,
    head=dict(
        type='LinearClsHead',
        num_classes=4,
        in_channels=768,
        loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
        topk=(1,)),
    data_preprocessor=dict(
        num_classes=4,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    # dict(type='RandomFlip', prob=0, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    dict(type='PackInputs'),
]

train_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix="/data/tangkun/pXray/Mandibular_Third_Molar_Dataset/split_dataset/train/",
        with_label=True,
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix="/data/tangkun/pXray/Mandibular_Third_Molar_Dataset/split_dataset/val/",
        with_label=True,
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True)

val_evaluator = [
    dict(type='Accuracy', topk=(1,)),
    dict(
        type='SingleLabelMetric',
        items=['precision', 'recall', 'f1-score'],
        average='macro')
]

test_dataloader = val_dataloader
test_evaluator = val_evaluator

train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)
param_scheduler = dict(
    _delete_=True,
    type='CosineAnnealingLR',
    T_max=50,
    eta_min=1e-6,
    by_epoch=True)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='accuracy/top1',
        rule='greater',
        max_keep_ckpts=1)
)

optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.05),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)}),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

work_dir = './work_dirs/duibixuexi_single/vit_base_singlelabel_finetune'

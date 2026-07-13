_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='VisionTransformer',
        arch='l',
        img_size=512,
        patch_size=16,
        drop_rate=0.1,
        # init_cfg=[
        #     dict(
        #         type='Kaiming',
        #         layer='Conv2d',
        #         mode='fan_in',
        #         nonlinearity='linear'),
        #     dict(
        #         type='Pretrained',
        #         checkpoint='https://download.openmmlab.com/mmclassification/v0/vit/finetune/vit-large-p16_in21k-pre-3rdparty_ft-64xb64_in1k-384_20210928-d41c976c.pth')
       init_cfg=dict(
    type='Pretrained',
    checkpoint='https://download.openmmlab.com/mmclassification/v0/vit/finetune/vit-large-p16_in21k-pre-3rdparty_ft-64xb64_in1k-384_20210928-b20ba619.pth'
)),
    neck=None,
    head=dict(
        type='MultiLabelLinearClsHead',
        num_classes=9,
        in_channels=1024,
        loss=dict(type='AsymmetricLoss', gamma_neg=4, gamma_pos=1, clip=0.05),
        topk=1),
    data_preprocessor=dict(
        num_classes=9,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=512, interpolation='bicubic'),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='ResizeEdge', scale=512, edge='short', interpolation='bicubic'),
    dict(type='CenterCrop', crop_size=512),
    dict(type='PackInputs'),
]

train_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='MultiLabelDataset',
        data_root="/data/tangkun/pXray/OralXrays-9/datasets/coco/",
        ann_file="annotations/train.json",
        data_prefix=dict(img_path='train2017'),
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='MultiLabelDataset',
        data_root="/data/tangkun/pXray/OralXrays-9/datasets/coco/",
        ann_file="annotations/val.json",
        data_prefix=dict(img_path='val2017'),
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True)

val_evaluator = [
    dict(
        type='MultiLabelMetric',
        thr=0.5,
        items=['precision', 'recall', 'f1-score'],
        average='macro'),
    dict(
        type='AveragePrecision',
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
    by_epoch=True
)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='multi-label/mAP',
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

work_dir = './work_dirs/duibixuexi/oralXrays/vit_large_multilabel_finetune'

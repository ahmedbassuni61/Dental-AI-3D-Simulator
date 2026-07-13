_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

# ======================
# Meta info (classes + palette)
# ======================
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
    ),
    palette=[
        (119, 11, 32),   # Abrasion
        (0, 102, 204),   # Filling
        (255, 153, 51),  # Crown
        (34, 139, 34),   # Caries 1
        (50, 205, 50),   # Caries 2
        (173, 255, 47),  # Caries 3
        (255, 215, 0),   # Caries 4
        (255, 140, 0),   # Caries 5
        (220, 20, 60),   # Caries 6
    ]
)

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
                checkpoint='https://download.openmmlab.com/mmclassification/v0/vit/finetune/vit-base-p16_in21k-pre-3rdparty_ft-64xb64_in1k-384_20210928-98e8652b.pth',prefix='backbone')
        ]),
    neck=None,
    head=dict(
        type='MultiLabelLinearClsHead',
        num_classes=9,
        in_channels=768,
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
    num_workers=8,
    dataset=dict(
        type='MultiLabelDataset',
        data_root="/data/tangkun/pXray/kouneiZhao/nineclass/coco/",
        ann_file="annotations/train.json",
        data_prefix=dict(img_path='train2017'),
        metainfo=metainfo,
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='MultiLabelDataset',
        data_root="/data/tangkun/pXray/kouneiZhao/nineclass/coco/",
        ann_file="annotations/val.json",
        data_prefix=dict(img_path='val2017'),
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True)

val_evaluator = [
    dict(
        type='AveragePrecision',
        average='macro') , # mAP
    dict(
        type='MultiLabelMetric',
        thr=0.5,
        items=['precision', 'recall', 'f1-score'],
        average='macro'),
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

work_dir = './work_dirs/duibixuexialphadent/dinov3_vit_base_multilabel_finetune'

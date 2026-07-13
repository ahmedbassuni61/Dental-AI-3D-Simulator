_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='ResNet',
        depth=18,
        out_indices=(3,),
        frozen_stages=4,          # 只训练分类头，需一起训练则去掉或设 -1
        norm_eval=True,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet18'),
    ),
    neck=dict(type='GlobalAveragePooling'),
     head=dict(
        type='LinearClsHead',
        in_channels=512,
        num_classes=4,            # 按需修改
        loss=dict(
        type='CrossEntropyLoss',
        loss_weight=1.0,
        class_weight=[2.3564, 9.1268, 10.9831, 1.0000],  # 你的权重
    ),
        topk=(1, 5),
         # 修改后 (填入脚本计算出的数字)
    ),
   
    data_preprocessor=dict(
        num_classes=4,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True,
    ),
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
        type='CustomDataset',
        data_prefix='/data/tangkun/PXray1/pXray/Mandibular_Third_Molar_Dataset/split_dataset/train/',
        with_label=True,
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix='/data/tangkun/PXray1/pXray/Mandibular_Third_Molar_Dataset/split_dataset/val/',
        with_label=True,
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True)

val_evaluator = [
    dict(type='Accuracy', topk=(1,)),
    dict(
        type='SingleLabelMetric',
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
    by_epoch=True)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='accuracy/top1',
        rule='greater',
        max_keep_ckpts=1))

optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=1e-3,    # 只训练头部可用较大学习率；解冻骨干可调低如 1e-4
        betas=(0.9, 0.999),
        weight_decay=0.05),
    clip_grad=dict(max_norm=1.0, norm_type=2))

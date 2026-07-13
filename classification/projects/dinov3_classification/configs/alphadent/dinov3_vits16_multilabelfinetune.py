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
        type='DINOv3Backbone',
        repo_or_dir='/data/tangkun/project/dinov3/dinov3/',
        model_name='dinov3_vits16',
        out_indices=(11,),
        fp16=False,
        frozen=False,  # 如需全量微调可改为 False 并调低学习率
        use_fpn=False,
        use_cls_token=True,
        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    ),
    neck=None,
    head=dict(
        type='MultiLabelLinearClsHead',
        num_classes=9,          # OralXrays-9 共 9 类，按需修改
        in_channels=384,
        loss=dict(type='AsymmetricLoss', gamma_neg=4, gamma_pos=1, clip=0.05),
        topk=1),                # 需要整数 topk，评估用阈值
    data_preprocessor=dict(
        num_classes=9,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
)

# ----------------- 数据增强 Pipeline -----------------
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

# ----------------- Dataloader -----------------
train_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='MultiLabelDataset',
        data_root="/data/tangkun/pXray/kouneiZhao/nineclass/coco/",
        ann_file="annotations/train.json",          # OpenMMLab 多标签 json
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
        thr=0.5,                   # 可调阈值或改用 topk
        items=['precision', 'recall', 'f1-score'],
        average='macro'),
  
]

test_dataloader = val_dataloader
test_evaluator = val_evaluator

# ----------------- 训练策略 -----------------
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

# work_dir 可按需修改
work_dir = './work_dirs/alphadent/dinov3vits/dinov3_vits16_multilabel_alphadentfinetune512'

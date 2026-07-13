_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='DINOv2ClsBackbone',
        repo_or_dir='/NAS/tangkun/dinoOfficial/dinov2/dinov2/',
        model_name='dinov2_vitl14',
        out_indices=(11,),
        frozen=False,
        fp16=False,
        use_cls_token=True,
        pretrained="/NAS/tangkun/dinoOfficial/dinov2/dinov2_vitl14_pretrain.pth"),
    neck=None,
    head=dict(
        type='LinearClsHead',
        num_classes=4,
        in_channels=1024,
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
    dict(type='Resize', scale=(518, 518), keep_ratio=True),
    # dict(type='RandomFlip', prob=0, direction='horizontal'),
    dict(type='Pad', size=(518, 518), pad_val=0),  # ✅
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(518, 518), keep_ratio=True),
    dict(type='Pad', size=(518, 518), pad_val=0),  # ✅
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

work_dir = './work_dirs/duibixuexi_single/dinov2_vitl14_singlelabel_finetune'

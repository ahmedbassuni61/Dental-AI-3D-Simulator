_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

# custom_imports = dict(
#     imports=['projects.dinov3_classification.models'],
#     allow_failed_imports=False,
# )

model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='DINOv3Backbone',
        repo_or_dir='/data/tangkun/project/dinov3/dinov3/',
        model_name='dinov3_vits16',
        out_indices=(11,),
        fp16=False,
        frozen=False,
        use_fpn=False,
        use_cls_token=True,
        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    ),
    neck=None,
    head=dict(
        type='LinearClsHead',
        num_classes=4,
        in_channels=384,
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
    dict(type='RandomResizedCrop', scale=224),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='ResizeEdge', scale=256, edge='short'),
    dict(type='CenterCrop', crop_size=224),
    dict(type='PackInputs'),
]

train_dataloader = dict(
    batch_size=8,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix='/data/tangkun/PXray1/pXray/Mandibular_Third_Molar_Dataset/split_dataset/train/',
        with_label=True,  # set to False for unsupervised use-cases
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=8,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix='/data/tangkun/PXray1/pXray/Mandibular_Third_Molar_Dataset/split_dataset/val/',
        with_label=True,
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True)

val_evaluator = dict(type='Accuracy', topk=(1,))

test_dataloader = val_dataloader
test_evaluator = val_evaluator

auto_scale_lr = dict(base_batch_size=64)
optim_wrapper = dict(
     _delete_=True, 
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.05),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)
# 1) 每个 epoch 做一次验证（不然没法比较 best）
train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)

# 2) 让默认 hook 根据验证指标保存 best
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,                 # 每个 epoch 存一次（可选）
        save_best='accuracy/top1',  # ✅ 以 val 的 top1 为准挑最好的
        rule='greater',             # 越大越好
        max_keep_ckpts=3            # 可选：只保留最近3个，省空间
    )
)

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
        frozen=True,
        use_fpn=False,
        use_cls_token=True,
        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    ),
    neck=None,
    head=dict(
        type='LinearClsHead',
        num_classes=3,
        in_channels=384,
        # ✅ 换成 label smoothing（更适合 mixup/cutmix）
        loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
        topk=(1,)),
    data_preprocessor=dict(
        num_classes=4,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
        # ✅ 训练期增强（只对 train 生效）
)

# ----------------- 数据增强 Pipeline -----------------
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    dict(type='Pad', size=(512, 512), pad_val=dict(img=0)),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    dict(type='Pad', size=(512, 512), pad_val=dict(img=0)),
    dict(type='PackInputs'),
]

train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix="/data/tangkun/PXray1/pXray/Multi-center Dataset for 3/classfication/train/",
        with_label=True,  # set to False for unsupervised use-cases
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=32,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix="/data/tangkun/PXray1/pXray/Multi-center Dataset for 3/classfication/val/",
        with_label=True,
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True)

val_evaluator = [
    dict(type='Accuracy', topk=(1,)),
    dict(
        type='SingleLabelMetric',
        items=['precision', 'recall', 'f1-score'],
        average='macro'  # macro 对类别不平衡的数据更敏感，适合医学图像
    ),
    # 新增 AUC 指标配置 (使用 MultiLabelMetric 或相应的 AUC 类)
    # dict(
    #     type='MultiLabelMetric', # 或者使用框架提供的 AUC 类，这里 MultiLabelMetric 具有 AUC 功能
    #     items=['auc'],          # 指定要计算的项目是 'auc'
    #     average='macro'         # AUC 的平均策略：macro, micro, weighted
    # )
]

test_dataloader = val_dataloader
test_evaluator = val_evaluator

# auto_scale_lr = dict(base_batch_size=64)
# optim_wrapper = dict(
#      _delete_=True, 
#     optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.05),
#     clip_grad=dict(max_norm=1.0, norm_type=2),
# )
# 1) 每个 epoch 做一次验证（不然没法比较 best）
train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)
param_scheduler = dict(
    _delete_=True,
    type='CosineAnnealingLR',
    T_max=50,
    eta_min=1e-6,
    by_epoch=True
)


# 2) 让默认 hook 根据验证指标保存 best
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,                 # 每个 epoch 存一次（可选）
        save_best='accuracy/top1',  # ✅ 以 val 的 top1 为准挑最好的
        rule='greater',             # 越大越好
        max_keep_ckpts=1            # 可选：只保留最近3个，省空间
    )
)

optim_wrapper = dict(
    _delete_=True, 
    optimizer=dict(
        type='AdamW', 
        # ✅ 修改点：因为只训练最后一层，1e-3 是最常用的黄金学习率
        lr=1e-3,  
        betas=(0.9, 0.999), 
        weight_decay=0.05
    ),
    # 注意：这里不需要 paramwise_cfg 了，因为 backbone 都不参与训练
    clip_grad=dict(max_norm=1.0, norm_type=2),
)
# work_dir = '/data/tangkun/project/dinov3/mmpretrain/work_dirs/dinov3vits/dinov3_vits16_customdatasetfrozen768test'
# work_dir = '/data/tangkun/project/dinov3/mmpretrain/work_dirs/dinov3vits/dinov3_vits16_customdatasetfull512'
work_dir = '/data/tangkun/project/dinov3/mmpretrain/work_dirs/dinov3vits/dinov3_vits16_muticenterdatasetforzen512'
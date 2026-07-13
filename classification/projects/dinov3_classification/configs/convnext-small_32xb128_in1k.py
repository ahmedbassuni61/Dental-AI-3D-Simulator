_base_ = [
    'mmpretrain::_base_/models/convnext/convnext-small.py',
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

# ========================================================
# 1. 模型配置 (关键修改)
# ========================================================
model = dict(
    # 加载 MMPretrain 官方提供的 ConvNeXt-Small ImageNet 预训练权重
    backbone=dict(
        init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmclassification/v0/convnext/downstream/convnext-small_3rdparty_32xb128-noema_in1k_20220301-303e75e3.pth',
            prefix='backbone',
        ),
        # 如果你想冻结主干（只训练头），把下面这行注释取消掉：
        # frozen_stages=4, 
    ),
    
    # 修改分类头为 4 类
    head=dict(
        num_classes=4,
    ),
    
    # ✅ 必须加上这个，防止 "AssertionError: Cannot generate one-hot..."
    data_preprocessor=dict(
        num_classes=4,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True,
    ),
)

# ========================================================
# 2. 数据管道 (512x512)
# ========================================================
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=512),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    # 使用 ResizeEdge 保持长宽比，然后 CenterCrop
    dict(type='ResizeEdge', scale=512, edge='short'),
    dict(type='CenterCrop', crop_size=512),
    dict(type='PackInputs'),
]

# ========================================================
# 3. 数据加载器
# ========================================================
train_dataloader = dict(
    batch_size=8,  # 512尺寸下，8是个安全值
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix='/data/tangkun/PXray1/pXray/Mandibular_Third_Molar_Dataset/split_dataset/train/',
        with_label=True,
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

test_dataloader = val_dataloader

# ========================================================
# 4. 评估指标 (加入 F1/Precision/Recall)
# ========================================================
val_evaluator = [
    dict(type='Accuracy', topk=(1,)),
    dict(
        type='SingleLabelMetric',
        items=['precision', 'recall', 'f1-score'],
        average='macro'
    )
]
test_evaluator = val_evaluator

# ========================================================
# 5. 优化器与策略
# ========================================================
# 自动缩放 LR： 4e-3 * (8 / 64) = 5e-4
# 这是一个对于 ConvNeXt 微调来说比较合适的学习率
auto_scale_lr = dict(base_batch_size=64)

optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=4e-3, 
        weight_decay=0.05,
        eps=1e-8,
        betas=(0.9, 0.999)
    ),
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0,
    ),
    # ConvNeXt 推荐使用梯度裁剪
    clip_grad=None, 
)

# 训练 50 个 epoch
train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)

# 学习率调整策略 (Cosine Annealing)
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-3,
        by_epoch=True,
        begin=0,
        end=5, # 预热 5 个 epoch
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingLR',
        T_max=50,
        by_epoch=True,
        begin=5,
        end=50,
        eta_min=1e-5,
        convert_to_iter_based=True)
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='accuracy/top1',
        rule='greater',
        max_keep_ckpts=1
    ),
    # EMA 有助于提升 ConvNeXt 的稳定性
    logger=dict(type='LoggerHook', interval=50),
)

# 启用 EMA (Exponential Moving Average)
custom_hooks = [dict(type='EMAHook', momentum=1e-4, priority='ABOVE_NORMAL')]
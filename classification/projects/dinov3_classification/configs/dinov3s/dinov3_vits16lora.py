# configs/tangkun/oxrays/dinov3_vits16_lora_multilabel_1024.py

_base_ = [
    'mmpretrain::_base_/schedules/imagenet_bs256.py',
    'mmpretrain::_base_/default_runtime.py',
]

default_scope = 'mmpretrain'


# ----------------- Model -----------------
model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='DINOv3ClsBackboneLoRA',  # 你的 LoRA 分类主干类名
        repo_or_dir='/data/tangkun/project/dinov3/',
        model_name='dinov3_vits16',
        out_indices=(11,),
        fp16=False,

        # 冻结 base（包括 pos/patch_embed 等），只训练 LoRA（以及 head）
        frozen=True,
        use_fpn=False,
        use_cls_token=True,

        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',

        # LoRA 配置
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=['qkv', 'proj', 'fc1', 'fc2'],
        ),
    ),
    neck=None,
   head=dict(
        type='LinearClsHead',
        num_classes=4,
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
        data_prefix='/data/tangkun/pXray/Mandibular_Third_Molar_Dataset/split_dataset/train/',
        with_label=True,  # set to False for unsupervised use-cases
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True)

val_dataloader = dict(
    batch_size=16,
    num_workers=8,
    dataset=dict(
        type='CustomDataset',
        data_prefix='/data/tangkun/pXray/Mandibular_Third_Molar_Dataset/split_dataset/val/',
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
    )
]

test_dataloader = val_dataloader
test_evaluator = val_evaluator

# ----------------- 训练策略 -----------------
train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)


# ================== Optimizer (LoRA-only friendly) ==================
# 只训练：LoRA 参数 + neck(FPN) + roi_head
# LoRA 参数一般 decay=0 更稳；其余保持常规 decay
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            # LoRA 参数：更大学习率 + 不做 weight decay
            # 'lora_A': dict(lr_mult=5.0, decay_mult=0.0),
            # 'lora_B': dict(lr_mult=5.0, decay_mult=0.0),
            # 你也可以给 FPN/Head 稍微大一点（可选）
              'lora_A': dict(lr_mult=3.0, decay_mult=0.0),
                'lora_B': dict(lr_mult=3.0, decay_mult=0.0),
        },
       
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),  # batch=1 强烈建议加
)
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
# ----------------- Work dir -----------------
work_dir = '/data/tangkun/project/dinov3/mmpretrain/work_dirs/MTMD/dinov3_vits16_lora_singlelabel_oralxray9_frozen512'

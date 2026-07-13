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
        model_name='dinov3_vitb16',
        out_indices=(11,),
        fp16=False,

        # 冻结 base（包括 pos/patch_embed 等），只训练 LoRA（以及 head）
        frozen=True,
        use_fpn=False,
        use_cls_token=True,

        pretrained="/NAS/tangkun/dinov3_new/311newWeight/vitbase/teacher_backbone_strip_new_3_11.pth",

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
        type='MultiLabelLinearClsHead',
        num_classes=9,          # OralXrays-9
        in_channels=768,        # vits16 embed_dim=384
        loss=dict(type='AsymmetricLoss', gamma_neg=4, gamma_pos=1, clip=0.05),
        topk=1,
    ),
    data_preprocessor=dict(
        num_classes=9,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True
    ),
)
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
    dict(type='AveragePrecision', average='macro'),
    dict(
        type='MultiLabelMetric',
        thr=0.5,
        items=['precision', 'recall', 'f1-score'],
        average='macro'
    ),
]
test_dataloader = val_dataloader
test_evaluator = val_evaluator

# ----------------- 训练策略 -----------------
train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)



default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='multi-label/mAP',
        rule='greater',
        max_keep_ckpts=1
    )
)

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
# ----------------- Work dir -----------------
work_dir = './work_dirs/alphadent/dinov3_vitb16_lora_multilabel_alphadent9_frozen512new311weight'

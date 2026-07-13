# =========================================================
# 基础配置（可以按需改路径）
# =========================================================
_base_ = [
    'mmseg::_base_/default_runtime.py',
    'mmseg::_base_/schedules/schedule_20k.py',
]

# =========================================================
# DINOv3 权重 / repo
# =========================================================
repo_dir = '/data/tangkun/project/dinov3'
#pretrained_path = '/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
#pretrained_path = "/NAS/tangkun/dinov3_new/311newWeight/vitbase/teacher_backbone_new_Toothdino100epoch.pth"
pretrained_path = "/NAS/tangkun/dinov3_new/311newWeight/vitbase/toothdino_vitb_AB_C_ABC_tokencorr_light10epoch.pth"
# pretrained_path = '/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'

model_name = 'dinov3_vitb16'  # 你参考里用的 vits16
embed_dim = 768               # vits16=384, vitb16=768, vitl16=1024
out_indices = (3, 6, 9, 11)   # vits16 12 blocks 常用；vitl 建议 (7,11,15,23)

# =========================================================
# 数据路径
# =========================================================


# 数据路径（注意：这里用的是你刚刚 split 输出的目录）
data_root = '/data/tangkun/pXray/Multi-center Dataset for 3/segmentation/Impacted teeth'

# =========================================================
# 数据集设定：二分类语义分割（背景 / Impacted_teeth）
# =========================================================
dataset_type = 'DentalImpactedDataset'   # ⭐ 用 SegDataset，而不是 CustomDataset
metainfo = dict(
    classes=('background', 'Impacted_teeth'),
    palette=[(0, 0, 0), (255, 255, 255)]
)

img_scale = (1024, 1024)   # 原图大小，可以按你实际情况改
crop_size = (512, 512)
# dict(
#         type='Pad',
#         size=crop_size,
#         pad_val=dict(img=0, seg=255)  # 原来是 pad_val=0, seg_pad_val=255 (报错原因)
#     ),
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        type='RandomResize',
        scale=img_scale,
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
      # ✅ 关键1：先 pad 到至少 512×512，避免 RandomCrop 遇到小图裁出 496/480 等

    dict(
        type='RandomCrop',
        crop_size=crop_size,
        cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]



train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(
            img_path='img_dir/train',
            seg_map_path='ann_dir/train'),
        pipeline=train_pipeline,
        reduce_zero_label=False,   # 背景=0, 不需要减一
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(
            img_path='img_dir/val',
            seg_map_path='ann_dir/val'),
        pipeline=test_pipeline,
        reduce_zero_label=False,
    )
)


test_dataloader = val_dataloader  # 验证/测试共用一套

val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU', 'mDice','mFscore'],
    prefix='val'
)
test_evaluator = val_evaluator


# =========================================================
# 数据预处理（标准 ImageNet 均值方差）
# =========================================================
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=32,
)

# =========================================================
# 关键：导入你实现的 DINOv3STAsLoRA（按你实际文件路径改）
# =========================================================


# =========================================================
# 模型：DINOv3STAsLoRA（不降维 embed_dim 输出） + FPN(降到256) + UPerHead
# =========================================================
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='DINOv3STAsLoRA',
        repo_or_dir=repo_dir,
        model_name=model_name,
        pretrained=pretrained_path,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained_path),
        out_indices=out_indices,
        # 注意：你现在的 backbone 是“不降维版”，out_channels 参数即便写了也不会用于投影
        out_channels=256,
        frozen=True,      # LoRA 常用：冻结 vit 主干
        fp16=False,
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=['qkv', 'proj', 'fc1', 'fc2'],
        ),
    ),

    # 关键：FPN 的 in_channels 要等于 backbone 输出通道 = embed_dim
    neck=dict(
        type='FPN',
        in_channels=[embed_dim, embed_dim, embed_dim, embed_dim],  # vits=384 / vitb=768 / vitl=1024
        out_channels=256,
        num_outs=4,
    ),

    decode_head=dict(
        type='UPerHead',
        in_channels=[256, 256, 256, 256],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=128,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        ignore_index=255,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),

    auxiliary_head=dict(
        type='FCNHead',
        in_channels=256,
        in_index=3,
        channels=128,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        ignore_index=255,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4),
    ),

    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# =========================================================
# 优化器：LoRA 参数加大学习率倍数（强烈建议）
# =========================================================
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
            'neck': dict(lr_mult=1.0),
            'roi_head': dict(lr_mult=1.0),
        },
       
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),  # batch=1 强烈建议加
)

param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-6,
        power=0.9,
        begin=0,
        end=20000,
        by_epoch=False
    )
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=2000,
        save_best='val/mDice',
        rule='greater',
        max_keep_ckpts=1
    )
)

# =========================================================
# 训练设置
# =========================================================
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=2000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

work_dir = "./work_dirs/lora/Impacted_dinov3_vitb16_lora_ABC_tokencorr_light10epoch"

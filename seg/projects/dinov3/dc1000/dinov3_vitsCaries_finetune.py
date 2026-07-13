# =========================================================
# 基础配置（可以按需改路径）
# =========================================================
_base_ = [
     'mmseg::_base_/default_runtime.py',
     'mmseg::_base_/schedules/schedule_20k.py',   # 训练 20k iters，可换成 schedule_40k 等
]

# 你的 DINOv3 权重
repo_dir = '/data/tangkun/project/dinov3'          # dinov3 本地 repo 根目录
pretrained_path = '/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
#pretrained_path = "/data/tangkun/project/DEIMv2/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
#pretrained_path ="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
# 数据路径（注意：这里用的是你刚刚 split 输出的目录）
data_root = "/data/tangkun/pXray/DC1000_dataset/"

# =========================================================
# 数据集设定：二分类语义分割（背景 / Impacted_teeth）
# =========================================================
dataset_type = 'DentalCariesDataset'   # ⭐ 用 SegDataset，而不是 CustomDataset
metainfo = dict(
    classes=('background', 'caries'),
    palette=[(0, 0, 0), (255, 255, 255)]
)

# img_scale = (384, 384)   # 原图大小，可以按你实际情况改
# crop_size = (384, 384)

# train_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(type='LoadAnnotations'),
#     dict(
#         type='RandomResize',
#         scale=img_scale,
#         ratio_range=(0.5, 2.0),
#         keep_ratio=True),
#     dict(
#         type='RandomCrop',
#         crop_size=crop_size,
#         cat_max_ratio=0.75),
#     dict(type='RandomFlip', prob=0.5),
#     dict(type='PhotoMetricDistortion'),
#     dict(type='PackSegInputs'),
# ]

# test_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(type='Resize', scale=img_scale, keep_ratio=True),
#     dict(type='LoadAnnotations'),
#     dict(type='PackSegInputs'),
# ]
input_size = (384, 384)   # 原图大小，可以按你实际情况改
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    
    # --- [关键修改 START] ---
    # 原来的 RandomResize 或 keep_ratio=True 会产生非正方形图片 (如 544x640 -> 1361 tokens)
    # 必须强制 Resize 到 640x640，keep_ratio=False 会稍微拉伸图片，但能保证模型不报错
    dict(type='Resize', scale=input_size, keep_ratio=False), 
    # --- [关键修改 END] ---
    
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    # 测试时也建议固定尺寸，或者使用 Slide Inference (滑动窗口)
    dict(type='Resize', scale=input_size, keep_ratio=False),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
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
# train_dataloader = dict(
#     batch_size=2,
#     num_workers=4,
#     persistent_workers=True,
#     sampler=dict(type='InfiniteSampler', shuffle=True),
#     dataset=dict(
#         type=dataset_type,
#         data_root=data_root,
#         metainfo=metainfo,
#         data_prefix=dict(
#             img_path='img_dir/train',
#             seg_map_path='ann_dir/train'),
#         pipeline=train_pipeline,
#         reduce_zero_label=False,   # 背景=0, 不需要减一
#     )
# )

# val_dataloader = dict(
#     batch_size=1,
#     num_workers=2,
#     persistent_workers=False,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type=dataset_type,
#         data_root=data_root,
#         metainfo=metainfo,
#         data_prefix=dict(
#             img_path='img_dir/val',
#             seg_map_path='ann_dir/val'),
#         pipeline=test_pipeline,
#         reduce_zero_label=False,
#     )
# )

test_dataloader = val_dataloader  # 验证/测试共用一套

val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU', 'mDice','mFscore'],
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
# 模型：DINOv3STAs + FPN + UPerHead，二分类语义分割
# =========================================================
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='DINOv3STAs',
        repo_or_dir=repo_dir,              # 你的 dinov3 本地 repo
        model_name='dinov3_vits16',
        pretrained=None,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained_path),
        out_indices=(3, 6, 9, 11),         # 这里只是“要 4 层输出”的标记，和我们实现对应
        out_channels=256,                  # 每层输出 256 维给 FPN / head
        frozen=False,                       # 先冻 backbone，后面可以再尝试解冻 (7, 11, 15, 23)
        fp16=False,
    ),
    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],
        out_channels=256,
        num_outs=4,
    ),
    decode_head=dict(
        type='UPerHead',
        in_channels=[256, 256, 256, 256],  # 来自 FPN 的 4 个尺度
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=128,
        dropout_ratio=0.1,
        num_classes=2,                     # ⭐ 二分类：背景 + Impacted_teeth
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        ignore_index=255,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0),
    ),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=256,                   # 用 FPN 的其中一层做 aux（这里用 index=2）
        in_index=3,
        channels=128,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        ignore_index=255,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4),
    ),
    # 语义分割默认配置
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# =========================================================
# 优化器（示例：AdamW + poly lr，可按需调整）
# =========================================================
optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(
        # backbone 冻结的话，这里可以不用特别调；如果后续解冻，可以给 backbone 降一点 lr_mult
        custom_keys={
            'backbone': dict(lr_mult=0.1),
             # 保持 Norm 和 Bias 不进行权重衰减 (标准做法)
            'norm': dict(decay_mult=0.0),
            'bias': dict(decay_mult=0.0),
            'absolute_pos_embed': dict(decay_mult=0.0),
            'relative_position_bias_table': dict(decay_mult=0.0),
        }),
    clip_grad=dict(max_norm=1.0, norm_type=2), # 加上梯度裁剪，防止梯度爆炸
)

param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-6,
        power=0.9,
        begin=0,
        end=20000,
        by_epoch=False)
]
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=2000,
        save_best='mDice',   # 或 'mIoU'
        rule='greater',
        max_keep_ckpts=1
    )
)


# 训练设置
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=2000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
work_dir="/data/tangkun/project/mmsegmentation/work_dirs/Dc1000/dinov3vitsfinetunenewDataScaletest"
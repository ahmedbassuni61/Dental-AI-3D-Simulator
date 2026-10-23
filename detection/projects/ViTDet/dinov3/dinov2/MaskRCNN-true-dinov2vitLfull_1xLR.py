_base_ = [
    '../../../../configs/_base_/models/mask-rcnn_r50_fpn.py',
    # 'cascade-mask-rcnn_r50_fpn.py',
    '../../../../configs/_base_/default_runtime.py',
    '../../../../configs/_base_/schedules/schedule_1x.py',
    '../../../../configs/_base_/datasets/coco_instance.py',
]

# =======================
# model settings
# =======================
model = dict(
    type='MaskRCNN',
     data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_mask=True,
        pad_size_divisor=14),
    # --------- 替换成 DINOv2 Backbone ---------
    backbone=dict(
        _delete_=True,
        type='DINOv2Backbone',          # 你在 mmdet/models/backbones/dinov2.py 里注册的类名
        repo_or_dir='/NAS/tangkun/dinoOfficial/dinov2/dinov2',
        model_name='dinov2_vitl14',     # dinov2_vits14 / vitb14 / vitl14 / vitg14

        # DINOv2Backbone 里面我们已经把 get_intermediate_layers 的输出
        # 变成了 4 个 feature map，并插值到 stride [4, 8, 16, 32]
        out_indices=(7,11, 16, 23),      # 使用哪些 transformer layer 的特征
        out_channels=256,               # 对齐到 FPN 统一 256 通道

        frozen=False,                   # ⭐ 不冻结主干，一起训练
        fp16=False,                     # 显存不紧张可以先关着，有需要再开

        # 使用本地预训练权重
        init_cfg=dict(type='Pretrained', checkpoint='/NAS/tangkun/dinoOfficial/dinov2/dinov2_vitl14_pretrain.pth'),
    ),

    # --------- FPN：输入通道都是 256 ---------
    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],   # 对应 backbone 返回的 4 层特征
        out_channels=256,
        num_outs=5,
    ),

    # roi_head、rpn_head 等沿用 r50_fpn 的默认设置即可
    roi_head=dict(
        # 保持原有配置：featmap_strides=[4, 8, 16, 32]
        # 一般在 _base_ 的 mask-rcnn_r50_fpn.py 里已经是这样，就不用改
    ),
)

# =======================
# dataset settings

# data_root = '/data/tangkun/PXray1/pXray/OralXrays-9/datasets/coco/'

backend_args = None

# ==== 训练用 pipeline：固定到 1120 x 1120 ====
# train_pipeline = [
#     dict(type='LoadImageFromFile', backend_args=backend_args),
#     dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
#     dict(
#         type='Resize',
#         scale=(1120, 1120),   # 🔴 固定尺寸 1120 x 1120
#         keep_ratio=False      # 🔴 不保持比例，强制拉成 1120x1120，保证能被 14 整除
#     ),
#     dict(type='RandomFlip', prob=0.5),
#     dict(type='PackDetInputs')
# ]

# # ==== 验证 / 测试用 pipeline：同样固定到 1120 x 1120 ====
# test_pipeline = [
#     dict(type='LoadImageFromFile', backend_args=backend_args),
#     dict(
#         type='Resize',
#         scale=(1120, 1120),
#         keep_ratio=False
#     ),
#     dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
#     dict(
#         type='PackDetInputs',
#         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
#                    'scale_factor'))
# ]

dataset_type = 'CocoDataset'
data_root = '/data/tangkun/pXray/DENTEX/training_data/quadrant-enumeration-disease/'

backend_args = None
# find_unused_parameters = True

# ================== Pipelines ==================
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]
metainfo = {
    'classes': (
        'Impacted',
        'Caries',
        'Periapical Lesion',
        'Deep Caries',
       
    ),
    'palette': [
        (220, 20, 60),     #         'Impacted',
        (119, 11, 32),     # Caries
        (0, 0, 255),       # Periapical
        (0, 255, 0),       # Deep Caries

    ]
}

train_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_train2017.json',
        data_prefix=dict(img='images/train2017/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        backend_args=backend_args)
)

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img='images/val2017/'),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args)
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val2017.json',
    metric=['bbox', 'segm'],
    format_only=False,
    backend_args=backend_args)

test_evaluator = val_evaluator

# =======================
# 训练相关
# =======================

# find_unused_parameters = True
base_lr = 3e-4
max_epochs = 12

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1,
)
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=base_lr,          
    weight_decay=0.05,
    betas=(0.9, 0.999),
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=optimizer,
    paramwise_cfg=dict(
        custom_keys={
            # ⭐ 主干不冻结策略：
            # 给 backbone 设置较小的学习率倍率 (0.1 ~ 0.5)
            # 这样 Head 跑得快 (1.0)，Backbone 微调得慢 (0.1 * base_lr)
            'backbone': dict(lr_mult=0.1),

            # 保持 Norm 和 Bias 不进行权重衰减 (标准做法)
            'norm': dict(decay_mult=0.0),
            'bias': dict(decay_mult=0.0),
            'absolute_pos_embed': dict(decay_mult=0.0),
            'relative_position_bias_table': dict(decay_mult=0.0),
        }
    ),
    # 梯度裁剪防止梯度爆炸，这对 ViT 训练很重要
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

# ================== LR schedule ==================
# 使用 Cosine Annealing 策略，带 Warmup
param_scheduler = [
    # 1. Warmup: 前 1 个 epoch (或更短) 线性增加学习率，防止冷启动不稳定
    dict(
        type='LinearLR',
        start_factor=1e-3,
        by_epoch=True,
        begin=0,
        end=1,
        convert_to_iter_based=True
    ),
    # 2. Main Schedule: 余弦退火，从第 1 个 epoch 到结束
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-6, # 最小学习率
        by_epoch=True,
        begin=1,
        end=max_epochs,
    )
]
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,                  # 每隔 1 个 epoch 保存一次常规权重
        max_keep_ckpts=1,            # 最多保留最近 3 个常规权重（节省空间）
        save_best='coco/bbox_mAP',   # 监控指标：'coco/bbox_mAP' 或 'coco/segm_mAP'
        rule='greater'               # 规则：指标越大越好
    )
)

work_dir="/data/tangkun/project/dinov3/mmdetection/work_dirs/dinov3dentex/dinov2vitlfinetune"

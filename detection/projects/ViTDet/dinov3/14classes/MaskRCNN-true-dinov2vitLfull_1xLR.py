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
        pretrained="/NAS/tangkun/dinoOfficial/dinov2/dinov2_vitl14_pretrain.pth",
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
        bbox_head=dict(num_classes=14),
        mask_head=dict(num_classes=14),
        # 保持原有配置：featmap_strides=[4, 8, 16, 32]
        # 一般在 _base_ 的 mask-rcnn_r50_fpn.py 里已经是这样，就不用改
    ),
)

# =======================
# dataset settings
# =======================
dataset_type = 'CocoDataset'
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
data_root = '/data/tangkun/PXray1/pXray/panoramic_radiography_yolo_dataset/unzipped_content/'


backend_args = None
metainfo = {
    'classes': (
        "Implant",
        "Prosthetic restoration",
        "Obturation",
        "Endodontic treatment",
        "Orthodontic device",
        "Surgical device",        # Low risk
        "Carious lesion",
        "Bone resorbtion",
        "Impacted tooth",
        "Apical surgery",         # Medium risk
        "Apical periodontitis",
        "Root fragment",
        "Furcation lesion",
        "Root resorption",        # High risk
    ),
    'palette': [
        # ===== Low risk（颜色偏浅、冷色系）=====
        (176, 224, 230),  # Implant               - light steel blue
        (152, 251, 152),  # Prosthetic restoration - pale green
        (144, 238, 144),  # Obturation            - light green
        (135, 206, 250),  # Endodontic treatment  - light sky blue
        (102, 205, 170),  # Orthodontic device    - medium aquamarine
        (70,  130, 180),  # Surgical device       - steel blue

        # ===== Medium risk（偏暖色、稍深）=====
        (255, 215,   0),  # Carious lesion        - gold
        (255, 165,   0),  # Bone resorbtion       - orange
        (255, 127,  80),  # Impacted tooth        - coral
        (255,  99,  71),  # Apical surgery        - tomato

        # ===== High risk（红/紫，明显更深）=====
        (220,  20,  60),  # Apical periodontitis  - crimson
        (178,  34,  34),  # Root fragment         - firebrick
        (128,   0,   0),  # Furcation lesion      - maroon
        (75,    0, 130),  # Root resorption       - indigo
    ]
}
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
find_unused_parameters=True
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
        ann_file='instances_train2017.json',
        data_prefix=dict(img='train/images'),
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
        ann_file='instances_val2017.json',
        data_prefix=dict(img='valid/images'),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args)
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'instances_val2017.json',
    metric=['bbox', 'segm'],
    format_only=False,
    backend_args=backend_args)

test_evaluator = val_evaluator


# =======================
# 训练相关
# =======================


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

work_dir="/data/tangkun/project/dinov3/mmdetection/work_dirs/dinov3fourClasses/dinov2vitLfinetune"

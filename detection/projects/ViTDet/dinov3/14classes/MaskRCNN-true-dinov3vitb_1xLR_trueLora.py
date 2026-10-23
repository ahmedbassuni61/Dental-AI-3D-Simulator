_base_ = [
    '../../../../configs/_base_/models/mask-rcnn_r50_fpn.py',
    # 'cascade-mask-rcnn_r50_fpn.py',
    '../../../../configs/_base_/default_runtime.py',
    '../../../../configs/_base_/schedules/schedule_1x.py',
    '../../../../configs/_base_/datasets/coco_instance.py',
]

custom_imports = dict(
    imports=['mmdet.models.backbones.dinov3_lora'],
    allow_failed_imports=False)

# ================== Model ==================
model = dict(
    type='MaskRCNN',

    backbone=dict(
        _delete_=True,
        type='DINOv3Backbonelora',   # 你的 dinov3_lora.py 里注册的类名
        model_name='dinov3_vitb16',
        pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
        out_indices=(3, 6, 9, 11),
        frozen=True,   # 关键：冻结 base，只训 LoRA（以及 neck/head）
        fp16=False,
        fpn=True,      # 你的 backbone 内部会输出 4 个特征

        # LoRA 配置（按你实现的字段名来）
        lora=dict(
            r=8,
            alpha=16,
            dropout=0.05,
            target_keywords=['qkv', 'proj', 'fc1', 'fc2'],
        ),
    ),
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),
    neck=dict(
        type='FPN',
        in_channels=[768, 768, 768, 768],  # vitl16 embed_dim=1024（你的 backbone 输出就是 embed_dim）
        out_channels=256,
        num_outs=5,
    ),

     roi_head=dict(
        bbox_head=dict(num_classes=14),
        mask_head=dict(num_classes=14),
        # 这里沿用 base 里的 Mask R-CNN 配置即可
        # 只要保证 featmap_strides = [4, 8, 16, 32] 与 FPN 对齐
    ),
)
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
train_dataloader = dict(
    batch_size=2,
    num_workers=2,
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
    batch_size=2,
    num_workers=2,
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

# ================== Optimizer (LoRA-only friendly) ==================
# 只训练：LoRA 参数 + neck(FPN) + roi_head
# LoRA 参数一般 decay=0 更稳；其余保持常规 decay
optim_wrapper = dict(
    _delete_=True,
    type='AmpOptimWrapper',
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


# ================== LR schedule / Train loop ==================
max_epochs = 12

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
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)

# ================== Runtime ==================
work_dir = "/data/tangkun/project/dinov3/mmdetection/work_dirs/lora/FourteenClassvitb16_lora_tokencorr_light10epoch"

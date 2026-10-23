_base_ = [
    '../../../../configs/_base_/models/mask-rcnn_r50_fpn.py',
    # '../../../configs/_base_/models/cascade-mask-rcnn_r50_fpn.py',
    '../../../../configs/_base_/default_runtime.py',
    '../../../../configs/_base_/schedules/schedule_1x.py',
    '../../../../configs/_base_/datasets/coco_instance.py',
]


# ================== Model ==================
model = dict(
    type='MaskRCNN',
    # 原始 ResNet50 配置在 base 里，这里整体替换成 DINOv3
    # backbone=dict(
    #     _delete_=True,
    #     repo_or_dir="/data/tangkun/project/DEIMv2/dinov3/",
    #     type='DINOv3Backbone',
    #     model_name='dinov3_vits16',          # 或你自己repo中的名字
    #     pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",  # ✅ 加载你的预训练权重
    #     out_indices=(3,6,9,11),   
    #     #(7, 11, 15, 23),
    #     #(2,5,8,11),         # 四个层输出给FPN
    #     frozen=False,
    #     fp16=False,
    #     fpn=True
    # ),
     backbone=dict(
        _delete_=True,
        repo_or_dir="/data/tangkun/project/DEIMv2/dinov3/",
        type='DINOv3STAs',
        model_name='dinov3_vitb16',          # 或你自己repo中的名字
        pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
        #"/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",  # ✅ 加载你的预训练权重
        out_indices=(3, 6, 9, 11),   
        patch_size=16,
        out_channels=256,
        #(7, 11, 15, 23),
        #(2,5,8,11),         # 四个层输出给FPN
        frozen=True,
        fp16=False,
    ),
    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],  # 对应 DINOv3STAs1 输出
        out_channels=256,
        num_outs=5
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

# Example to use different file client
# Method 1: simply set the data root and let the file I/O module
# automatically infer from prefix (not support LMDB and Memcache yet)

# data_root = 's3://openmmlab/datasets/detection/coco/'

# Method 2: Use `backend_args`, `file_client_args` in versions before 3.0.0rc6
# backend_args = dict(
#     backend='petrel',
#     path_mapping=dict({
#         './data/': 's3://openmmlab/datasets/detection/',
#         'data/': 's3://openmmlab/datasets/detection/'
#     }))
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
    batch_size=4,
    num_workers=4,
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
    batch_size=4,
    num_workers=4,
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
find_unused_parameters = True
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=6e-4,                 # 全局学习率
    betas=(0.9, 0.999),
    weight_decay=0.01,
)

optim_wrapper = dict(
    optimizer=optimizer,
    paramwise_cfg=dict(
        custom_keys={
            # ❌ backbone 已被冻结，不需要学习率，也不需要 decay
            # 写出来反而可能让你误解
            # 'backbone': dict(lr_mult=0.1),

            # 检测头的 norm / bias 做更稳定的优化
            'norm': dict(decay_mult=0.0),
            'bn':   dict(decay_mult=0.0),
            'bias': dict(decay_mult=0.0),
        }
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

# ==== 学习率调度（与主干冻结相兼容）====
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-4,
        by_epoch=False,
        begin=0,
        end=1500,
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-5,
        by_epoch=True,
        begin=0,
        end=12,
    ),
]

max_epochs = 12
train_cfg = dict(max_epochs=max_epochs)

work_dir="/NAS/tangkun/dinoanalasiy/dinov3Classes14/vitbfrozen1333"
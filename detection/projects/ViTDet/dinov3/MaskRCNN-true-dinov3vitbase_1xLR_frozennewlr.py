_base_ = [
    '../../../configs/_base_/models/mask-rcnn_r50_fpn.py',
    # '../../../configs/_base_/models/cascade-mask-rcnn_r50_fpn.py',
    '../../../configs/_base_/default_runtime.py',
    '../../../configs/_base_/schedules/schedule_1x.py',
    '../../../configs/_base_/datasets/coco_instance.py',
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
        bbox_head=dict(num_classes=4),
        mask_head=dict(num_classes=4),
        # 这里沿用 base 里的 Mask R-CNN 配置即可
        # 只要保证 featmap_strides = [4, 8, 16, 32] 与 FPN 对齐
    ),
)
dataset_type = 'CocoDataset'
data_root = '/data/tangkun/pXray/DENTEX/training_data/quadrant-enumeration-disease/'

backend_args = None
# find_unused_parameters = True

# ================== Pipelines ==================
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1280, 1280), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1280, 1280), keep_ratio=True),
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
    batch_size=2,
    num_workers=2,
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
    batch_size=4,
    num_workers=4,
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
# ================== Optimizer ==================

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1e-3,
        weight_decay=0.05,
        betas=(0.9, 0.999)
    )
)

# ================== LR schedule ==================
max_epochs = 12


# ================== Hooks (保存最优模型) ==================
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,                  # 每隔 1 个 epoch 保存一次常规权重
        max_keep_ckpts=1,            # 最多保留最近 3 个常规权重（节省空间）
        save_best='coco/bbox_mAP',   # 监控指标：'coco/bbox_mAP' 或 'coco/segm_mAP'
        rule='greater'               # 规则：指标越大越好
    )
)
# ================== Train loop ==================
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1,
)

work_dir="/data/tangkun/project/dinov3/mmdetection/work_dirs/dinov3dentex/vitbfrezon1280"
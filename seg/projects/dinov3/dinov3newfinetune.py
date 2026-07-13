_base_ = [
    'mmseg::_base_/models/upernet_r50.py',
    'mmseg::_base_/default_runtime.py',
]

# ----------------------
# Paths & dataset
# ----------------------
repo_dir = '/data/tangkun/project/dinov3/'
pretrained_path = '/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
data_root = '/data/tangkun/PXray1/pXray/seg_mmseg/Dental_caries/'

dataset_type = 'BaseSegDataset'

# 【修改1】单类别设置：只定义病灶类，背景隐含为0
num_classes = 1
metainfo = dict(classes=('Dental_caries',), palette=[(255, 0, 0)])
img_suffix = '.png'
seg_map_suffix = '.png'

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(1024, 1024), ratio_range=(0.8, 1.2), keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75), # 稍微放宽一点crop比例
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='Pad', size=(1024, 1024), pad_val=dict(img=0, seg=0)),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

model = dict(
    type='EncoderDecoder',
    pretrained=None,
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=0,
        size_divisor=32,
    ),
    backbone=dict(
        _delete_=True,
        type='DINOv3STAs',
        repo_or_dir=repo_dir,
        model_name='dinov3_vits16',
        init_cfg=dict(type='Pretrained', checkpoint=pretrained_path),
        out_indices=(3, 6, 9, 11),
        out_channels=256,
        # 【修改2】必须解冻！否则在X光片上学不到东西
        frozen=False,  
        fp16=False,
    ),
    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],
        out_channels=256,
        num_outs=4,
    ),
    decode_head=dict(
        _delete_=True,
        type='UPerHead',
        in_channels=[256, 256, 256, 256],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=256,
        dropout_ratio=0.1,
        num_classes=num_classes, # 1
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=[
            # 【修改3】核心修改：use_sigmoid=True 且加上 pos_weight=10.0
            # 这会强迫模型关注那些只占图像 1% 面积的病灶
           dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5, loss_weight=1.0),
            dict(type='DiceLoss', use_sigmoid=True, loss_weight=3.0),
        ],
    ),
    auxiliary_head=dict(
        _delete_=True,
        type='FCNHead',
        in_channels=256,
        in_index=3,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=num_classes, # 1
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=[
            # 辅助头同样加权
           dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5, loss_weight=1.0),
            dict(type='DiceLoss', use_sigmoid=True, loss_weight=3.0),
        ],
    ),
    train_cfg=dict(type='EpochBasedTrainLoop', max_epochs=60, val_interval=1),
    test_cfg=dict(mode='slide', crop_size=(512, 512), stride=(341, 341)),
)

# ---- Data loaders ----
train_dataloader = dict(
    batch_size=16,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        data_prefix=dict(img_path='img_dir/train', seg_map_path='ann_dir/train'),
        pipeline=train_pipeline,
    ),
)
val_dataloader = dict(
    batch_size=1, # 验证集建议设为1，方便计算整图指标
    num_workers=4,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        pipeline=test_pipeline,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mDice'])
test_evaluator = val_evaluator

# ---- Optimization ----
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=3e-4, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.0),
            'norm': dict(decay_mult=0.0),
            # 【修改4】骨干网络使用较小的学习率 (主LR的0.1倍)
            # 因为解冻了 backbone，为了防止跑飞，需要减速
            'backbone': dict(lr_mult=0.1), 
        }
    ),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=True, begin=0, end=2),
    dict(type='CosineAnnealingLR', eta_min=1e-5, by_epoch=True, begin=2, end=60),
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=True,
        interval=1,
        max_keep_ckpts=3,
        save_best='mDice',
        rule='greater'
    ),
    # 增加 logger 打印间隔，方便观察 Loss 变化
    logger=dict(type='LoggerHook', interval=50) 
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=60, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

work_dir = "/data/tangkun/project/mmsegmentation/work_dirs/seg_Mutil_center_3class/dinov3_vits/vitsforzen512"
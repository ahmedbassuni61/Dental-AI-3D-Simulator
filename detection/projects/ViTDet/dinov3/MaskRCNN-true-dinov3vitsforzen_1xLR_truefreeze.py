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
    backbone=dict(
        _delete_=True,
        repo_or_dir="/data/tangkun/project/DEIMv2/dinov3/",
        type='DINOv3STAs1',   # 你的自定义 backbone 名字
        model_name='dinov3_vits16',
        pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        out_indices=(3, 6, 9, 11),
        patch_size=16,
        out_channels=256,
        frozen=True,          # ⭐⭐ 完全冻结主干，只训练 neck/head
        fp16=False,
    ),
    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],  # 对应 DINOv3STAs1 输出
        out_channels=256,
        num_outs=5
    ),
    roi_head=dict(
        # 这里沿用 base 里的 Mask R-CNN 配置即可
        # 只要保证 featmap_strides = [4, 8, 16, 32] 与 FPN 对齐
    ),
)

backend_args = None
find_unused_parameters = True

# ================== Pipelines ==================
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1338, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1338, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

# ================== Optimizer ==================
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=3e-4,            # 冻结 backbone 时，这个 lr 主要作用在 FPN + heads 上
    betas=(0.9, 0.999),
    weight_decay=0.05,
)

optim_wrapper = dict(
    optimizer=optimizer,
    paramwise_cfg=dict(
        custom_keys={
            # ⭐ 主干完全冻结：即便 requires_grad=False，这里也显式 lr_mult=0 更清晰
            'backbone': dict(lr_mult=0.0),

            # norm/bias 不加 weight decay
            'backbone.norm': dict(decay_mult=0.0),
            'backbone.ln':   dict(decay_mult=0.0),
            'backbone.bias': dict(decay_mult=0.0),

            'norm': dict(decay_mult=0.0),
            'bn':   dict(decay_mult=0.0),
            'bias': dict(decay_mult=0.0),
        }
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

# ================== LR schedule ==================
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=500,
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-5,
        by_epoch=True,
        begin=0,
        end=12,
    ),
]

# ================== Train loop ==================
max_epochs = 12
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1,
)

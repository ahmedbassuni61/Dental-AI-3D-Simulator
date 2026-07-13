_base_ = [
    '../../../configs/_base_/models/mask-rcnn_r50_fpn.py',
    #cascade-mask-rcnn_r50_fpn.py',
   '../../../configs/_base_/default_runtime.py',
   '../../../configs/_base_/schedules/schedule_1x.py',
     '../../../configs/_base_/datasets/coco_instance.py',
]
#/data/tangkun/project/mmdetection/configs/_base_/models/mask-rcnn_r50_fpn.py
# model settings - 只展示修改部分
model = dict(
    type='MaskRCNN',
    # backbone=dict(
    #     _delete_=True,
    #     type='DINOv3Backbone',
    #     name="dinov3_vits16",
    #     #'dinov3_vitb16',
    #     weights_path="/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    #     #"/data/tangkun/project/dinov3/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",  # 或 None
    #     patch_size=16,
    #     interaction_indexes=(2,5,8,11),
    #     out_channels=256,
    #     finetune_mode='full',
    #     frozen_stages=6,
    # ),
     backbone=dict(
        _delete_=True,
        repo_or_dir="/data/tangkun/project/DEIMv2/dinov3/",
        type='DINOv3STAs1',
        model_name='dinov3_vits16',          # 或你自己repo中的名字
        pretrained="/data/tangkun/project/DEIMv2/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",  # ✅ 加载你的预训练权重
        out_indices=(3, 6, 9, 11),   
        patch_size=16,
        out_channels=256,
        #(7, 11, 15, 23),
        #(2,5,8,11),         # 四个层输出给FPN
        frozen=False,
        fp16=False,
    ),
    neck=dict(
        type='FPN',
        in_channels=[256, 256, 256, 256],
        #in_channels=[384, 384, 384, 384],
        #[768, 768, 768, 768],
        #[1024, 1024, 1024, 1024],  
        # 对应 DINOv3Backbone 输出  in_channels=[768, 768, 768, 768],
        out_channels=256,
        num_outs=5
    ),
    # rpn_head, roi_head 等保持不变（注意 roi_extractor 的 featmap_strides 与 FPN 输出一致）
    roi_head=dict(
         
        # 保持原有配置：featmap_strides=[4,8,16,32]，
    ),
    
)
backend_args = None
find_unused_parameters = True
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]
# ===== Optimizer =====
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=3e-4,                  # ⭐最佳选择（强烈推荐）
    betas=(0.9, 0.999),
    weight_decay=0.05,        # ViT 系列通用更稳定
)

optim_wrapper = dict(
    optimizer=optimizer,
    paramwise_cfg=dict(
        custom_keys={

            # ⭐主干学习率 = 3e-4 * 0.05 = 1.5e-5（经验最佳）
            'backbone': dict(lr_mult=0.05),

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

# ===== LR schedule =====
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,   # warmup to 0.1%
        by_epoch=False,
        begin=0,
        end=500,              # ⭐更稳定，不要 1500
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-5,
        by_epoch=True,
        begin=0,
        end=12,
    ),
]


# ====== Training loop ======
max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)








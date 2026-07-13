'''
Author: kun1166b 10347743+kun1166b@user.noreply.gitee.com
Date: 2025-12-27 19:50:34
LastEditors: kun1166b 10347743+kun1166b@user.noreply.gitee.com
LastEditTime: 2025-12-27 23:39:03
FilePath: \mmsegmentation\projects\dinov3\Impacted_backbones\impacted_upernet_beit_base.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
_base_ = ['../Impacted/dinov3_Impacted_finetune.py']

num_classes = 2
# 应该改为
beit_ckpt = 'https://download.openmmlab.com/mmclassification/v0/beit/beit-base_3rdparty_in1k_20221114-c0a4df23.pth'
norm_cfg = dict(type='BN', requires_grad=True)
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

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    size_divisor=32,   # ✅ 保证不会出现 624 这种奇怪尺寸
    seg_pad_val=255)
model = dict(
    type='EncoderDecoder',
  
    backbone=dict(
        _delete_=True,
        type='BEiT',
        img_size=(512, 512) ,
        patch_size=16,
        in_channels=3,
        embed_dims=768,
        num_layers=12,
        num_heads=12,
        mlp_ratio=4,
        out_indices=(3, 5, 7, 11),
        qv_bias=True,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_cfg=dict(type='LN', eps=1e-6),
        act_cfg=dict(type='GELU'),
        norm_eval=False,
        init_values=0.1,
        init_cfg=dict(type='Pretrained', checkpoint=beit_ckpt) if beit_ckpt else None,
    ),
    neck=dict(_delete_=True, type='Feature2Pyramid', embed_dim=768, rescales=[4, 2, 1, 0.5]),
    decode_head=dict(
        _delete_=True,
        type='UPerHead',
        in_channels=[768, 768, 768, 768],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=384,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),
    auxiliary_head=dict(
        _delete_=True,
        type='FCNHead',
        in_channels=768,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4),
    ),
    train_cfg=dict(),
     # ✅ 关键：val/test 用 slide 推理，让 BEiT 永远只吃 512x512，避免 1024 下 pos_embed/token 崩
    test_cfg=dict(mode='whole'),
    #test_cfg = dict(mode='slide', crop_size=(512,512), stride=(256,256))

)

# optim_wrapper = dict(
#     _delete_=True,
#     optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01),
#     paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1), 'norm': dict(decay_mult=0.0), 'bias': dict(decay_mult=0.0)}),
#     clip_grad=dict(max_norm=1.0, norm_type=2),
# )

optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.5), 'norm': dict(decay_mult=0.0), 'bias': dict(decay_mult=0.0)}),
    clip_grad=dict(max_norm=1.0, norm_type=2), # 加上梯度裁剪，防止梯度爆炸
)

# dict(
#         type='Pad',
#         size=crop_size,
#         pad_val=dict(img=0, seg=255)  # 原来是 pad_val=0, seg_pad_val=255 (报错原因)
#     ),
# 定义固定的输入尺寸
data_root = '/data/tangkun/pXray/Multi-center Dataset for 3/segmentation/Impacted teeth'

# =========================================================
# 数据集设定：二分类语义分割（背景 / Impacted_teeth）
# =========================================================
dataset_type = 'DentalImpactedDataset'   # ⭐ 用 SegDataset，而不是 CustomDataset
input_size = (512, 512)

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
find_unused_parameters=True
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
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=2000)
work_dir = '/data/tangkun/project/mmsegmentation/work_dirs/dinov3_Impacted_backbones/upernet_beit_base'




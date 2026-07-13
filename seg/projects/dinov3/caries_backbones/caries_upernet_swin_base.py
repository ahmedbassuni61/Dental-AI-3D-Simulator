_base_ = ['../dc1000/dinov3_vitsCaries_finetune.py']

num_classes = 2

# ✅ Swin-Base IN1K 官方权重（如 key 不匹配，下面给你转换命令）
swin_b_ckpt = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth'  # Swin-B-IN1K :contentReference[oaicite:1]{index=1}

norm_cfg = dict(type='SyncBN', requires_grad=True)
backbone_norm_cfg = dict(type='LN', requires_grad=True)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=255,
        size_divisor=32,
    ),
    backbone=dict(
        _delete_=True,
        type='SwinTransformer',
        pretrain_img_size=224,

        # ✅ Swin-Base 关键：embed_dims=128, heads=[4,8,16,32]
        embed_dims=128,
        patch_size=4,
        window_size=7,
        mlp_ratio=4,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],

        strides=(4, 2, 2, 2),
        out_indices=(0, 1, 2, 3),
        qkv_bias=True,
        qk_scale=None,
        patch_norm=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.3,
        use_abs_pos_embed=False,
        act_cfg=dict(type='GELU'),
        norm_cfg=backbone_norm_cfg,
        init_cfg=dict(type='Pretrained', checkpoint=swin_b_ckpt) if swin_b_ckpt else None,
    ),
    neck=None,
    decode_head=dict(
        _delete_=True,
        type='UPerHead',

        # ✅ Swin-B stages channel = [128,256,512,1024]
        in_channels=[128, 256, 512, 1024],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=256,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),
    auxiliary_head=dict(
        _delete_=True,
        type='FCNHead',

        # ✅ 取 stage3 (index=2) => 512
        in_channels=512,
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
    test_cfg=dict(mode='whole'),

)



optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1), 'norm': dict(decay_mult=0.0), 'bias': dict(decay_mult=0.0)}),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

work_dir = '/data/tangkun/project/mmsegmentation/work_dirs/dinov3_caries_backbones/upernet_swin_base'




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



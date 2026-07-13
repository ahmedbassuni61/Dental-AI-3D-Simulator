'''
Author: kun1166b 10347743+kun1166b@user.noreply.gitee.com
Date: 2025-12-27 19:50:34
LastEditors: kun1166b 10347743+kun1166b@user.noreply.gitee.com
LastEditTime: 2025-12-27 23:39:03
FilePath: \mmsegmentation\projects\dinov3\Impacted_backbones\impacted_upernet_beit_base.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
_base_ = ['../dc1000/dinov3_vitsCaries_finetune.py']

num_classes = 2
beit_ckpt =  checkpoint='https://download.openmmlab.com/mmclassification/v0/beit/beit-base_3rdparty_in1k_20221114-c0a4df23.pth' # optional: set to a BEiT-B checkpoint
norm_cfg = dict(type='SyncBN', requires_grad=True)
data_preprocessor=dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=32)
model = dict(
    type='EncoderDecoder',
    backbone=dict(
        _delete_=True,
        type='BEiT',
        img_size=(384, 384),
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
    test_cfg=dict(mode='whole'),
   
)

optim_wrapper = dict(
    _delete_=True,
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1), 'norm': dict(decay_mult=0.0), 'bias': dict(decay_mult=0.0)}),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

work_dir = '/data/tangkun/project/mmsegmentation/work_dirs/dinov3_caries_backbones/upernet_beit_base'

# ???????????????? split ??????
data_root = "/data/tangkun/pXray/DC1000_dataset/"

# =========================================================
# ???????????????? / Impacted_teeth?
# =========================================================
dataset_type = 'DentalCariesDataset'   # ? ? SegDataset???? CustomDataset
metainfo = dict(
    classes=('background', 'caries'),
    palette=[(0, 0, 0), (255, 255, 255)]
)
input_size = (384, 384)   # ??????????????
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    
    # --- [???? START] ---
    # ??? RandomResize ? keep_ratio=True ????????? (? 544x640 -> 1361 tokens)
    # ???? Resize ? 640x640?keep_ratio=False ?????????????????
    dict(type='Resize', scale=input_size, keep_ratio=False), 
    # --- [???? END] ---
    
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    # ??????????????? Slide Inference (????)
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
        reduce_zero_label=False,   # ??=0, ?????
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

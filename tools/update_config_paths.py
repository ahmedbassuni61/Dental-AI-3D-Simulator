from pathlib import Path

p = Path("detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py")
content = p.read_text(encoding="utf-8")

# Define clean_coco paths at top
paths_section_old = """dataset_root = '/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'
dinov3_repo = '/kaggle/working/dinov3'
pretrained_ckpt = '/kaggle/working/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'"""

paths_section_new = """dataset_root = '/kaggle/input/datasets/ahmedbassuni/caries-dataset/Benchmarking Dataset'
dinov3_repo = '/kaggle/working/dinov3'
pretrained_ckpt = '/kaggle/working/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
clean_coco = '/kaggle/working/caries_coco'

train_ann = clean_coco + '/train.json'
val_ann = clean_coco + '/valid.json'
test_ann = clean_coco + '/test.json'"""

content = content.replace(paths_section_old, paths_section_new)

# Update dataloaders
loaders_old = """    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=dataset_root,
        ann_file='train/coco/train.json',
        data_prefix=dict(img='train/images/'),
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=dataset_root,
        ann_file='valid/coco/valid.json',
        data_prefix=dict(img='valid/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=dataset_root,
        ann_file='test/coco/test.json',
        data_prefix=dict(img='test/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(
    type='CocoMetric',
    ann_file=dataset_root + '/valid/coco/valid.json',
    metric=['bbox'],
    format_only=False,
)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=dataset_root + '/test/coco/test.json',
    metric=['bbox'],
    format_only=False,
)"""

loaders_new = """    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root='',
        ann_file=train_ann,
        data_prefix=dict(img=dataset_root + '/train/images/'),
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root='',
        ann_file=val_ann,
        data_prefix=dict(img=dataset_root + '/valid/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root='',
        ann_file=test_ann,
        data_prefix=dict(img=dataset_root + '/test/images/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(
    type='CocoMetric',
    ann_file=val_ann,
    metric=['bbox'],
    format_only=False,
)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=test_ann,
    metric=['bbox'],
    format_only=False,
)"""

content = content.replace(loaders_old, loaders_new)
p.write_text(content, encoding="utf-8")
print("Updated zenodo_caries_dinov3b_fasterrcnn.py successfully!")

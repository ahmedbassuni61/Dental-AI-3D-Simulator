from pathlib import Path

target_file = Path("detection/tools/train.py")
content = target_file.read_text(encoding="utf-8")

sanitizer_func = '''

def _sanitize_cfg_annotations(cfg):
    """Auto-detect and fix Zenodo caries dataset where 'ignore' is stored as string '0',
    which Python evaluates as True, causing MMDetection to skip all annotations.
    """
    import json
    from pathlib import Path

    cache_dir = Path("/kaggle/working/caries_coco")
    cache_dir.mkdir(parents=True, exist_ok=True)

    loaders = [
        ('train', getattr(cfg, 'train_dataloader', None)),
        ('val', getattr(cfg, 'val_dataloader', None)),
        ('test', getattr(cfg, 'test_dataloader', None)),
    ]

    for name, loader in loaders:
        if not loader or 'dataset' not in loader:
            continue
        ds_cfg = loader.dataset
        data_root = ds_cfg.get('data_root', '')
        ann_file = ds_cfg.get('ann_file', '')
        if not ann_file:
            continue

        full_ann_path = Path(data_root) / ann_file if not Path(ann_file).is_absolute() else Path(ann_file)
        if not full_ann_path.exists():
            continue

        dest_json = cache_dir / f"{name}_clean.json"
        needs_fix = False
        try:
            with open(full_ann_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            fixed_count = 0
            for ann in data.get('annotations', []):
                if 'ignore' in ann and (isinstance(ann['ignore'], str) or ann['ignore'] == '0'):
                    ann['ignore'] = int(ann['ignore'])
                    fixed_count += 1
                if 'iscrowd' in ann and isinstance(ann['iscrowd'], str):
                    ann['iscrowd'] = int(ann['iscrowd'])
            if fixed_count > 0:
                needs_fix = True
                with open(dest_json, 'w', encoding='utf-8') as f:
                    json.dump(data, f)
                print(f"[Dataset Sanitizer] ✅ Fixed {fixed_count} annotations in {name} split -> {dest_json}")
        except Exception as e:
            print(f"[Dataset Sanitizer] Notice: {e}")

        if needs_fix and dest_json.exists():
            img_prefix = ds_cfg.get('data_prefix', {}).get('img', '')
            abs_img_dir = Path(data_root) / img_prefix if not Path(img_prefix).is_absolute() else Path(img_prefix)
            ds_cfg.data_root = ''
            ds_cfg.ann_file = dest_json.as_posix()
            ds_cfg.data_prefix = dict(img=abs_img_dir.as_posix() + '/')

            evaluator = getattr(cfg, f"{name}_evaluator", None)
            if evaluator and 'ann_file' in evaluator:
                evaluator.ann_file = dest_json.as_posix()
'''

if "_sanitize_cfg_annotations" not in content:
    content = content.replace("def main():", sanitizer_func + "\ndef main():")
    content = content.replace("if args.cfg_options is not None:\n        cfg.merge_from_dict(args.cfg_options)",
                              "if args.cfg_options is not None:\n        cfg.merge_from_dict(args.cfg_options)\n\n    # Auto-sanitize dataset annotations (fixes 'ignore': '0' string bug)\n    _sanitize_cfg_annotations(cfg)")
    target_file.write_text(content, encoding="utf-8")
    print("Injected sanitizer into train.py successfully!")
else:
    print("Sanitizer already present in train.py")

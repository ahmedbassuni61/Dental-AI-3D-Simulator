#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将多标签 txt（每行：相对路径 label1 label2 ...）转换为 OpenMMLab 2.0 格式 json。
"""
import json
from pathlib import Path

def convert(txt_path: Path, out_json: Path, classes=None):
    data_root = txt_path.parent.parent  # assume annotations/train.txt -> root/annotations/..
    data_list = []
    with txt_path.open('r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            img_path = parts[0]
            labels = list({int(x) for x in parts[1:]})
            data_list.append({'img_path': img_path, 'gt_label': labels})
    payload = dict(metainfo=dict(classes=classes or None), data_list=data_list)
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    print(f'wrote {out_json} with {len(data_list)} samples')


if __name__ == "__main__":
    root = Path("/data/tangkun/pXray/kouneiZhao/nineclass/coco/annotations/")
    convert(root / "train.txt", root / "train.json")
    convert(root / "val.txt", root / "val.json")

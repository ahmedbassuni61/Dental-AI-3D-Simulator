
import json
from pathlib import Path

# 路径配置
root = Path("/data/tangkun/pXray/kouneiZhao/nineclass/coco/annotations/")
train_ann = root / "instances_train2017.json"
val_ann   = root / "instances_val2017.json"

def coco_to_txt(ann_path, out_txt):
    data = json.loads(ann_path.read_text())
    # 将 coco category_id 映射到连续 0..N-1
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(data["categories"])}
    # 每张图的多标签集合
    img_labels = {img["id"]: set() for img in data["images"]}
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        if img_id in img_labels:
            img_labels[img_id].add(cat_id_to_idx[cat_id])
    # 写入 txt，使用相对路径（train2017/xxx.jpg）
    with out_txt.open("w", encoding="utf-8") as f:
        for img in data["images"]:
            rel_path = f"{Path(img['file_name']).as_posix()}"
            labels = sorted(img_labels[img["id"]])
            # 若无标注，可跳过或写空标签，这里跳过
            if not labels:
                continue
            f.write(rel_path + " " + " ".join(map(str, labels)) + "\n")
    print(f"wrote {out_txt}")

coco_to_txt(train_ann, train_ann.parent / "train.txt")
coco_to_txt(val_ann,   val_ann.parent / "val.txt")


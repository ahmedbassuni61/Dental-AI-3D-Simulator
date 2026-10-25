from pathlib import Path

target_file = Path("detection/tools/train.py")
content = target_file.read_text(encoding="utf-8")

content = content.replace('cache_dir = Path("/kaggle/working/caries_coco")',
                          'cache_dir = Path("/kaggle/working/caries_coco") if Path("/kaggle").exists() else Path("./work_dirs/caries_coco")')

target_file.write_text(content, encoding="utf-8")
print("Updated cache_dir logic in train.py")

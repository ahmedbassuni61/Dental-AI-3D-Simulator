from pathlib import Path

target = Path("detection/tools/train.py")
text = target.read_text(encoding="utf-8")

old_str = """            evaluator = getattr(cfg, f"{name}_evaluator", None)
            if evaluator and 'ann_file' in evaluator:
                evaluator.ann_file = dest_json.as_posix()"""

new_str = """            for ek in [f"{name}_evaluator", "val_evaluator" if name == "val" else None]:
                if not ek:
                    continue
                evaluator = getattr(cfg, ek, None)
                if evaluator:
                    try:
                        evaluator['ann_file'] = dest_json.as_posix()
                    except Exception:
                        pass
                    try:
                        evaluator.ann_file = dest_json.as_posix()
                    except Exception:
                        pass"""

text = text.replace(old_str, new_str)
target.write_text(text, encoding="utf-8")
print("Updated evaluator ann_file assignment in train.py")

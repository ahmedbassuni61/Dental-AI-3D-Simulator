import json
from pathlib import Path

nb_path = Path(r"c:\Users\AHMED BASSUNI\Downloads\yolo-sam (1).ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    full_text = "".join(cell.get("source", []))
    if "results.save_dir" in full_text:
        lines = full_text.splitlines(keepends=True)
        new_lines = []
        for l in lines:
            if "results.save_dir" in l:
                new_lines.append('save_dir = getattr(results, "save_dir", None) or (results.get("save_dir") if isinstance(results, dict) else None) or getattr(model.trainer, "save_dir", RUN_DIR)\n')
                new_lines.append('print(f"✅ Best model checkpoint saved to: {save_dir}")\n')
            else:
                new_lines.append(l)
        cell["source"] = new_lines
        print("Fixed cell in yolo-sam (1).ipynb!")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Saved yolo-sam (1).ipynb successfully!")

import json
from pathlib import Path

files_to_update = [
    Path("dinodent_kaggle_iop_compass.ipynb"),
    Path("dinodent.ipynb"),
    Path(r"c:\Users\AHMED BASSUNI\Downloads\yolo-sam (1).ipynb"),
]

for p in Path(r"c:\Users\AHMED BASSUNI\Downloads").glob("*.ipynb"):
    if p not in files_to_update:
        files_to_update.append(p)

for nb_path in files_to_update:
    if not nb_path.exists():
        continue
    try:
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        changed = False
        for cell in nb.get("cells", []):
            lines = cell.get("source", [])
            new_lines = []
            for line in lines:
                if "results.save_dir" in line:
                    new_lines.append('save_dir = getattr(results, "save_dir", None) or (results.get("save_dir") if isinstance(results, dict) else None) or getattr(model.trainer, "save_dir", RUN_DIR)\n')
                    new_lines.append('print(f"✅ Best model checkpoint saved to: {save_dir}")\n')
                    changed = True
                else:
                    new_lines.append(line)
            cell["source"] = new_lines
        if changed:
            with open(nb_path, "w", encoding="utf-8") as f:
                json.dump(nb, f, indent=1)
            print(f"Updated: {nb_path}")
    except Exception as e:
        print(f"Error updating {nb_path}: {e}")

import os
import sys

root = "/nfs/slurm/alexgp008"

large_files = []
dir_sizes = {}

for dirpath, dirnames, filenames in os.walk(root):
    # Skip symlinks to avoid traversing /scratch
    if os.path.islink(dirpath):
        continue
    for f in filenames:
        p = os.path.join(dirpath, f)
        if os.path.islink(p):
            continue
        try:
            sz = os.path.getsize(p)
            top = dirpath[len(root):].strip("/").split("/")[0] if dirpath != root else "."
            dir_sizes[top] = dir_sizes.get(top, 0) + sz
            if sz > 20 * 1024 * 1024:  # > 20 MB
                ext = os.path.splitext(f)[1].lower()
                large_files.append((sz, p, ext))
        except Exception:
            pass

print("=== Top Level Breakdown ===")
for k, v in sorted(dir_sizes.items(), key=lambda x: x[1], reverse=True):
    print(f"{k:20s}: {v / (1024**3):6.2f} GB")

print("\n=== Large Files (>20MB) ===")
large_files.sort(key=lambda x: x[0], reverse=True)
for sz, p, ext in large_files[:40]:
    rel = os.path.relpath(p, root)
    print(f"{sz / (1024**2):7.1f} MB | {rel}")

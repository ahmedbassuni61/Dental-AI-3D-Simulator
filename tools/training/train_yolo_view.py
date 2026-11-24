#!/usr/bin/env python3
"""Forwarding shim for single-view YOLO baseline training script.

Canonical location: src/dinodental/models/yolo/train_view_baseline.py
"""
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from dinodental.models.yolo.train_view_baseline import main

if __name__ == "__main__":
    main()

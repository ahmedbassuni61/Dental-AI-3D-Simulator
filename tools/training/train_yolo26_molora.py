#!/usr/bin/env python3
"""Forwarding shim for Stage 1 YOLO26-MoLoRA training script.

Canonical location: src/dinodental/models/yolo/train_stage1.py
"""
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from dinodental.models.yolo.train_stage1 import main

if __name__ == "__main__":
    main()

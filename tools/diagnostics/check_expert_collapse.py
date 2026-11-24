#!/usr/bin/env python3
"""Forwarding shim for expert collapse diagnostic.

Canonical location: src/dinodental/models/yolo/diagnostics/check_expert_collapse.py
"""
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from dinodental.models.yolo.diagnostics.check_expert_collapse import check_checkpoint

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Check expert collapse in MoE checkpoints")
    parser.add_argument("checkpoint", nargs="?", default="weights/molora/best.pt", help="Path to checkpoint")
    args = parser.parse_args()
    check_checkpoint(args.checkpoint)

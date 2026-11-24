"""Backward-compatibility facade redirecting dinodental to src."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"

for _p in [str(_SRC_DIR), str(_SRC_DIR / "detection"), str(_REPO_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import src

# Ensure dinodental in sys.modules points to src
sys.modules["dinodental"] = src
__path__ = [str(_SRC_DIR)]

# Expose all symbols from src
for _k, _v in src.__dict__.items():
    if not _k.startswith("__") or _k in ("__version__", "__all__"):
        globals()[_k] = _v

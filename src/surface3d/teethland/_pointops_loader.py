"""Collision-free loader for the 3DTeethLand compiled CUDA `pointops` extension.

Both 3DTeethSAM (via site-packages `pointops`) and 3DTeethLand (which defines
`ballQuery`, `farthestPointSampling`, `kNNQuery`, `stratifiedQueryKeyPairs`,
and CRPE attention kernels) compile an extension module named `pointops`.
Loading the 3DTeethLand `.so` directly by path via `ExtensionFileLoader` while
restoring `sys.modules["pointops"]` allows both models to coexist cleanly in
the same Python process.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

logger = logging.getLogger("dinodental.surface3d.teethland.pointops")

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_CACHED_MOD: types.ModuleType | None = None
_LOAD_ATTEMPTED: bool = False


def resolve_teethland_pointops_so() -> Path | None:
    """Locate the precompiled 3DTeethLand `pointops*.so` shared object."""
    candidates: list[Path] = []
    env_val = os.environ.get("DINODENTAL_TEETHLAND_POINTOPS_SO", "").strip()
    if env_val:
        candidates.append(Path(env_val))

    candidates.extend([
        _REPO_ROOT / "models" / "3dteethland",
        Path("/nfs/slurm/alexgp008/bitemark/submission/teethland-pointops"),
    ])

    for cand in candidates:
        if cand.is_file() and cand.name.endswith(".so"):
            return cand
        if cand.is_dir():
            matches = sorted(cand.glob("pointops*.so"))
            if matches:
                return matches[0]
    return None


def load_teethland_pointops() -> types.ModuleType | None:
    """Load and cache the 3DTeethLand `pointops` extension without clobbering `sys.modules['pointops']`."""
    global _CACHED_MOD, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _CACHED_MOD
    _LOAD_ATTEMPTED = True

    import torch  # noqa: F401 - ensure libtorch symbols are loaded before dlopen

    so_path = resolve_teethland_pointops_so()
    if so_path is not None:
        prev_entry = sys.modules.get("pointops", None)
        try:
            # Extension's PyInit_pointops registers under C name "pointops"
            loader = importlib.machinery.ExtensionFileLoader("pointops", str(so_path))
            spec = importlib.util.spec_from_loader("pointops", loader)
            if spec is not None:
                mod = importlib.util.module_from_spec(spec)
                loader.exec_module(mod)
                if hasattr(mod, "ballQuery"):
                    _CACHED_MOD = mod
                    logger.info(f"[TeethLand] Loaded compiled pointops extension: {so_path}")
                    return _CACHED_MOD
        except Exception as exc:
            logger.warning(f"[TeethLand] Failed loading {so_path}: {exc}")
        finally:
            if prev_entry is None:
                sys.modules.pop("pointops", None)
            else:
                sys.modules["pointops"] = prev_entry

    try:
        import pointops as fallback_mod

        if hasattr(fallback_mod, "ballQuery"):
            _CACHED_MOD = fallback_mod
            return _CACHED_MOD
    except ImportError:
        pass

    return None


def has_teethland_pointops() -> bool:
    """Return True if the 3DTeethLand CUDA `pointops` kernels are available."""
    return load_teethland_pointops() is not None


_mod = load_teethland_pointops()
ballQuery = getattr(_mod, "ballQuery", None)
farthestPointSampling = getattr(_mod, "farthestPointSampling", None)
kNNQuery = getattr(_mod, "kNNQuery", None)
stratifiedQueryKeyPairs = getattr(_mod, "stratifiedQueryKeyPairs", None)
attentionLogitsCRPE_forward = getattr(_mod, "attentionLogitsCRPE_forward", None)
attentionLogitsCRPE_backward = getattr(_mod, "attentionLogitsCRPE_backward", None)
aggregateValuesCRPE_forward = getattr(_mod, "aggregateValuesCRPE_forward", None)
aggregateValuesCRPE_backward = getattr(_mod, "aggregateValuesCRPE_backward", None)

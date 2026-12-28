"""Minimal Hugging Face Hub auto-downloader for evaluation & inference."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_HF_REPO = "ahmedbassuni61/Dental-AI-3D-Simulator"


def get_hf_repo(repo_id: Optional[str] = None) -> str:
    return repo_id or os.environ.get("DINODENTAL_HF_REPO", DEFAULT_HF_REPO)


def _find_in_local_hf_cache(repo_id: str, filename: str) -> Optional[Path]:
    """Check local Hugging Face Hub cache without making network requests."""
    fn = filename.replace("\\", "/").lstrip("./")
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=repo_id, filename=fn)
        if isinstance(cached, str) and Path(cached).exists():
            return Path(cached)
    except Exception:
        pass

    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    snap_root = hub_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if snap_root.exists():
        snaps = sorted((p for p in snap_root.iterdir() if p.is_dir()), key=os.path.getmtime, reverse=True)
        for snap in snaps:
            cand = snap / fn
            if cand.exists():
                return cand
    return None


def _candidate_tokens() -> list:
    """Prefer anonymous public download first so an expired HF_TOKEN never breaks public repos."""
    tokens: list = [False]
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("Hugging_face")
    if env_tok:
        tokens.append(env_tok.strip())
    return tokens


def download_checkpoint(
    filename: str,
    repo_id: Optional[str] = None,
    local_candidates: Iterable[str | Path] = (),
    revision: str = "main",
    force_download: bool = False,
) -> Path:
    """Resolve a checkpoint locally, from HF cache, or download automatically from Hugging Face Hub."""
    fn = filename.replace("\\", "/").lstrip("./")
    repo = get_hf_repo(repo_id)

    if not force_download:
        for cand in local_candidates:
            p = Path(cand)
            if p.exists() and p.is_file() and p.stat().st_size > 0:
                return p
        cached = _find_in_local_hf_cache(repo, fn)
        if cached is not None and cached.stat().st_size > 0:
            return cached

    from huggingface_hub import hf_hub_download

    last_err: Optional[Exception] = None
    for tok in _candidate_tokens():
        try:
            dl = hf_hub_download(
                repo_id=repo,
                filename=fn,
                revision=revision,
                token=tok,
                force_download=force_download,
            )
            return Path(dl)
        except Exception as exc:
            last_err = exc

    raise FileNotFoundError(
        f"Failed to resolve '{fn}' locally or from Hugging Face repo '{repo}': {last_err}"
    ) from last_err


def download_templates_dir(
    repo_id: Optional[str] = None,
    revision: str = "main",
) -> Optional[Path]:
    """Download the 3-layer ToothFairy3 template folder from Hugging Face Hub when missing locally."""
    repo = get_hf_repo(repo_id)

    # Check local HF cache first
    cached_meta = _find_in_local_hf_cache(repo, "toothfairy3_templates/templates_meta.json")
    if cached_meta is not None:
        tpl_dir = cached_meta.parent
        if any(tpl_dir.glob("tooth_*_outer.stl")):
            return tpl_dir

    from huggingface_hub import snapshot_download

    for tok in _candidate_tokens():
        try:
            snap_path = Path(
                snapshot_download(
                    repo_id=repo,
                    revision=revision,
                    allow_patterns=["toothfairy3_templates/*"],
                    token=tok,
                )
            )
            tpl_dir = snap_path / "toothfairy3_templates"
            if tpl_dir.exists() and any(tpl_dir.glob("tooth_*_outer.stl")):
                return tpl_dir
        except Exception:
            continue
    return None


def download_view_weights(
    repo_id: Optional[str] = None,
    subfolder: str = "yolo26n_views",
    views: tuple[str, ...] = ("front", "upper", "lower", "right"),
    revision: str = "main",
) -> dict[str, str]:
    """Download optional view-specific YOLO weights from Hugging Face Hub."""
    weights_by_view: dict[str, str] = {}
    for v in views:
        for fn in (f"{subfolder}/best_{v}.pt", f"{subfolder}/{v}/best.pt", f"{subfolder}/{v}.pt"):
            try:
                weights_by_view[v] = str(download_checkpoint(fn, repo_id=repo_id, revision=revision))
                break
            except Exception:
                continue
    return weights_by_view


def download_all_weights(
    repo_id: Optional[str] = None,
    include_3d: bool = True,
    include_templates: bool = True,
) -> dict[str, Path]:
    """Prefetch all 2D (and optionally 3D) inference checkpoints from Hugging Face Hub."""
    targets = [
        "molora/best.pt",
        "sam/mobile_sam.pt",
        "dinov3b_caries/best.pt",
    ]
    if include_3d:
        targets.extend([
            "teethsam_3d/best.pth",
            "sam/sam2.1_hiera_large.pt",
            "teethland/landmarks.ckpt",
        ])

    resolved: dict[str, Path] = {}
    for fn in targets:
        print(f"[HF] Resolving {fn} from {get_hf_repo(repo_id)}...")
        resolved[fn] = download_checkpoint(fn, repo_id=repo_id)

    if include_3d and include_templates:
        print(f"[HF] Resolving toothfairy3_templates/ from {get_hf_repo(repo_id)}...")
        tpl = download_templates_dir(repo_id=repo_id)
        if tpl is not None:
            resolved["toothfairy3_templates"] = tpl
    return resolved


if __name__ == "__main__":
    res = download_all_weights()
    for k, v in res.items():
        print(f"  {k} -> {v}")

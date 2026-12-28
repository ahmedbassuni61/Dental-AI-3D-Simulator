from __future__ import annotations

"""DINOv3-Base Faster R-CNN Caries Detector Wrapper (Zenodo 2-Class Benchmark).

Detects dental caries, distinguishing:
- Class 'd': Deciduous / Primary tooth caries (pediatric dentition)
- Class 'D': Permanent / Secondary tooth caries (adult permanent dentition)
"""


import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class CariesDinoV3Detector:
    """Inference wrapper for DINOv3-Base Faster R-CNN dental caries detector."""

    CLASSES_1 = ["Caries"]
    CLASSES_2 = ["d", "D"]
    CLASSES = CLASSES_1
    PALETTE = [(220, 20, 60), (50, 180, 240)]

    def __init__(
        self,
        config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda:0",
        score_thr: float = 0.25,
        hf_repo: str = "ahmedbassuni61/Dental-AI-3D-Simulator",
        env_python: str | Path | None = None,
    ):
        self.device = device
        self.score_thr = score_thr
        self.hf_repo = hf_repo
        p = Path(__file__).resolve()
        self.repo_root = next(
            (parent for parent in [p] + list(p.parents) if (parent / 'pyproject.toml').exists() or (parent / '.git').exists()),
            p.parents[4],
        )
        self.env_python = self._resolve_env_python(env_python)
        self.config_path = self._resolve_config(config_path)
        self.checkpoint_path = self._resolve_checkpoint(checkpoint_path)
        self.model = None
        self._active_classes: list[str] = list(self.CLASSES_1)
        self._use_subprocess = False

    def _resolve_env_python(self, env_arg: str | Path | None) -> Path:
        if env_arg and Path(env_arg).exists():
            return Path(env_arg)
        candidates = [
            Path.home() / "envs" / "dinodental" / "bin" / "python",
            Path("/opt/conda/envs/dinodental/bin/python"),
            Path("/opt/conda/envs/dinodental/bin/python3"),
        ]
        for c in candidates:
            if c.exists():
                return c
        import sys
        return Path(sys.executable)

    def _resolve_config(self, config_arg: str | Path | None) -> Path:
        if config_arg and Path(config_arg).exists():
            return Path(config_arg)

        candidates = [
            self.repo_root / "src/detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py",
            Path("src/detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"),
            self.repo_root / "detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py",
            Path("detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"),
            Path("/kaggle/working/DinoDental/src/detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"),
            Path("/kaggle/working/DinoDental/detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"),
            Path("/kaggle/working/custom_caries_config.py"),
        ]
        for c in candidates:
            if c.exists():
                return c

        return Path(config_arg or candidates[0])

    def _resolve_hf_token(self) -> str | None:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("Hugging_face")
        if token:
            return token
        secrets_file = Path.home() / ".secrets.env"
        if secrets_file.exists():
            try:
                for line in secrets_file.read_text(encoding="utf-8").splitlines():
                    m = re.match(r'^\s*(?:export\s+)?(HF_TOKEN|Hugging_face)\s*=\s*["\']?([^"\'\s]+)', line)
                    if m and m.group(2):
                        return m.group(2)
            except Exception:
                pass
        try:
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret("Hugging_face") or UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            return None

    def _resolve_checkpoint(self, checkpoint_arg: str | Path | None) -> Path:
        if checkpoint_arg and Path(checkpoint_arg).exists():
            return Path(checkpoint_arg)

        target = str(checkpoint_arg or "")
        # Local search candidates (if not explicitly requesting a different HF file)
        if not target or target == "dinov3b_caries/best.pt":
            for cand in (
                self.repo_root / "weights" / "dinov3_caries" / "best.pt",
                self.repo_root / "models" / "best_caries_1class.pt",
                self.repo_root / "ckpts" / "dinov3b_caries" / "best.pt",
                self.repo_root / "work_dirs" / "dinov3b_caries" / "best.pt",
                Path("/kaggle/working/work_dirs/dinov3b_caries_zenodo/best.pt"),
            ):
                if cand.exists():
                    return cand

        local_candidates = [
            self.repo_root / "work_dirs" / "dinov3b_caries_zenodo",
            Path("/kaggle/working/work_dirs/dinov3b_caries_zenodo"),
            Path("work_dirs/dinov3b_caries_zenodo"),
        ]
        if not target:
            for ldir in local_candidates:
                if ldir.exists():
                    bests = sorted(ldir.glob("best_coco_bbox_mAP_*.pth"), key=os.path.getmtime, reverse=True)
                    if bests:
                        return bests[0]
                    pts = sorted(ldir.glob("best*.pt*"), key=os.path.getmtime, reverse=True)
                    if pts:
                        return pts[0]

        target_norm = target.replace("\\", "/").lstrip("./")

        # Local Hugging Face Hub cache lookup (works offline or when HF_TOKEN is expired)
        def _find_in_hf_cache() -> Path | None:
            cand_names = [target_norm] if target_norm else []
            for default_name in ("caries/best.pt", "dinov3b_caries/best.pt"):
                if default_name not in cand_names:
                    cand_names.append(default_name)
            try:
                from huggingface_hub import try_to_load_from_cache
                for fn in cand_names:
                    cached = try_to_load_from_cache(repo_id=self.hf_repo, filename=fn)
                    if isinstance(cached, str) and Path(cached).exists():
                        return Path(cached)
            except Exception:
                pass
            hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
            snap_root = hub_dir / f"models--{self.hf_repo.replace('/', '--')}" / "snapshots"
            if snap_root.exists():
                snaps = sorted((p for p in snap_root.iterdir() if p.is_dir()), key=os.path.getmtime, reverse=True)
                for snap in snaps:
                    for fn in cand_names:
                        p_cand = snap / fn
                        if p_cand.exists():
                            return p_cand
            return None

        cached_ckpt = _find_in_hf_cache()
        if cached_ckpt is not None:
            print(f"[CariesDinoV3Detector] Using cached Hugging Face weights: {cached_ckpt}")
            return cached_ckpt

        token = self._resolve_hf_token()
        tokens_to_try: list[Any] = [token, False] if token else [False]
        last_err: Exception | None = None
        for tok in tokens_to_try:
            try:
                from huggingface_hub import HfApi, hf_hub_download
                api = HfApi(token=tok)
                files = api.list_repo_files(repo_id=self.hf_repo)

                match = None
                if target_norm:
                    if target_norm in files:
                        match = target_norm
                    elif "/" in target_norm:
                        suffix = f"/{target_norm}"
                        match = next((f for f in files if f == target_norm or f.endswith(suffix)), None)
                    else:
                        match = next((f for f in files if Path(f).name == target_norm), None)

                if not match:
                    def get_epoch_num(fn: str) -> int:
                        m = re.search(r"epoch_(\d+)", fn)
                        return int(m.group(1)) if m else -1

                    if "caries/best.pt" in files:
                        match = "caries/best.pt"
                    elif "dinov3b_caries/best.pt" in files:
                        match = "dinov3b_caries/best.pt"
                    elif "dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth" in files:
                        match = "dinov3b_caries_zenodo/best_coco_bbox_mAP_epoch_12.pth"
                    else:
                        caries_candidates = [
                            f for f in files
                            if ("caries" in f.lower() or "dinov3" in f.lower())
                            and ("best" in f.lower() or f.endswith(".pth") or f.endswith(".pt"))
                        ]
                        match = max(caries_candidates, key=get_epoch_num) if caries_candidates else None

                if match:
                    print(f"[CariesDinoV3Detector] Downloading champion weights from Hugging Face: {self.hf_repo}/{match}...")
                    dl = hf_hub_download(repo_id=self.hf_repo, filename=match, token=tok)
                    return Path(dl)
            except Exception as e:
                last_err = e
                continue

        if last_err is not None:
            print(f"[!] Hugging Face checkpoint resolution notice: {last_err}")

        return Path(checkpoint_arg or "dinov3b_caries/best.pt")

    def _resolve_dinov3_paths(self) -> tuple[str | None, str | None]:
        repo_cands = [
            os.environ.get("DINOV3_PATH"),
            str(self.repo_root / "dinov3"),
            str(Path.home() / "dinov3"),
            "/kaggle/working/dinov3",
        ]
        repo_dir = next((c for c in repo_cands if c and Path(c).exists()), None)

        ckpt_name = "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        ckpt_cands = [
            str(self.repo_root / "ckpts" / ckpt_name),
            str(Path.home() / "ckpts" / ckpt_name),
            f"/kaggle/working/ckpts/{ckpt_name}",
        ]
        pretrained_ckpt = next((c for c in ckpt_cands if Path(c).exists()), None)
        return repo_dir, pretrained_ckpt

    @staticmethod
    def _resolve_active_classes(model: Any) -> list[str]:
        roi_head = getattr(model, "roi_head", None)
        bbox_head = getattr(roi_head, "bbox_head", None) if roi_head is not None else None
        num_classes = getattr(bbox_head, "num_classes", None)
        meta = getattr(model, "dataset_meta", None)
        meta_classes = meta.get("classes") if isinstance(meta, dict) else None
        if meta_classes:
            cls_list = [str(c) for c in meta_classes]
            # MMDetection falls back to 80 COCO classes when checkpoint meta lacks classes.
            if num_classes is None or len(cls_list) == num_classes:
                return cls_list
        if num_classes == 1:
            return list(CariesDinoV3Detector.CLASSES_1)
        if num_classes == 2:
            return list(CariesDinoV3Detector.CLASSES_2)
        return list(CariesDinoV3Detector.CLASSES_1)

    def _ensure_model(self):
        if self.model is not None or self._use_subprocess:
            return

        import glob
        import sys
        for p in (
            str(self.repo_root / "src" / "detection"),
            str(self.repo_root / "detection"),
            str(self.repo_root / "src"),
            str(self.repo_root),
        ):
            if p not in sys.path and Path(p).exists():
                sys.path.insert(0, p)

        dinov3_dir, pretrained_ckpt = self._resolve_dinov3_paths()
        if dinov3_dir:
            os.environ.setdefault("DINOV3_PATH", dinov3_dir)
            if dinov3_dir not in sys.path:
                sys.path.insert(0, dinov3_dir)

        for sp in glob.glob("/opt/conda/envs/dinodental/lib/python*/site-packages"):
            if sp not in sys.path:
                sys.path.append(sp)

        try:
            import torch
            from mmengine.config import Config
            from mmdet.apis import init_detector

            cfg = Config.fromfile(str(self.config_path))
            backbone_cfg = cfg.model.get("backbone", {}) if hasattr(cfg, "model") else {}
            if dinov3_dir and isinstance(backbone_cfg, dict):
                backbone_cfg["repo_or_dir"] = dinov3_dir
            if pretrained_ckpt and isinstance(backbone_cfg, dict):
                backbone_cfg["pretrained"] = pretrained_ckpt

            dev = self.device if torch.cuda.is_available() else "cpu"
            try:
                self.model = init_detector(cfg, str(self.checkpoint_path), device=dev)
            except Exception as load_err:
                from dinodental.utils.hf_hub import download_checkpoint

                print(f"[CariesDinoV3Detector] Local checkpoint load failed ({load_err}); retrying from Hugging Face Hub...")
                self.checkpoint_path = download_checkpoint("dinov3b_caries/best.pt", repo_id=self.hf_repo, force_download=True)
                self.model = init_detector(cfg, str(self.checkpoint_path), device=dev)
            self._active_classes = self._resolve_active_classes(self.model)
            self.model.dataset_meta = {"classes": tuple(self._active_classes)}
            return
        except Exception as e:
            # Fall back to subprocess bridge using conda environment python
            if self.env_python and self.env_python.exists():
                print(f"[*] In-process MMDetection notice: {e}. Switching to Subprocess Bridge ({self.env_python})...")
                self._use_subprocess = True
                return
            raise ImportError(
                f"MMDetection is required for CariesDinoV3Detector inference ({e}) and "
                f"Conda python at {self.env_python} was not found."
            ) from e

    def _predict_via_subprocess(
        self,
        img_bgr: np.ndarray,
        thr: float,
    ) -> list[dict[str, Any]]:
        import json
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_in = Path(tmpdir) / "caries_in.jpg"
            tmp_out = Path(tmpdir) / "caries_preds.json"
            cv2.imwrite(str(tmp_in), img_bgr)

            candidates = [
                Path("/kaggle/working/DinoDental/detection/tools/predict.py"),
                Path("detection/tools/predict.py"),
                Path(__file__).resolve().parent.parent.parent.parent / "detection" / "tools" / "predict.py",
            ]
            predict_script = None
            for c in candidates:
                if c.exists():
                    predict_script = c.resolve()
                    break

            if not predict_script:
                raise FileNotFoundError("Could not find detection/tools/predict.py for subprocess bridge.")

            cmd = [
                str(self.env_python),
                str(predict_script),
                "--image", str(tmp_in),
                "--config", str(self.config_path),
                "--checkpoint", str(self.checkpoint_path),
                "--score-thr", str(thr),
                "--save-json", str(tmp_out),
                "--device", self.device,
            ]

            env = os.environ.copy()
            env["MPLBACKEND"] = "Agg"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            dinov3_dir, _ = self._resolve_dinov3_paths()
            if dinov3_dir:
                env["DINOV3_PATH"] = dinov3_dir
            elif "DINOV3_PATH" not in env:
                env["DINOV3_PATH"] = "/kaggle/working/dinov3"
            repo_det = str(predict_script.parent.parent)
            repo_root = str(predict_script.parent.parent.parent)
            env["PYTHONPATH"] = f"{repo_det}:{repo_root}:{env.get('PYTHONPATH', '')}"

            res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                print(f"[!] Caries Subprocess Error (stderr):\n{res.stderr[-1000:]}")
                raise RuntimeError(f"Caries prediction subprocess failed: {res.stderr}")

            if not tmp_out.exists():
                return []

            with open(tmp_out, "r", encoding="utf-8") as f:
                raw_detections = json.load(f)

            detections: list[dict[str, Any]] = []
            for d in raw_detections:
                c_name = str(d.get("class_name", "Caries"))
                s = float(d.get("score", 0.0))
                if s >= thr:
                    detections.append({
                        "class_name": c_name,
                        "fault_name": self._map_fault_name(c_name),
                        "bbox": [float(x) for x in d.get("bbox", [])],
                        "score": s,
                        "confidence": s,
                    })

            return detections

    @staticmethod
    def _map_fault_name(c_name: str) -> str:
        if c_name == "d":
            return "deciduous_caries"
        if c_name == "D":
            return "permanent_caries"
        return "caries" if "caries" in c_name.lower() else c_name.lower()

    def predict(
        self,
        image: np.ndarray | str | Path,
        score_thr: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run caries detection on an image.

        Returns list of detections with:
            [{'class_name': 'Caries'|'d'|'D', 'fault_name': ..., 'bbox': [x1, y1, x2, y2], 'score': float}, ...]
        """
        self._ensure_model()
        thr = self.score_thr if score_thr is None else score_thr

        if isinstance(image, (str, Path)):
            img_bgr = cv2.imread(str(image))
            if img_bgr is None:
                raise ValueError(f"Could not load image at {image}")
        elif isinstance(image, np.ndarray):
            img_bgr = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        if self._use_subprocess:
            return self._predict_via_subprocess(img_bgr, thr)

        from mmdet.apis import inference_detector
        result = inference_detector(self.model, img_bgr)
        pred = result.pred_instances.cpu().numpy()

        bboxes = pred.bboxes
        scores = pred.scores
        labels = pred.labels

        detections: list[dict[str, Any]] = []
        classes = self._active_classes or self.CLASSES_1
        for box, score, lbl in zip(bboxes, scores, labels):
            s = float(score)
            if s >= thr:
                c_idx = int(lbl)
                c_name = classes[c_idx] if c_idx < len(classes) else f"Class_{c_idx}"
                detections.append({
                    "class_name": c_name,
                    "fault_name": self._map_fault_name(c_name),
                    "bbox": [float(c) for c in box],
                    "score": s,
                    "confidence": s,
                })

        return detections

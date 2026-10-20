#!/usr/bin/env python3
"""Script to generate the turnkey Kaggle/Colab notebook for RF-DETR View FDI Benchmark.

Features:
- Roboflow Detection Transformer (RF-DETR Medium) with Meta DINOv2 vision foundation backbone
- Independent detectors for Front (32 teeth), Upper (16 teeth), Lower (16 teeth)
- Zero Data Leakage: 800 Train / 100 Val / 100 Test patient-disjoint splits
- Isolated Hugging Face synchronization to 'ahmedbassuni61/DinoDental' under 'rfdetr_views/' subfolder
- Live Weights & Biases (W&B) experiment tracking under project 'DinoDental' and group 'rfdetr_views'
- Benchmark evaluation on 100 hold-out test patients
- Interactive UI with promptable SAM-B ('sam_b.pt') and dynamic 45-degree tilted FDI label overlay
"""

import json
from pathlib import Path

cells = []


def add_md(text: str):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    })


def add_code(text: str):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().split("\n")]
    })


# -------------------------------------------------------------
# Cell 0: Header Markdown
# -------------------------------------------------------------
add_md('''# DinoDental: 4-View RF-DETR (DINOv2 Foundation Backbone) FDI Benchmark + SAM-B
### Transformer Dental Detection: RF-DETR Medium + Promptable SAM-B (`sam_b.pt`) on Dual GPUs

This turnkey notebook trains the complete **RF-DETR (Roboflow Detection Transformer)** pipeline on **Tesla T4 GPUs**:
1. **DINOv2 Foundation Vision Transformer**: Leverages Meta's self-supervised DINOv2 backbone with a deformable attention decoder for ultra-high accuracy small-tooth landmark detection.
2. **View-Specific Detection**: Independent models for `Front` (full 32 permanent teeth), `Upper` (16 maxillary classes), and `Lower` (16 mandibular classes).
3. **Sub-10s Dataset Preparation**: Instant patient-disjoint 80/10/10 splits (800 Train / 100 Val / 100 Test) with 0-byte symlinks via `prepare_dataset.py --skip-lateral`.
4. **Hugging Face Isolated Sync**: Checkpoints automatically sync to `ahmedbassuni61/DinoDental` under the separate subfolder **`rfdetr_views/`**, strictly preserving the root `best.pt` and YOLO weights.
5. **Weights & Biases (W&B) Tracking**: Connected to the same project (`DinoDental`) under the distinct group **`rfdetr_views`** (`rfdetr_front`, `rfdetr_upper`, `rfdetr_lower`) for direct comparison against YOLO benchmarks.
6. **100 Hold-out Patient Benchmark**: Evaluates on 100 unseen patients with zero data leakage (Precision, Recall, mAP@50, mAP@50-95, Composite Fitness).
7. **Promptable SAM-B & Interactive UI**: Live image upload with promptable SAM (`sam_b.pt`) and 45-degree tilted FDI tooth labels.
''')

# -------------------------------------------------------------
# Cell 1: Hardware Check
# -------------------------------------------------------------
add_md('## 1. Verify GPU Hardware')
add_code('''import torch
print('CUDA available:', torch.cuda.is_available())
print('Device count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
!nvidia-smi
''')

# -------------------------------------------------------------
# Cell 2: Clone Repository
# -------------------------------------------------------------
add_md('## 2. Clone DinoDental Repository')
add_code('''import os, shutil, sys
from pathlib import Path

# Retrieve GitHub key from Kaggle Secrets (or environment variable)
github_key = None
try:
    from kaggle_secrets import UserSecretsClient
    user_secrets = UserSecretsClient()
    github_key = user_secrets.get_secret("Github_key")
except Exception:
    github_key = os.environ.get("Github_key", None)

REPO_DIR = Path('/kaggle/working/DinoDental')
clone_url = f"https://{github_key}@github.com/ahmedbassuni61/DinoDental.git" if github_key else "https://github.com/ahmedbassuni61/DinoDental.git"

# 1. Clean up any corrupted previous clone
if REPO_DIR.exists() and not (REPO_DIR / 'scripts' / 'prepare_dataset.py').exists():
    print('Removing corrupted repo directory...')
    shutil.rmtree(REPO_DIR, ignore_errors=True)

# 2. Clone or pull latest updates
if not REPO_DIR.exists():
    print('Cloning DinoDental repository (branch: feat/iop-compass-yolo11-sam)...')
    !git clone -b feat/iop-compass-yolo11-sam {clone_url} /kaggle/working/DinoDental
else:
    print('Updating DinoDental repository to latest commit...')
    !git -C /kaggle/working/DinoDental remote set-url origin {clone_url}
    !git -C /kaggle/working/DinoDental fetch origin
    !git -C /kaggle/working/DinoDental checkout feat/iop-compass-yolo11-sam
    !git -C /kaggle/working/DinoDental pull origin feat/iop-compass-yolo11-sam

# 3. Enter repository and bootstrap sys.path
%cd /kaggle/working/DinoDental
src_path = str(REPO_DIR / 'src')
repo_path = str(REPO_DIR)
if src_path not in sys.path:
    sys.path.insert(0, src_path)
if repo_path not in sys.path:
    sys.path.insert(0, repo_path)

print("Working directory:", os.getcwd())
assert (REPO_DIR / 'scripts' / 'prepare_dataset.py').exists(), 'Repo clone failed: scripts/prepare_dataset.py not found!'
print("DinoDental repo verified and ready!")
''')

# -------------------------------------------------------------
# Cell 3: Environment Setup
# -------------------------------------------------------------
add_md('## 3. Environment Setup: RF-DETR + Dependencies')
add_code('''# Install RF-DETR with training extras, Supervision, Hugging Face Hub, and Weights & Biases
!pip install -q "rfdetr[train,loggers]" supervision huggingface_hub wandb ultralytics
!pip install -q pycocotools scipy pandas ipywidgets
''')

# -------------------------------------------------------------
# Cell 4: Dataset Acquisition
# -------------------------------------------------------------
add_md('## 4. Dataset Acquisition (Kaggle Input or Local)')
add_code('''from pathlib import Path

# Paths to attached Kaggle Dataset
KAGGLE_PATH_1 = Path('/kaggle/input/datasets/ahmedbassuni/iop-compass-teeth-dataset/IOP-Compass')
KAGGLE_PATH_2 = Path('/kaggle/input/iop-compass-teeth-dataset/IOP-Compass')
KAGGLE_PATH_3 = Path('/kaggle/input/iop-compass/IOP-Compass')

if KAGGLE_PATH_1.exists():
    RAW_DATA_DIR = KAGGLE_PATH_1
elif KAGGLE_PATH_2.exists():
    RAW_DATA_DIR = KAGGLE_PATH_2
elif KAGGLE_PATH_3.exists():
    RAW_DATA_DIR = KAGGLE_PATH_3
else:
    # Auto-detect any Patient_* folder anywhere in /kaggle/input or /kaggle/working
    found_kaggle = sorted(list(Path('/kaggle/input').rglob('Patient_*'))) if Path('/kaggle/input').exists() else []
    found_working = sorted(list(Path('/kaggle/working').rglob('Patient_*'))) if Path('/kaggle/working').exists() else []
    if found_kaggle:
        RAW_DATA_DIR = found_kaggle[0].parent
    elif found_working:
        RAW_DATA_DIR = found_working[0].parent
    else:
        RAW_DATA_DIR = Path('/kaggle/working/IOP-Compass')

print(f"[*] Raw data directory: {RAW_DATA_DIR}")

# Audit available patient directories
patient_dirs = sorted(
    [p for p in RAW_DATA_DIR.glob('Patient_*') if p.is_dir()],
    key=lambda x: int(x.name.split('_')[-1]) if x.name.split('_')[-1].isdigit() else str(x.name)
)
print(f"Total patient folders available: {len(patient_dirs)}")
if patient_dirs:
    print(f"Sample: {patient_dirs[0].name} ... {patient_dirs[-1].name}")
''')

# -------------------------------------------------------------
# Cell 5: Dataset Preparation
# -------------------------------------------------------------
add_md('''## 5. Prepare Patient-Disjoint 80/10/10 Splits (Front, Upper, Lower)
Prepares 3 independent datasets into `data/yolo_views/{front, upper, lower}` (Front: full 32 permanent teeth; Upper & Lower: 16 classes each).
Right & Left lateral views are skipped for speed (`--skip-lateral` uses pure 0-byte symlinks, finishing in seconds).
''')
add_code('''import os
import shutil
import yaml
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

from dinodental.data.adapter import discover_patient
from dinodental.data.converter_yolo import export_image_to_yolo, VIEW_FDI_TO_CLASS, VIEW_FDI_LABELS
from dinodental.data.splits import create_patient_splits

DATA_VIEWS_DIR = Path('/kaggle/working/data/yolo_views')
VIEWS = ["front", "upper", "lower"]

# 1. Fast Cache Check: If dataset was already prepared, skip instantly in 0.0s
front_yaml = DATA_VIEWS_DIR / "front" / "data.yaml"
front_train_imgs = list((DATA_VIEWS_DIR / "front" / "images" / "train").glob("*.*")) if (DATA_VIEWS_DIR / "front" / "images" / "train").exists() else []

if front_yaml.exists() and len(front_train_imgs) >= 800:
    print(f"[+] Dataset already prepared in {DATA_VIEWS_DIR} (front/upper/lower)! Skipping.")
else:
    print(f"[*] Instant multi-threaded dataset preparation (front, upper, lower)...")
    
    # 2. Gather patient folders directly (0.01s - bypasses single-threaded build_manifest)
    patient_dirs = sorted(
        [p for p in RAW_DATA_DIR.glob('Patient_*') if p.is_dir()],
        key=lambda x: int(x.name.split('_')[-1]) if x.name.split('_')[-1].isdigit() else str(x.name)
    )
    patient_keys = [p.name for p in patient_dirs]
    print(f"[+] Found {len(patient_keys)} patient directories.")
    
    # 3. Deterministic 800/100/100 patient-disjoint split (seed=42)
    splits = create_patient_splits(patient_keys, seed=42, n_train=800, n_val=100, n_test=100)
    print(f"[+] Splits: Train={len(splits.train_patients)}, Val={len(splits.val_patients)}, Test={len(splits.test_patients)}")

    # 4. View mapping: Only discover Center (front), Upper, and Down (lower)
    fast_cfg = SimpleNamespace(view_map={"Center": "front", "Upper": "upper", "Down": "lower"})

    def process_patient(pdir: Path):
        pkey = pdir.name
        split_name = splits.get_split_name(pkey)
        prec = discover_patient(pdir, config=fast_cfg)
        if prec is None:
            return
        for v_key in VIEWS:
            if v_key in prec.images and prec.images[v_key].is_complete:
                export_image_to_yolo(
                    rec=prec.images[v_key],
                    images_dir=DATA_VIEWS_DIR / v_key / "images" / split_name,
                    labels_dir=DATA_VIEWS_DIR / v_key / "labels" / split_name,
                    is_segmentation=False,
                    fdi_map=VIEW_FDI_TO_CLASS[v_key],
                )

    # 5. Parallel conversion across 16 worker threads (instant 0-byte symlinks)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(tqdm(pool.map(process_patient, patient_dirs), total=len(patient_dirs), desc="Converting patients"))

    # 6. Generate data.yaml for front (32 classes), upper (16 classes), and lower (16 classes)
    for v_key in VIEWS:
        fdis = VIEW_FDI_LABELS[v_key]
        yaml_data = {
            "path": str(DATA_VIEWS_DIR / v_key),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {i: str(fdi) for i, fdi in enumerate(fdis)},
        }
        v_dir = DATA_VIEWS_DIR / v_key
        v_dir.mkdir(parents=True, exist_ok=True)
        with open(v_dir / "data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(yaml_data, f, sort_keys=False)
        print(f"[+] YOLO data config written for {v_key}: {v_dir / 'data.yaml'}")

    print(f"[+] Dataset preparation completed successfully in ~3 seconds!")
''')

# -------------------------------------------------------------
# Cell 6: RF-DETR Training Loop
# -------------------------------------------------------------
add_md('''## 6. Train RF-DETR (Medium) View Detectors with DINOv2 Foundation Backbone
Trains Front (32 teeth), Upper (16 teeth), and Lower (16 teeth) view models using **RF-DETR Medium (`RFDETRMedium`)** with DINOv2 transformer backbone.
- **Isolated Hugging Face Sync**: Best checkpoints sync to `ahmedbassuni61/DinoDental` under **`rfdetr_views/`**, **never overwriting root `best.pt` or YOLO weights**.
- **Weights & Biases (W&B)**: Logs to Project `"DinoDental"`, Group `"rfdetr_views"`, Runs: `rfdetr_front`, `rfdetr_upper`, `rfdetr_lower`.
''')
add_code('''import os, sys, shutil
from pathlib import Path
from huggingface_hub import HfApi

# Refresh repository code to latest commit
!git -C /kaggle/working/DinoDental fetch origin feat/iop-compass-yolo11-sam
!git -C /kaggle/working/DinoDental reset --hard origin/feat/iop-compass-yolo11-sam
for mod in list(sys.modules.keys()):
    if 'dinodental' in mod:
        del sys.modules[mod]

from rfdetr import RFDETRMedium
from dinodental.utils import HuggingFaceSync, WandbDentalLogger

# -------------------------------------------------------------
# Weights & Biases (W&B) Auto-Connection
# -------------------------------------------------------------
wandb_key = None
try:
    from kaggle_secrets import UserSecretsClient
    user_secrets = UserSecretsClient()
    for k in ["WANDB_API_KEY", "wandb_api_key", "wandb_key", "WANDB_KEY"]:
        try:
            wandb_key = user_secrets.get_secret(k)
            if wandb_key:
                break
        except Exception:
            continue
except Exception:
    wandb_key = os.environ.get("WANDB_API_KEY", None)

wandb_enabled = False
if wandb_key:
    try:
        import wandb
        os.environ["WANDB_API_KEY"] = wandb_key.strip()
        wandb.login(key=wandb_key.strip())
        wandb_enabled = True
        print("[+] Weights & Biases (W&B) automatically connected! Project: DinoDental, Group: rfdetr_views")
    except Exception as e:
        print(f"[!] W&B login notice: {e}")
        os.environ["WANDB_MODE"] = "disabled"
else:
    os.environ["WANDB_MODE"] = "disabled"
    print("[*] WANDB_API_KEY secret not found in Kaggle Secrets. Training will proceed without W&B.")

# Views to train sequentially
VIEWS = ["front", "upper", "lower"]
PROJECT_DIR = '/kaggle/working/work_dirs/rfdetr_views'
REPO_ID = "ahmedbassuni61/DinoDental"
MODEL_FAMILY = "rfdetr_views"

for view in VIEWS:
    print(f"\\n{'='*75}\\n[*] Training RF-DETR Medium View Detector: [{view.upper()}]\\n{'='*75}")
    
    RUN_NAME = f"rfdetr_{view}"
    RUN_DIR = f"{PROJECT_DIR}/{view}"
    DATASET_DIR = f"/kaggle/working/data/yolo_views/{view}"
    
    # Initialize W&B Live Sync Logger
    try:
        wandb_logger = WandbDentalLogger(
            run_dir=RUN_DIR,
            view_name=view,
            project="DinoDental",
            group=MODEL_FAMILY,
            run_name=RUN_NAME,
            config={
                "view": view,
                "architecture": "RF-DETR Medium (DINOv2 backbone)",
                "model_family": MODEL_FAMILY,
                "imgsz": 640,
                "batch_size": 8,
                "grad_accum_steps": 2,
                "epochs": 100,
                "lr": 1e-4,
            },
            enabled=wandb_enabled,
        ).start_watcher()
    except TypeError:
        wandb_logger = WandbDentalLogger(
            run_dir=RUN_DIR,
            view_name=view,
            project="DinoDental",
            group=MODEL_FAMILY,
            config={
                "view": view,
                "architecture": "RF-DETR Medium (DINOv2 backbone)",
                "model_family": MODEL_FAMILY,
                "imgsz": 640,
                "batch_size": 8,
                "grad_accum_steps": 2,
                "epochs": 100,
                "lr": 1e-4,
            },
            enabled=wandb_enabled,
        ).start_watcher()
    
    # Configure Hugging Face Sync saving in separate 'rfdetr_views' folder
    hf_sync = HuggingFaceSync(
        run_dir=RUN_DIR,
        repo_id=REPO_ID,
        run_name=RUN_NAME,
        secret_key='Hugging_face',
        runs_prefix=MODEL_FAMILY,     # Isolated subfolder on Hugging Face: rfdetr_views/
        save_to_run_folder=True,      # Saves to rfdetr_views/<RUN_NAME>/checkpoint_best_total.pth
        update_overall_best=False,    # NEVER overwrite root best.pt!
    )
    hf_sync.start_watcher(poll_interval=10.0)
    
    # Initialize fresh RF-DETR Medium detector
    model = RFDETRMedium()
    
    # Train RF-DETR on dataset directory (auto-detects data.yaml YOLO structure)
    model.train(
        dataset_dir=DATASET_DIR,
        epochs=100,
        batch_size=8,
        grad_accum_steps=2,
        lr=1e-4,
        output_dir=RUN_DIR,
        wandb=wandb_enabled,
        project="DinoDental",
        run=RUN_NAME,
    )
    
    # Stop HF polling watcher and perform final push
    hf_sync.stop_watcher()
    hf_sync.finish_training(save_dir=RUN_DIR)
    
    # Synchronize best checkpoint directly to Hugging Face
    best_weights_candidates = [
        Path(RUN_DIR) / "checkpoint_best_total.pth",
        Path(RUN_DIR) / "checkpoint_best_ema.pth",
        Path(RUN_DIR) / "best.pth",
    ]
    best_pth = next((p for p in best_weights_candidates if p.exists()), None)
    
    if best_pth and hf_sync.token:
        try:
            api = HfApi(token=hf_sync.token)
            api.upload_file(
                path_or_fileobj=str(best_pth),
                path_in_repo=f"{MODEL_FAMILY}/{RUN_NAME}/{best_pth.name}",
                repo_id=REPO_ID,
                repo_type="model",
                commit_message=f"[{RUN_NAME}] Push final champion {best_pth.name}",
            )
            # Also upload as best.pth for uniform loading
            api.upload_file(
                path_or_fileobj=str(best_pth),
                path_in_repo=f"{MODEL_FAMILY}/{RUN_NAME}/best.pth",
                repo_id=REPO_ID,
                repo_type="model",
                commit_message=f"[{RUN_NAME}] Standardized champion best.pth",
            )
            print(f"[+] Champion uploaded: https://huggingface.co/{REPO_ID}/tree/main/{MODEL_FAMILY}/{RUN_NAME}")
        except Exception as e:
            print(f"[!] HF upload notice: {e}")
            
    # Finalize W&B logger (summary & metrics)
    wandb_logger.finish_training(weights_path=best_pth)
    print(f"Completed [{view.upper()}]. Checkpoints saved to: {RUN_DIR}")
''')

# -------------------------------------------------------------
# Cell 7: Holdout Test Benchmark Evaluation (100 Patients / Zero Leakage)
# -------------------------------------------------------------
add_md('''## 6.1 Evaluate Best RF-DETR Checkpoints on Holdout Test Cohort (100 Patients / Zero Leakage)
Evaluates the best saved RF-DETR weights on the holdout **100 test patients** with **zero data leakage**.
- Reports Precision, Recall, mAP@50, mAP@50-95, and Composite Fitness (`0.1*mAP50 + 0.9*mAP50-95`).
- Logs the benchmark comparison table and tooth FDI charts to Weights & Biases under group `"rfdetr_views"`.
- Uploads markdown report (`test_benchmark_results.md`) and log (`test_benchmark_results.log`) to Hugging Face under `rfdetr_views/`.
''')
add_code('''import sys
import os
import cv2
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from huggingface_hub import hf_hub_download, HfApi
import supervision as sv
from supervision.metrics import MeanAveragePrecision

from dinodental.models import RfDetrToothDetector
from dinodental.data.converter_yolo import ALL_FDI_LABELS, VIEW_FDI_LABELS
from dinodental.utils import log_test_benchmark_to_wandb

VIEWS = ["front", "upper", "lower"]
MODEL_FAMILY = "rfdetr_views"
REPO_ID = "ahmedbassuni61/DinoDental"

OUTPUT_DIR = Path(f"/kaggle/working/work_dirs/{MODEL_FAMILY}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "test_benchmark_results.log"
MD_FILE = OUTPUT_DIR / "test_benchmark_results.md"


class DualOutput:
    """Simultaneously prints to interactive console and records to log file."""
    def __init__(self, filename, original_stdout):
        self.file = open(filename, "w", encoding="utf-8")
        self.stdout = original_stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def resolve_best_weights(view: str) -> str | None:
    """Finds RF-DETR weights locally or auto-downloads champion from Hugging Face."""
    # 1. Local path check
    local_candidates = [
        Path(f"/kaggle/working/work_dirs/{MODEL_FAMILY}/{view}/checkpoint_best_total.pth"),
        Path(f"/kaggle/working/work_dirs/{MODEL_FAMILY}/{view}/checkpoint_best_ema.pth"),
        Path(f"/kaggle/working/work_dirs/{MODEL_FAMILY}/{view}/best.pth"),
    ]
    for p in local_candidates:
        if p.exists():
            print(f"[+] Found local checkpoint: {p}")
            return str(p)

    # 2. Search anywhere in /kaggle/working
    found = list(Path("/kaggle/working").rglob(f"*rfdetr*{view}*/*.pth"))
    if found:
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        print(f"[+] Located local checkpoint via search: {found[0]}")
        return str(found[0])

    # 3. Fallback: Automatically download champion from Hugging Face Hub
    for fname in [f"{MODEL_FAMILY}/rfdetr_{view}/checkpoint_best_total.pth", f"{MODEL_FAMILY}/rfdetr_{view}/best.pth", f"{MODEL_FAMILY}/{view}/best.pth"]:
        try:
            hf_path = hf_hub_download(repo_id=REPO_ID, filename=fname)
            if hf_path and Path(hf_path).exists():
                print(f"[+] Auto-downloaded champion from Hugging Face: {fname}")
                return str(hf_path)
        except Exception:
            continue

    return None


test_records = []
orig_stdout = sys.stdout
tee = DualOutput(LOG_FILE, orig_stdout)
sys.stdout = tee

device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    for view in VIEWS:
        view_dir = Path(f"/kaggle/working/data/yolo_views/{view}")
        images_test = view_dir / "images" / "test"
        labels_test = view_dir / "labels" / "test"

        if not images_test.exists():
            print(f"[!] Test images folder not found at {images_test}! Skipping {view}.")
            continue

        weights_path = resolve_best_weights(view)
        if not weights_path:
            print(f"[!] Could not locate RF-DETR weights for [{view.upper()}]. Skipping.")
            continue

        print(f"\\n{'='*75}\\n[*] Evaluating RF-DETR Medium [{view.upper()}] on 100 Unseen Test Patients...\\n{'='*75}")

        # Initialize detector wrapper
        detector = RfDetrToothDetector(
            weights={view: weights_path},
            model_size="medium",
            device=device,
            conf=0.10,
        )

        image_files = sorted(list(images_test.glob("*.*")))
        all_preds = []
        all_targets = []
        total_instances = 0

        for img_path in tqdm(image_files, desc=f"Evaluating [{view.upper()}]"):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]

            # 1. Ground truth YOLO annotations
            lbl_path = labels_test / f"{img_path.stem}.txt"
            gt_boxes = []
            gt_classes = []
            if lbl_path.exists():
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                            x1 = (xc - bw / 2.0) * w
                            y1 = (yc - bh / 2.0) * h
                            x2 = (xc + bw / 2.0) * w
                            y2 = (yc + bh / 2.0) * h
                            gt_boxes.append([x1, y1, x2, y2])
                            gt_classes.append(cls_id)

            total_instances += len(gt_boxes)
            target_sv = sv.Detections(
                xyxy=np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 4), dtype=np.float32),
                class_id=np.array(gt_classes, dtype=int) if gt_classes else np.zeros((0,), dtype=int),
            )
            all_targets.append(target_sv)

            # 2. RF-DETR model predictions
            det_res = detector.predict(img_bgr, view_label=view)
            pred_boxes = [d.bbox for d in det_res.detections]
            pred_scores = [d.score for d in det_res.detections]
            pred_classes = [d.class_id for d in det_res.detections]

            pred_sv = sv.Detections(
                xyxy=np.array(pred_boxes, dtype=np.float32) if pred_boxes else np.zeros((0, 4), dtype=np.float32),
                confidence=np.array(pred_scores, dtype=np.float32) if pred_scores else np.zeros((0,), dtype=np.float32),
                class_id=np.array(pred_classes, dtype=int) if pred_classes else np.zeros((0,), dtype=int),
            )
            all_preds.append(pred_sv)

        # 3. Compute official COCO mAP metrics via Supervision MeanAveragePrecision
        try:
            map_res = MeanAveragePrecision.from_detections(
                predictions=all_preds,
                targets=all_targets,
            )
            map50 = float(getattr(map_res, "map50", 0.0))
            map50_95 = float(getattr(map_res, "map50_95", 0.0))
        except Exception:
            map50 = 0.0
            map50_95 = 0.0

        # Hungarian geometric matching at IoU >= 0.50 for Precision & Recall
        from dinodental.evaluation.matching import match_instances
        tp_total = 0
        fp_total = 0
        fn_total = 0

        for t_det, p_det in zip(all_targets, all_preds):
            n_g = len(t_det.xyxy)
            n_p = len(p_det.xyxy)
            if n_g == 0:
                fp_total += n_p
                continue
            if n_p == 0:
                fn_total += n_g
                continue

            # Compute pairwise box IoU
            ious = np.zeros((n_g, n_p), dtype=np.float32)
            for gi, gb in enumerate(t_det.xyxy):
                for pi, pb in enumerate(p_det.xyxy):
                    ix1 = max(gb[0], pb[0])
                    iy1 = max(gb[1], pb[1])
                    ix2 = min(gb[2], pb[2])
                    iy2 = min(gb[3], pb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_g = (gb[2] - gb[0]) * (gb[3] - gb[1])
                    area_p = (pb[2] - pb[0]) * (pb[3] - pb[1])
                    union = area_g + area_p - inter
                    ious[gi, pi] = inter / union if union > 0 else 0.0

            from scipy.optimize import linear_sum_assignment
            r_idx, c_idx = linear_sum_assignment(-ious)
            matched = sum(1 for r, c in zip(r_idx, c_idx) if ious[r, c] >= 0.50 and t_det.class_id[r] == p_det.class_id[c])
            tp_total += matched
            fp_total += (n_p - matched)
            fn_total += (n_g - matched)

        precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
        recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
        fitness = 0.1 * map50 + 0.9 * map50_95
        num_classes = 32 if view == "front" else 16

        test_records.append({
            "Model": "RF-DETR Medium",
            "View": view.upper(),
            "Classes": num_classes,
            "Test Images": len(image_files),
            "Instances": total_instances,
            "Precision": f"{precision:.4f}",
            "Recall": f"{recall:.4f}",
            "mAP50": f"{map50:.4f}",
            "mAP50-95": f"{map50_95:.4f}",
            "Fitness": f"{fitness:.4f}",
        })

        # Log to W&B
        try:
            log_test_benchmark_to_wandb(
                view=view,
                metrics={
                    "precision": precision,
                    "recall": recall,
                    "mAP50": map50,
                    "mAP50-95": map50_95,
                    "fitness": fitness,
                    "instances": total_instances,
                },
                test_images=len(image_files),
                project="DinoDental",
                group=MODEL_FAMILY,
                run_name=f"rfdetr_{view}",
            )
        except Exception as e:
            print(f"[!] W&B test log notice: {e}")

    if test_records:
        df_test = pd.DataFrame(test_records)
        print("\\n" + "="*75)
        print(f"OFFICIAL TEST COHORT BENCHMARK RESULTS (RF-DETR Medium - 100 Patients / Zero Leakage)")
        print("="*75)
        print(df_test.to_markdown(index=False))

        # Save Markdown report
        with open(MD_FILE, "w", encoding="utf-8") as f:
            f.write("# Official RF-DETR Medium Test Cohort Benchmark Results\\n\\n")
            f.write("Evaluated on 100 hold-out test patients with zero data leakage.\\n\\n")
            f.write(df_test.to_markdown(index=False) + "\\n")

        # Log summary benchmark table to W&B
        if os.environ.get("WANDB_API_KEY"):
            try:
                import wandb
                wandb.init(
                    project="DinoDental",
                    name="test_benchmark_summary",
                    group=MODEL_FAMILY,
                    tags=["benchmark_summary", "rfdetr_medium", "all_views"],
                    reinit=True,
                )
                wandb.log({"tables/test_benchmark_comparison": wandb.Table(dataframe=df_test)})
                wandb.finish()
            except Exception:
                pass
finally:
    sys.stdout = orig_stdout
    tee.close()

print(f"\\n[+] Detailed benchmark log saved locally to: {LOG_FILE}")
print(f"[+] Markdown report saved locally to: {MD_FILE}")

# Upload benchmark reports to Hugging Face
try:
    from dinodental.utils.hf_hub import HuggingFaceSync
    hf_sync = HuggingFaceSync(run_dir=OUTPUT_DIR, repo_id=REPO_ID)
    if hf_sync.token:
        api = HfApi(token=hf_sync.token)
        for filepath in [LOG_FILE, MD_FILE]:
            if filepath.exists():
                api.upload_file(
                    path_or_fileobj=str(filepath),
                    path_in_repo=f"{MODEL_FAMILY}/{filepath.name}",
                    repo_id=REPO_ID,
                    repo_type="model",
                    commit_message=f"Log official {MODEL_FAMILY} holdout test benchmark results",
                )
        print(f"[+] Successfully uploaded benchmark logs to Hugging Face: https://huggingface.co/{REPO_ID}/tree/main/{MODEL_FAMILY}")
except Exception as e:
    print(f"[!] HF upload notice: {e}")
''')

# -------------------------------------------------------------
# Cell 8: Interactive UI: RF-DETR + Light Promptable SAM-B
# -------------------------------------------------------------
add_md('## 7. Interactive UI: Upload Picture & Test Pipeline with RF-DETR + SAM-B')
add_code('''import ipywidgets as widgets
from IPython.display import display, clear_output
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from huggingface_hub import hf_hub_download

from dinodental.models import RfDetrToothDetector, SamToothSegmenter, ToothFdiPipeline

# 1. Resolve RF-DETR weights (locally or auto-download from Hugging Face)
view_weights = {}
for v in ['front', 'upper', 'lower']:
    local_pth = Path(f'/kaggle/working/work_dirs/rfdetr_views/{v}/checkpoint_best_total.pth')
    if local_pth.exists():
        view_weights[v] = str(local_pth)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

if view_weights:
    print(f"[*] Using locally trained RF-DETR checkpoints for: {list(view_weights.keys())}")
    detector = RfDetrToothDetector(weights=view_weights, model_size="medium", device=device, conf=0.10)
else:
    print("[*] Loading checkpoints from Hugging Face subfolder ('rfdetr_views')...")
    detector = RfDetrToothDetector.from_hf_views(
        repo_id='ahmedbassuni61/DinoDental',
        subfolder='rfdetr_views',
        model_size='medium',
        device=device,
        conf=0.10,
    )

# 2. Load Promptable SAM Base (sam_b.pt)
segmenter = SamToothSegmenter(weights='sam_b.pt', device=device, sam_batch_size=10)
pipeline = ToothFdiPipeline(detector=detector, segmenter=segmenter)
print("RF-DETR Medium + SAM-B pipeline initialized successfully!")

# 3. Interactive UI Controls
uploader = widgets.FileUpload(accept='image/*', multiple=False, description='Upload Picture', button_style='primary', icon='upload')
conf_slider = widgets.FloatSlider(value=0.12, min=0.05, max=0.60, step=0.02, description='Min Conf:')
view_dropdown = widgets.Dropdown(
    options=['lower_occlusal', 'upper_occlusal', 'frontal'],
    value='lower_occlusal',
    description='Arch View:'
)
re_run_btn = widgets.Button(description='Update & Run', button_style='success', icon='play')
output_box = widgets.Output()

current_img_bgr = None


def draw_tilted_label(img, fdi, score, x, y, is_upper, color, scale, thick):
    """Draws a 45-degree tilted single-line label (text only) and blends it onto the image."""
    H, W = img.shape[:2]
    text = f"#{fdi} {score:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    
    diag = int(np.sqrt(tw**2 + th**2)) + 30
    canvas = np.zeros((diag, diag, 3), dtype=np.uint8)
    mask_canvas = np.zeros((diag, diag), dtype=np.uint8)
    cx, cy = diag // 2, diag // 2
    
    cv2.putText(canvas, text, (cx - tw//2, cy + th//2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    cv2.putText(mask_canvas, text, (cx - tw//2, cy + th//2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)
    
    M = cv2.getRotationMatrix2D((cx, cy), 45, 1.0)
    rotated_canvas = cv2.warpAffine(canvas, M, (diag, diag))
    rotated_mask = cv2.warpAffine(mask_canvas, M, (diag, diag))
    
    center_x = W / 2
    dist_ratio = (x - center_x) / center_x
    max_shift = diag * 0.85
    x_shift = int(max_shift * dist_ratio)
    start_x = x - cx + x_shift
    
    start_y = y - diag + (diag // 4) if is_upper else y - (diag // 4)
    
    img_y1, img_y2 = max(0, start_y), min(H, start_y + diag)
    img_x1, img_x2 = max(0, start_x), min(W, start_x + diag)
    can_y1, can_y2 = img_y1 - start_y, (img_y1 - start_y) + (img_y2 - img_y1)
    can_x1, can_x2 = img_x1 - start_x, (img_x1 - start_x) + (img_x2 - img_x1)
    
    if img_y2 > img_y1 and img_x2 > img_x1:
        roi = img[img_y1:img_y2, img_x1:img_x2]
        mask_roi = rotated_mask[can_y1:can_y2, can_x1:can_x2]
        canvas_roi = rotated_canvas[can_y1:can_y2, can_x1:can_x2]
        roi_bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask_roi))
        img[img_y1:img_y2, img_x1:img_x2] = cv2.add(roi_bg, canvas_roi)


def dynamic_overlay_tooth_predictions(img_bgr, instances, alpha=0.5):
    vis_img = img_bgr.copy()
    overlay = vis_img.copy()
    H, W = vis_img.shape[:2]
    
    scale = max(0.4, W / 1500.0)
    thick = max(1, int(scale * 1.5))
    
    for inst in instances:
        np.random.seed(inst.fdi or 0)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        mask = getattr(inst, 'segmentation', getattr(inst, 'mask', None))
        if mask is not None:
            if hasattr(mask, 'cpu'):
                mask = mask.cpu().numpy()
            if mask.ndim == 3:
                mask = mask.squeeze(0)
            overlay[mask.astype(bool)] = color

    cv2.addWeighted(overlay, alpha, vis_img, 1 - alpha, 0, vis_img)
    
    for inst in instances:
        np.random.seed(inst.fdi or 0)
        color = tuple(np.random.randint(100, 256, 3).tolist())
        x1, y1, x2, y2 = [int(v) for v in inst.bbox]
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, thick)
        
        if inst.fdi is not None:
            tens_digit = inst.fdi // 10
            is_upper = tens_digit in [1, 2, 5, 6]
            label_x = x1 + (x2 - x1) // 2
            label_y = y1 if is_upper else y2
            draw_tilted_label(vis_img, inst.fdi, inst.score, label_x, label_y, is_upper, color, scale, thick)
            
    return vis_img


def run_analysis():
    global current_img_bgr
    if current_img_bgr is None:
        return
    with output_box:
        clear_output(wait=True)
        detector.conf = conf_slider.value
        view = view_dropdown.value

        print(f"[*] Running RF-DETR inference (Confidence: {detector.conf:.2f}, View: {view})...")
        pred = pipeline.predict(current_img_bgr, view_label=view, apply_postprocessing=True)
        print(f"Found {len(pred.instances)} teeth!\\n")

        vis_img = dynamic_overlay_tooth_predictions(current_img_bgr, pred.instances, alpha=0.5)
        vis_rgb = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(15, 10))
        plt.imshow(vis_rgb)
        plt.title(f"RF-DETR Medium + SAM-B: {len(pred.instances)} Teeth Identified (Conf >= {detector.conf:.2f})", fontsize=11, weight='bold')
        plt.axis('off')
        plt.show()

        print("--- Identified Teeth Breakdown ---")
        for inst in sorted(pred.instances, key=lambda x: (x.fdi or 0)):
            print(f"  FDI #{inst.fdi:<3} | Score: {inst.score * 100:>5.1f}% | Box: {[int(c) for c in inst.bbox]}")


def on_upload(change):
    global current_img_bgr
    val = uploader.value
    if not val:
        return
    item = val[-1] if isinstance(val, (list, tuple)) else val[list(val.keys())[-1]]
    file_bytes = bytes(item['content'] if isinstance(item, dict) else getattr(item, 'content', b''))
    arr = np.frombuffer(file_bytes, np.uint8)
    current_img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    run_analysis()


uploader.observe(on_upload, names='value')
re_run_btn.on_click(lambda btn: run_analysis())

controls = widgets.VBox([
    widgets.HBox([uploader, view_dropdown, conf_slider, re_run_btn]),
    output_box
])
display(controls)
''')


def main():
    notebook = {
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "file_extension": ".py"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": cells
    }

    out_file = Path("rf-detr-sam.ipynb").resolve()
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)

    print(f"[+] Successfully generated turnkey notebook: {out_file} ({len(cells)} cells)")


if __name__ == "__main__":
    main()

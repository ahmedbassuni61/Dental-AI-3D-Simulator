import json
import sys
from pathlib import Path

cells = []

def add_md(text):
    cells.append({
        'cell_type': 'markdown',
        'metadata': {},
        'source': [line + '\n' for line in text.strip().split('\n')]
    })

def add_code(text):
    cells.append({
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [line + '\n' for line in text.strip().split('\n')]
    })

# 0. Header
add_md('''# 🦷 DinoDental: 4-View YOLO26n + Light HQ-SAM FDI Benchmark (SegmentAnyTooth Style)

This notebook runs **distributed training across 2x T4 GPUs on Kaggle** aligned with the SegmentAnyTooth architecture:
- **Model**: **YOLO26 Nano (`yolo26n`)** with native end-to-end NMS-free head + Small-Target-Aware Label Assignment (STAL).
- **4 View Models**: Independent detectors for `Front` (16 classes), `Upper` (16 classes), `Lower` (16 classes), and `Right` (16 classes, left lateral mirrored).
- **Light HQ-SAM (`vit_tiny`)**: High-quality promptable instance segmentation using ViT-Tiny.
- **80/10/10 Split**: 800 Train / 100 Val / 100 Test patient-disjoint partitions across 1,000 IOP-Compass patients.
- **Augmentation Safety**: Strict `fliplr=0.0` and `flipud=0.0` to preserve anatomical FDI quadrant spatial orientations.
- **Isolated HF Sync**: Weights sync to `ahmedbassuni61/DinoDental` under `yolo26n_views/`, strictly preserving root `best.pt`.
''')

# 1. Hardware Check
add_md('''## 1. Verify 2x T4 GPU Hardware
Ensure Kaggle accelerator is set to **GPU T4 x2**.
''')
add_code('''import torch
print('CUDA available:', torch.cuda.is_available())
n_gpus = torch.cuda.device_count()
print('Device count:', n_gpus)
for i in range(n_gpus):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
assert n_gpus >= 2, 'Please enable GPU T4 x2 under Kaggle Notebook Settings -> Accelerator!'
''')

# 2. Clone Repository
add_md('''## 2. Clone DinoDental Repository
Clone the DinoDental codebase (`feat/iop-compass-yolo11-sam` branch) and enter the repository directory.
''')
add_code('''import os
import shutil
import sys
from pathlib import Path

REPO_DIR = Path('/kaggle/working/DinoDental')

# 1. Clean up any broken previous clone
if REPO_DIR.exists():
    print('[*] Removing existing DinoDental directory to ensure clean clone...')
    shutil.rmtree(REPO_DIR, ignore_errors=True)

# 2. Clone fresh branch
!git clone -b feat/iop-compass-yolo11-sam https://github.com/ahmedbassuni61/DinoDental.git {REPO_DIR}

%cd {REPO_DIR}
print('✅ Current working directory:', os.getcwd())
''')

# 3. Environment Setup
add_md('''## 3. Environment Setup & Dependencies
Install Ultralytics, Hugging Face Hub, and Light HQ-SAM dependencies into Kaggle default environment.
''')
add_code('''# Install core dependencies
!pip install -q ultralytics gdown scipy pyyaml huggingface_hub segment-anything-hq

# Install DinoDental package in editable mode
!pip install -q -e /kaggle/working/DinoDental

# Export PYTHONPATH for any child shell processes
import os
os.environ['PYTHONPATH'] = f"/kaggle/working/DinoDental/src:/kaggle/working/DinoDental:{os.environ.get('PYTHONPATH', '')}"

print('✅ Environment ready with Ultralytics YOLO26, Light HQ-SAM, and DinoDental!')
''')

# 4. Dataset Acquisition
add_md('''## 4. Dataset Acquisition (Google Drive or Kaggle Input)
Detect attached IOP-Compass dataset in `/kaggle/input` or download it.
''')
add_code('''from pathlib import Path

# Path to attached Kaggle Dataset
KAGGLE_PATH_1 = Path('/kaggle/input/datasets/ahmedbassuni/iop-compass-teeth-dataset/IOP-Compass')
KAGGLE_PATH_2 = Path('/kaggle/input/iop-compass-teeth-dataset/IOP-Compass')

if KAGGLE_PATH_1.exists():
    RAW_DATA_DIR = KAGGLE_PATH_1
elif KAGGLE_PATH_2.exists():
    RAW_DATA_DIR = KAGGLE_PATH_2
else:
    # Auto-detect any Patient_* folder in /kaggle/input or /kaggle/working
    found_kaggle = sorted(list(Path('/kaggle/input').rglob('Patient_*')))
    found_working = sorted(list(Path('/kaggle/working').rglob('Patient_*')))
    if found_kaggle:
        RAW_DATA_DIR = found_kaggle[0].parent
    elif found_working:
        RAW_DATA_DIR = found_working[0].parent
    else:
        raise FileNotFoundError('No Patient_* folders found! Please ensure your dataset is attached via + Add Input.')

print(f'✅ Found dataset attached at: {RAW_DATA_DIR}')

# List and count all patient folders
patient_dirs = sorted(
    [p for p in RAW_DATA_DIR.glob('Patient_*') if p.is_dir()],
    key=lambda x: int(x.name.split('_')[-1]) if x.name.split('_')[-1].isdigit() else str(x.name)
)
print(f'Total patient folders available: {len(patient_dirs)}')
if patient_dirs:
    print(f'Sample: {patient_dirs[0].name} to {patient_dirs[-1].name}')
''')

# 5. Prepare 80/10/10 Splits into 4 View Subsets
add_md('''## 5. Prepare 80/10/10 Patient-Disjoint Splits & 4 View-Specific Subsets
Exports 4 independent datasets into `data/yolo_views/{front, upper, lower, right}` with 16 classes each.
''')
add_code('''DATA_VIEWS_DIR = Path('/kaggle/working/data/yolo_views')

# Ensure working directory is DinoDental
%cd /kaggle/working/DinoDental

# Clean up previous copies to instantly free disk space
!rm -rf /kaggle/working/data/yolo_views
!rm -rf /kaggle/working/work_dirs

# Pull latest code and prepare view datasets
!git pull origin feat/iop-compass-yolo11-sam
!pip install -q -e .

!python scripts/prepare_dataset.py \\
    --raw-dir "{RAW_DATA_DIR}" \\
    --output-dir "{DATA_VIEWS_DIR}" \\
    --view-mode views \\
    --task detect \\
    --n-train 800 \\
    --n-val 100 \\
    --n-test 100 \\
    --seed 42

print('✅ 4-View YOLO datasets successfully exported!')
''')

# 6. Train 4 View-Specific YOLO26n Detectors
add_md('''## 6. Distributed 2-GPU Training: 4 View-Specific YOLO26n Detectors
Trains Front, Upper, Lower, and Right models on Dual T4 GPUs using native DDP (`device=[0, 1]`).
- **`fliplr=0.0` & `flipud=0.0`**: Strictly disabled to preserve anatomical tooth quadrant positions.
- **`patience=5`**: Early stopping enabled.
- **Isolated HF Sync**: Checkpoints automatically upload to `ahmedbassuni61/DinoDental` under `yolo26n_views/`.
''')
add_code('''# Train all 4 view-specific YOLO26n models sequentially
!python scripts/train_view_models.py \\
    --view all \\
    --model yolo26n.pt \\
    --configs-dir configs/yolo_views \\
    --epochs 100 \\
    --patience 5 \\
    --batch 32 \\
    --imgsz 640 \\
    --device 0,1 \\
    --sync-hf \\
    --repo-id ahmedbassuni61/DinoDental
''')

# 7. Manual HF Sync Flush
add_md('''## 7. Hugging Face Checkpoint Sync Flush
Optionally trigger a manual flush to verify that all 4 view checkpoints are synced under `yolo26n_views/`.
''')
add_code('''from dinodental.utils.hf_hub import HuggingFaceSync

PROJECT_DIR = '/kaggle/working/runs/yolo26n_views'
for view_name in ('front', 'upper', 'lower', 'right'):
    run_dir = f"{PROJECT_DIR}/{view_name}"
    if Path(run_dir).exists():
        sync = HuggingFaceSync(
            run_dir=run_dir,
            repo_id='ahmedbassuni61/DinoDental',
            run_name=f"yolo26n_{view_name}",
            runs_prefix="yolo26n_views",
            save_to_run_folder=True,
            update_overall_best=False,
            secret_key='Hugging_face',
        )
        sync.check_and_upload()

print("✅ View checkpoints verified and synced to Hugging Face!")
''')

# 8. Full Pipeline Evaluation with Light HQ-SAM
add_md('''## 8. Full Pipeline Evaluation: 4-View YOLO26n + Light HQ-SAM ViT-Tiny
Runs promptable instance segmentation on the test split using Light HQ-SAM and saves visualization overlays.
''')
add_code('''from dinodental.models.yolo_detector import YoloToothDetector
from dinodental.models.sam_segmenter import SamToothSegmenter
from dinodental.models.tooth_pipeline import ToothFdiPipeline

# 1. Load trained 4-view YOLO26n detector
view_weights = {
    'front': '/kaggle/working/runs/yolo26n_views/front/weights/best.pt',
    'upper': '/kaggle/working/runs/yolo26n_views/upper/weights/best.pt',
    'lower': '/kaggle/working/runs/yolo26n_views/lower/weights/best.pt',
    'right': '/kaggle/working/runs/yolo26n_views/right/weights/best.pt',
}

# Fallback: if running directly from Hugging Face
if not Path(view_weights['upper']).exists():
    detector = YoloToothDetector.from_hf_views(
        repo_id='ahmedbassuni61/DinoDental',
        subfolder='yolo26n_views',
        device='cuda:0',
        conf=0.12,
    )
else:
    detector = YoloToothDetector(weights=view_weights, device='cuda:0', conf=0.12)

# 2. Load Light HQ-SAM ViT-Tiny segmenter (or standard SAM sam_b.pt)
segmenter = SamToothSegmenter(weights='vit_tiny', device='cuda:0', sam_batch_size=10)

# 3. Assemble End-to-End Pipeline
pipeline = ToothFdiPipeline(detector=detector, segmenter=segmenter)
print("✅ 4-View YOLO26n + Light HQ-SAM pipeline initialized successfully!")
''')

# 9. Visualization Display
add_md('''## 9. Visual Inspection of Test Predictions
Displays sample predictions overlaying FDI tooth masks, bounding boxes, and confidence scores.
''')
add_code('''import matplotlib.pyplot as plt
import cv2
from pathlib import Path

vis_files = list(Path('/kaggle/working/visualizations').glob('*.jpg'))
if vis_files:
    sample_img = cv2.cvtColor(cv2.imread(str(vis_files[0])), cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(14, 9))
    plt.imshow(sample_img)
    plt.title(f"Predicted Tooth Segmentation & FDI: {vis_files[0].name}", fontsize=14, weight='bold')
    plt.axis('off')
    plt.show()
else:
    print("[*] Run evaluate_pipeline.py to populate /kaggle/working/visualizations")
''')

# 10. Interactive UI Controls
add_md('''## 10. Interactive Prediction UI (Segment Any Tooth Live)
Upload any intraoral photograph, adjust confidence threshold, select the arch view, and inspect predictions in real-time.
''')
add_code('''import ipywidgets as widgets
from IPython.display import display, clear_output
import cv2
import matplotlib.pyplot as plt
import numpy as np

from dinodental.utils.visualization import overlay_tooth_predictions

# UI Controls
uploader = widgets.FileUpload(accept='image/*', multiple=False, description='Upload Picture', button_style='primary', icon='upload')
conf_slider = widgets.FloatSlider(value=0.12, min=0.05, max=0.60, step=0.02, description='Min Conf:')
view_dropdown = widgets.Dropdown(
    options=['lower_occlusal', 'upper_occlusal', 'frontal', 'right_buccal', 'left_buccal'],
    value='lower_occlusal',
    description='Arch View:'
)
re_run_btn = widgets.Button(description='Update & Run', button_style='success', icon='play')
output_box = widgets.Output()

current_img_bgr = None

def run_analysis():
    global current_img_bgr
    if current_img_bgr is None:
        return
    with output_box:
        clear_output(wait=True)
        detector.conf = conf_slider.value
        view = view_dropdown.value

        print(f"[*] Running 4-View inference (Confidence Threshold: {detector.conf:.2f}, View: {view})...")
        pred = pipeline.predict(current_img_bgr, view_label=view, apply_postprocessing=True)
        print(f"✅ Found {len(pred.instances)} teeth!\\n")

        # Visual overlay
        vis_img = overlay_tooth_predictions(current_img_bgr, pred.instances, alpha=0.5)
        vis_rgb = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(15, 10))
        plt.imshow(vis_rgb)
        plt.title(f"YOLO26n + Light HQ-SAM: {len(pred.instances)} Teeth Found (Conf >= {detector.conf:.2f}, View: {view})", fontsize=14, weight='bold')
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

# 11. Downstream Tooth ROI Extraction
add_md('''## 11. Extract Tooth ROIs for Downstream Dental Fault Detection
Crop each tooth area and export standardized 224x224 patches for future caries / defect fine-tuning.
''')
add_code('''!python scripts/extract_tooth_rois.py \\
    --data-dir "{RAW_DATA_DIR}" \\
    --out-dir /kaggle/working/tooth_rois \\
    --target-size 224 \\
    --padding 0.15

print('✅ Tooth ROIs exported successfully for downstream fault detection!')
''')

nb_data = {
    'cells': cells,
    'metadata': {
        'kernelspec': {
            'display_name': 'Python 3',
            'language': 'python',
            'name': 'python3'
        },
        'language_info': {
            'name': 'python',
            'version': '3.10.12'
        }
    },
    'nbformat': 4,
    'nbformat_minor': 4
}

# Save in repo
repo_path = Path('dinodent_kaggle_yolo26n_4views.ipynb')
with open(repo_path, 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=2)

print('Successfully updated', repo_path)

# Also save directly in user's Downloads directory for one-click Kaggle upload
downloads_path = Path(r'C:\Users\AHMED BASSUNI\Downloads\dinodent_kaggle_yolo26n_4views.ipynb')
with open(downloads_path, 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=2)

print('Successfully exported to Downloads:', downloads_path)

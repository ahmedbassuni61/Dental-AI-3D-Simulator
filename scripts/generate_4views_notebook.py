import json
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

add_md('''# DinoDental: 4-View YOLO26n + Light HQ-SAM FDI Benchmark
### SegmentAnyTooth-Aligned Architecture: 4 Independent View Detectors & 16-Class Subsets

This notebook trains and benchmarks the **4-View YOLO26 Nano (`yolo26n`)** pipeline on **2x Tesla T4 GPUs**:
- **4 View Models**: Independent detectors for `Front` (16 classes), `Upper` (16 classes), `Lower` (16 classes), and `Right` (16 classes, left mirrored).
- **Light HQ-SAM (`vit_tiny`)**: High-fidelity promptable segmentation using ViT-Tiny.
- **80/10/10 Split**: 800 Train / 100 Val / 100 Test patient-disjoint split across 1,000 IOP-Compass patients.
- **Isolated HF Sync**: Checkpoints sync to `ahmedbassuni61/DinoDental` under `yolo26n_views/`, strictly preserving the root `best.pt`.
''')

add_md('## 1. Environment Setup & Dependency Installation')
add_code('''# Check Dual GPU availability
!nvidia-smi

# Install Ultralytics, Hugging Face Hub, and Light HQ-SAM
!pip install -q ultralytics huggingface_hub segment-anything-hq
!pip install -q pycocotools scipy pandas
''')

add_md('## 2. Clone Repository & Setup Environment')
add_code('''import os, sys
from pathlib import Path

# Clone DinoDental repository
if not os.path.exists('DinoDental'):
    !git clone -b feat/iop-compass-yolo11-sam https://github.com/ahmedbassuni61/DinoDental.git

os.chdir('DinoDental')
sys.path.insert(0, os.path.abspath('src'))
print("Working directory:", os.getcwd())
''')

add_md('## 3. Download IOP-Compass Dataset')
add_code('''# Download raw dataset if not already in Kaggle input
RAW_DATA_DIR = Path('/kaggle/input/iop-compass/IOP-Compass')
if not RAW_DATA_DIR.exists():
    RAW_DATA_DIR = Path('/kaggle/working/IOP-Compass')
    if not RAW_DATA_DIR.exists():
        print("[*] Downloading dataset...")
        from dinodental.utils.drive_downloader import download_file_from_google_drive
        # Add your download link or extract from Kaggle input
        pass

print("Raw data directory:", RAW_DATA_DIR)
''')

add_md('''## 4. Prepare 80/10/10 Patient-Disjoint Splits & 4 View-Specific Subsets
Exports 4 independent datasets into `data/yolo_views/{front, upper, lower, right}` with 16 classes each.
''')
add_code('''DATA_VIEWS_DIR = Path('/kaggle/working/data/yolo_views')

!python scripts/prepare_dataset.py \\
    --raw-dir "{RAW_DATA_DIR}" \\
    --output-dir "{DATA_VIEWS_DIR}" \\
    --view-mode views \\
    --task detect \\
    --n-train 800 \\
    --n-val 100 \\
    --n-test 100 \\
    --seed 42
''')

add_md('''## 5. Distributed Training: 4 View-Specific YOLO26n Detectors
Trains Front, Upper, Lower, and Right models on Dual T4 GPUs using native DDP (`device=[0, 1]`).
''')
add_code('''# Train all 4 view-specific YOLO26n models sequentially
!python scripts/train_view_models.py \\
    --view all \\
    --model yolo26n.pt \\
    --configs-dir configs/yolo_views \\
    --epochs 100 \\
    --batch 32 \\
    --imgsz 640 \\
    --device 0,1 \\
    --sync-hf \\
    --repo-id ahmedbassuni61/DinoDental
''')

add_md('''## 6. End-to-End Evaluation with Light HQ-SAM ViT-Tiny
Runs promptable instance segmentation on the 100-patient test set using Light HQ-SAM and reports FDI F1 scores.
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

detector = YoloToothDetector(weights=view_weights, device='cuda:0', conf=0.15)

# 2. Load Light HQ-SAM ViT-Tiny segmenter
segmenter = SamToothSegmenter(weights='vit_tiny', device='cuda:0', sam_batch_size=10)

# 3. Assemble End-to-End Pipeline
pipeline = ToothFdiPipeline(detector=detector, segmenter=segmenter)
print("4-View YOLO26n + Light HQ-SAM pipeline initialized successfully!")
''')

add_md('## 7. Interactive Inference & Visual Validation')
add_code('''import cv2
import matplotlib.pyplot as plt
from dinodental.utils.visualization import overlay_tooth_predictions

# Test inference on a sample image
sample_img = cv2.imread('data/sample_occlusal.jpg')
if sample_img is not None:
    pred = pipeline.predict(sample_img, view_label='lower_occlusal', apply_postprocessing=True)
    vis = overlay_tooth_predictions(sample_img, pred.instances)
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f"YOLO26n 4-View: {len(pred.instances)} Teeth Identified", fontsize=14)
    plt.axis('off')
    plt.show()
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

out_path = Path('dinodent_kaggle_yolo26n_4views.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=2)

print('Successfully created', out_path)

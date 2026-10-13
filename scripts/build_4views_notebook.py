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

# Cell 0
add_md('''# DinoDental: Shared-Encoder View-Specific YOLO26m FDI Benchmark on Kaggle
### Two-Stage Dental Transfer Learning: Inheriting 0.9356 mAP Base + 16-Class View Adaptations

This notebook implements the complete **Shared-Encoder YOLO26 Medium (`yolo26m`)** pipeline on **2x Tesla T4 GPUs**:
1. **Shared Dental Backbone**: Directly inherits your SOTA **0.9356 mAP** dental checkpoint (`best.pt`) pre-trained across all 4,000 images on the full IOP-Compass cohort.
2. **View-Specific Transfer Learning**: End-to-end fine-tuning for `Front` (full 32 permanent teeth, capturing all teeth revealed by cheek retractors), `Upper` (16 maxillary classes), and `Lower` (16 mandibular classes) with `patience=10`, `epochs=50`, `lr0=0.005`, and `batch=32`.
3. **Sub-10s Dataset Preparation**: Instant 0-byte symlink conversion with `--skip-lateral` and `--workers 4`.
4. **Hugging Face Isolated Sync**: Checkpoints sync to `ahmedbassuni61/DinoDental` under the separate subfolder `yolo26m_views/`, strictly preserving the root `best.pt`.
5. **Promptable SAM-B (`sam_b.pt`) & Interactive UI**: 3-panel comparative analysis and live upload testing.
''')

# Cell 1 & 2
add_md('## 1. Verify 2x T4 GPU Hardware')
add_code('''import torch
print('CUDA available:', torch.cuda.is_available())
print('Device count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
!nvidia-smi
''')

# Cell 3 & 4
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

# Cell 5 & 6
add_md('## 3. Zero-Headache Environment Setup')
add_code('''# Install Ultralytics and Hugging Face Hub
!pip install -q ultralytics huggingface_hub
!pip install -q pycocotools scipy pandas ipywidgets
''')

# Cell 7 & 8
add_md('## 4. Dataset Acquisition (Kaggle Input or Google Drive)')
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

# Cell 9 & 10
add_md('''## 5. Prepare Patient-Disjoint 80/10/10 Splits (Front, Upper, Lower)
Prepares 3 independent datasets into `data/yolo_views/{front, upper, lower}` (Front: full 32 permanent teeth; Upper & Lower: 16 classes each).
Right & Left lateral views are skipped for speed (`--skip-lateral` uses pure 0-byte symlinks, finishing in seconds).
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
    --workers 4 \\
    --skip-lateral \\
    --seed 42
''')

# Cell 11 & 12
add_md('''## 6. Distributed 2-GPU Training: Shared-Encoder YOLO26m with Early Stopping
Downloads your 0.9356 mAP SOTA dental checkpoint (`best.pt`) once as the shared backbone, then fine-tunes Front, Upper, and Lower models sequentially on Dual T4 GPUs using native DDP (`device=[0, 1]`) with `patience=10` and `lr0=0.005`.
Checkpoints are automatically synchronized to Hugging Face under the **`yolo26m_views/`** subfolder, **never overwriting root `best.pt`**.
''')
add_code('''import sys
from pathlib import Path

# Refresh code
!git -C /kaggle/working/DinoDental pull origin feat/iop-compass-yolo11-sam -q
for mod in list(sys.modules.keys()):
    if 'dinodental' in mod:
        del sys.modules[mod]

from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from dinodental.utils import HuggingFaceSync

# 1. Download shared dental encoder base (0.9356 mAP SOTA checkpoint)
print("[*] Downloading shared dental encoder from Hugging Face (best.pt)...")
SHARED_BASE_WEIGHTS = hf_hub_download(
    repo_id='ahmedbassuni61/DinoDental',
    filename='best.pt',
)
print(f"[✓] Shared dental backbone ready: {SHARED_BASE_WEIGHTS}")

# 2. Sequential fine-tuning of view models
VIEWS = ["front", "upper", "lower"]
PROJECT_DIR = '/kaggle/working/work_dirs/yolo26m_views'

for view in VIEWS:
    print(f"\\n{'='*70}\\n[*] Fine-Tuning YOLO26m View Detector from Shared Base: [{view.upper()}]\\n{'='*70}")
    
    model = YOLO(SHARED_BASE_WEIGHTS)
    dataset_yaml = f"/kaggle/working/data/yolo_views/{view}/data.yaml"
    RUN_NAME = f"yolo26m_{view}"
    RUN_DIR = f"{PROJECT_DIR}/{view}"
    
    # Configure Hugging Face Sync saving in separate 'yolo26m_views' folder
    hf_sync = HuggingFaceSync(
        run_dir=RUN_DIR,
        repo_id='ahmedbassuni61/DinoDental',
        secret_key='Hugging_face',
        runs_prefix='yolo26m_views',  # Isolated subfolder on Hugging Face!
        save_to_run_folder=True,      # Saves to yolo26m_views/<RUN_NAME>/best.pt
        update_overall_best=False,    # NEVER overwrite root best.pt!
    )
    hf_sync.attach(model)
    
    results = model.train(
        data=dataset_yaml,
        epochs=50,
        patience=10,
        lr0=0.005,
        imgsz=640,
        batch=32,
        device=[0, 1],
        workers=4,
        project=PROJECT_DIR,
        name=view,
        save=True,
        save_period=10,
        mosaic=0.5,
        mixup=0.1,
        degrees=10.0,
        translate=0.08,
        scale=0.15,
        shear=2.0,
        flipud=0.0,  # Zero vertical flips: preserve upper vs lower arch anatomy
        fliplr=0.0,  # Zero horizontal flips: preserve left vs right quadrant FDI labels
        hsv_h=0.015,
        hsv_s=0.2,
        hsv_v=0.2,
    )
    
    save_dir = getattr(results, "save_dir", None) or getattr(model.trainer, "save_dir", RUN_DIR)
    print(f"Completed [{view.upper()}]. Best weights saved to: {save_dir}")
    print(f"Synced to Hugging Face: https://huggingface.co/{hf_sync.repo_id}/tree/main/yolo26m_views/{RUN_NAME}")
''')

# Cell 13 & 14
add_md('''### Method 2: CLI launch via `scripts/train_view_models.py` (Alternative)
You can also launch view training directly from the command line:
''')
add_code('''# !python scripts/train_view_models.py \\
#     --view front \\
#     --model yolo26m.pt \\
#     --configs-dir configs/yolo_views \\
#     --epochs 50 \\
#     --patience 10 \\
#     --lr0 0.005 \\
#     --batch 32 \\
#     --device 0,1 \\
#     --sync-hf \\
#     --repo-id ahmedbassuni61/DinoDental
''')

# Cell 15 & 16
add_md('## 7. Interactive UI: Upload Picture & Test Pipeline with Light HQ-SAM')
add_code('''import ipywidgets as widgets
from IPython.display import display, clear_output
import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from huggingface_hub import hf_hub_download

from dinodental.models.yolo_detector import YoloToothDetector
from dinodental.models.sam_segmenter import SamToothSegmenter
from dinodental.models.tooth_pipeline import ToothFdiPipeline
from dinodental.utils.visualization import overlay_tooth_predictions

# 1. Load trained YOLO26m Detectors
view_weights = {}
for v in ['front', 'upper', 'lower']:
    local_best = Path(f'/kaggle/working/work_dirs/yolo26m_views/{v}/weights/best.pt')
    if local_best.exists():
        view_weights[v] = str(local_best)

if view_weights:
    print(f"[*] Using locally trained checkpoints for: {list(view_weights.keys())}")
    detector = YoloToothDetector(weights=view_weights, device=0, conf=0.10)
else:
    print("[*] Loading checkpoints from Hugging Face subfolder ('yolo26m_views')...")
    detector = YoloToothDetector.from_hf_views(
        repo_id='ahmedbassuni61/DinoDental',
        subfolder='yolo26m_views',
        device=0,
        conf=0.10,
    )

# 2. Load Promptable SAM Base (sam_b.pt)
segmenter = SamToothSegmenter(weights='sam_b.pt', device=0, sam_batch_size=10)
pipeline = ToothFdiPipeline(detector=detector, segmenter=segmenter)
print("Shared-Encoder YOLO26m + SAM-B pipeline initialized!")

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

def run_analysis():
    global current_img_bgr
    if current_img_bgr is None:
        return
    with output_box:
        clear_output(wait=True)
        detector.conf = conf_slider.value
        view = view_dropdown.value

        print(f"[*] Running 4-View inference (Confidence: {detector.conf:.2f}, View: {view})...")
        pred = pipeline.predict(current_img_bgr, view_label=view, apply_postprocessing=True)
        print(f"Found {len(pred.instances)} teeth!\\n")

        vis_img = overlay_tooth_predictions(current_img_bgr, pred.instances, alpha=0.5)
        vis_rgb = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(15, 10))
        plt.imshow(vis_rgb)
        plt.title(f"YOLO26n (4-View) + Light HQ-SAM: {len(pred.instances)} Teeth Found (Conf >= {detector.conf:.2f})", fontsize=14, weight='bold')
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

# Cell 17 & 18
add_md('''## 8. 3-Panel Side-by-Side Visualization (Raw Photo | Ground Truth | Model Predictions)
Displays 10 random images side-by-side using vibrant Golden-Ratio FDI color palette with large drop-shadow badges.
''')
add_code('''import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random
import colorsys
from dinodental.data.converter_yolo import ALL_FDI_LABELS, VIEW_FDI_LABELS, VIEW_CLASS_TO_FDI

# -------------------------------------------------------------------------
# 1. Configuration & Vibrant FDI Color Palette
# -------------------------------------------------------------------------
CONF_THRESHOLD = 0.15
N_SAMPLES = 10
RANDOM_SEED = 42

FDI_COLORS = {}
for i, fdi in enumerate(ALL_FDI_LABELS):
    hue = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.90, 0.95)
    FDI_COLORS[fdi] = (int(b * 255), int(g * 255), int(r * 255))

# -------------------------------------------------------------------------
# 2. Select Images across View Test Sets
# -------------------------------------------------------------------------
VIEW_DIRS = [
    (v, img_dir, lbl_dir)
    for v, img_dir, lbl_dir in [
        ('lower_occlusal', Path('/kaggle/working/data/yolo_views/lower/images/test'), Path('/kaggle/working/data/yolo_views/lower/labels/test')),
        ('upper_occlusal', Path('/kaggle/working/data/yolo_views/upper/images/test'), Path('/kaggle/working/data/yolo_views/upper/labels/test')),
        ('frontal',        Path('/kaggle/working/data/yolo_views/front/images/test'), Path('/kaggle/working/data/yolo_views/front/labels/test')),
        ('right_buccal',   Path('/kaggle/working/data/yolo_views/right/images/test'), Path('/kaggle/working/data/yolo_views/right/labels/test')),
    ]
    if img_dir.exists()
]

all_items = []
for view_name, img_dir, lbl_dir in VIEW_DIRS:
    if img_dir.exists():
        for p in img_dir.glob('*.*'):
            if p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                all_items.append((view_name, p, lbl_dir / f"{p.stem}.txt"))

if not all_items:
    fallback_img = Path('/kaggle/working/data/yolo_unified/images/val')
    fallback_lbl = Path('/kaggle/working/data/yolo_unified/labels/val')
    if fallback_img.exists():
        for p in fallback_img.glob('*.*'):
            if p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                all_items.append(('lower_occlusal', p, fallback_lbl / f"{p.stem}.txt"))

print(f"[*] Found {len(all_items)} candidate images across test sets.")
if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)
selected_items = random.sample(all_items, min(N_SAMPLES, len(all_items)))

# -------------------------------------------------------------------------
# 3. Drawing Helpers
# -------------------------------------------------------------------------
def draw_large_fdi_badge(img, text, pt, bg_color, text_color=(255, 255, 255), scale=0.85, thick=2):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = pt
    H, W = img.shape[:2]
    x = max(6, min(x, W - tw - 10))
    y = max(th + 10, min(y, H - 8))
    cv2.rectangle(img, (x - 3, y - th - 7), (x + tw + 7, y + 5), (0, 0, 0), -1)
    cv2.rectangle(img, (x - 1, y - th - 5), (x + tw + 5, y + 3), bg_color, -1)
    cv2.putText(img, text, (x + 2, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thick, cv2.LINE_AA)

def load_ground_truth(label_path, img_w, img_h, view_name):
    if not label_path.exists():
        return [], []
    boxes, fdis = [], []
    v_key = 'lower' if 'lower' in view_name else ('upper' if 'upper' in view_name else ('front' if 'front' in view_name else 'right'))
    cls_map = VIEW_CLASS_TO_FDI.get(v_key, {})
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
                x1 = int((xc - w / 2) * img_w)
                y1 = int((yc - h / 2) * img_h)
                x2 = int((xc + w / 2) * img_w)
                y2 = int((yc + h / 2) * img_h)
                boxes.append([x1, y1, x2, y2])
                fdi = cls_map.get(cls_id, cls_id)
                fdis.append(fdi)
    return boxes, fdis

# -------------------------------------------------------------------------
# 4. Render 3-Panel Side-by-Side Plots
# -------------------------------------------------------------------------
for idx, (view_name, img_path, lbl_path) in enumerate(selected_items):
    img_bgr = cv2.imread(str(img_path))
    H, W = img_bgr.shape[:2]

    raw_vis = img_bgr.copy()
    gt_vis = img_bgr.copy()
    pred_vis = img_bgr.copy()

    # Ground Truth Panel
    gt_boxes, gt_fdis = load_ground_truth(lbl_path, W, H, view_name)
    for box, fdi in zip(gt_boxes, gt_fdis):
        x1, y1, x2, y2 = box
        color = FDI_COLORS.get(fdi, (0, 255, 0))
        cv2.rectangle(gt_vis, (x1, y1), (x2, y2), color, 3)
        draw_large_fdi_badge(gt_vis, f"#{fdi}", (x1, y1), bg_color=color, scale=0.85, thick=2)

    # Model Predictions Panel
    pred_res = detector.predict(img_bgr, view_label=view_name)
    for det in pred_res.detections:
        if det.score < CONF_THRESHOLD or det.fdi is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        color = FDI_COLORS.get(det.fdi, (0, 255, 0))
        cv2.rectangle(pred_vis, (x1, y1), (x2, y2), color, 3)
        draw_large_fdi_badge(pred_vis, f"#{det.fdi} ({int(det.score * 100)}%)", (x1, y1), bg_color=color, scale=0.85, thick=2)

    raw_rgb = cv2.cvtColor(raw_vis, cv2.COLOR_BGR2RGB)
    gt_rgb = cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB)
    pred_rgb = cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(32, 10))
    axes[0].imshow(raw_rgb)
    axes[0].set_title("RAW PATIENT PHOTO", fontsize=16, weight="bold", pad=12)
    axes[0].axis("off")

    axes[1].imshow(gt_rgb)
    axes[1].set_title(f"GROUND TRUTH ({len(gt_boxes)} Teeth Annotations)", fontsize=16, weight="bold", pad=12, color="navy")
    axes[1].axis("off")

    n_pred = sum(1 for d in pred_res.detections if d.score >= CONF_THRESHOLD)
    axes[2].imshow(pred_rgb)
    axes[2].set_title(f"SHARED-ENCODER YOLO26m PREDICTIONS ({n_pred} Teeth @ Conf >= {CONF_THRESHOLD:.2f})", fontsize=16, weight="bold", pad=12, color="darkgreen")
    axes[2].axis("off")

    plt.suptitle(f"[{idx+1}/{len(selected_items)}] View: {view_name.upper()} | Patient: {img_path.name}", fontsize=20, weight="bold", y=0.98)
    plt.tight_layout()
    plt.show()
''')

# Cell 19 & 20
add_md('## 9. Extract Tooth ROIs for Downstream Dental Fault Detection')
add_code('''!python scripts/extract_tooth_rois.py \\
    --data-dir "{RAW_DATA_DIR}" \\
    --out-dir /kaggle/working/tooth_rois \\
    --patch-size 224 \\
    --context-pad 0.20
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

# 1. Save to DinoDental repo
p1 = Path('dinodent_kaggle_yolo26n_4views.ipynb')
with open(p1, 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=2)
print('Saved', p1)

# 2. Save to Downloads folder
p2 = Path(r'c:\Users\AHMED BASSUNI\Downloads\dinodent_kaggle_yolo26n_4views.ipynb')
with open(p2, 'w', encoding='utf-8') as f:
    json.dump(nb_data, f, indent=2)
print('Saved', p2)

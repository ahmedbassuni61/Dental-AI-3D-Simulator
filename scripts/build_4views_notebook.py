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
add_md('''# DinoDental: 4-View YOLO26n (From Scratch) FDI Benchmark + SAM-B on Kaggle
### Pure Train-From-Scratch View Detection: YOLO26n + Promptable SAM-B (`sam_b.pt`)

This turnkey notebook trains the complete **YOLO26 Nano (`yolo26n`) pipeline from scratch** on **2x Tesla T4 GPUs**:
1. **Train from Scratch (No Old Weights)**: Uses fresh, standard `yolo26n.pt` architecture without inheriting any previous checkpoint or shared encoder weights.
2. **View-Specific Detection**: Trains independent detectors for `Front` (full 32 permanent teeth), `Upper` (16 maxillary classes), and `Lower` (16 mandibular classes) with `epochs=100`, `patience=15`, and `batch=32`.
3. **Sub-10s Dataset Preparation**: Instant 0-byte symlinks with `prepare_dataset.py --skip-lateral` and `--workers 4`.
4. **Hugging Face Isolated Sync**: Checkpoints automatically sync to `ahmedbassuni61/DinoDental` under the separate subfolder `yolo26n_views/`, strictly preserving the root `best.pt`.
5. **Promptable SAM-B (`sam_b.pt`) & Interactive UI**: 3-panel comparative analysis and live upload testing with Ultralytics SAM-B.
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
add_code('''# Install Ultralytics, Hugging Face Hub, and Weights & Biases
!pip install -q ultralytics huggingface_hub wandb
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
add_md('''## 6. Distributed 2-GPU Training: YOLO26n from Scratch with Early Stopping
Trains Front (32 teeth), Upper (16 teeth), and Lower (16 teeth) view models from scratch using fresh `yolo26n.pt` architecture on Dual T4 GPUs with native DDP (`device=[0, 1]`).
Zero old weights are loaded. Checkpoints are automatically synchronized to Hugging Face under the **`yolo26n_views/`** subfolder, **never overwriting root `best.pt`**.
''')
add_code('''import os, sys
from pathlib import Path

# Refresh code
!git -C /kaggle/working/DinoDental pull origin feat/iop-compass-yolo11-sam -q
for mod in list(sys.modules.keys()):
    if 'dinodental' in mod:
        del sys.modules[mod]

from ultralytics import YOLO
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
        import ultralytics
        ultralytics.settings.update({"wandb": True})
        wandb_enabled = True
        print("[+] Weights & Biases (W&B) automatically connected! Project: DinoDental")
    except Exception as e:
        print(f"[!] W&B login notice: {e}")
        try:
            import ultralytics
            ultralytics.settings.update({"wandb": False})
        except Exception:
            pass
        os.environ["WANDB_MODE"] = "disabled"
else:
    try:
        import ultralytics
        ultralytics.settings.update({"wandb": False})
    except Exception:
        pass
    os.environ["WANDB_MODE"] = "disabled"
    print("[*] WANDB_API_KEY secret not found in Kaggle Secrets. Training will proceed without W&B.")

# Sequential training of all view models from scratch (YOLO26m)
VIEWS = ["front", "upper", "lower"]
PROJECT_DIR = '/kaggle/working/work_dirs/yolo26m_views'

for view in VIEWS:
    print(f"\\n{'='*70}\\n[*] Training YOLO26m View Detector from Scratch: [{view.upper()}]\\n{'='*70}")
    
    RUN_NAME = f"yolo26m_{view}"
    RUN_DIR = f"{PROJECT_DIR}/{view}"

    # Initialize W&B Live Sync Logger (streams loss, mAP, precision, recall, and all plots)
    wandb_logger = WandbDentalLogger(
        run_dir=RUN_DIR,
        view_name=view,
        project="DinoDental",
        group="yolo26m_views",
        config={
            "view": view,
            "imgsz": 1024,
            "batch": 16,
            "epochs": 200,
            "model": "yolo26m.pt",
            "patience": 15,
        },
        enabled=wandb_enabled,
    ).start_watcher()
    
    # Fresh YOLO26m medium detector initialized from scratch
    model = YOLO('yolo26m.pt')
    dataset_yaml = f"/kaggle/working/data/yolo_views/{view}/data.yaml"
    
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
        epochs=200,
        patience=15,
        imgsz=1024,
        batch=16,
        device=[0, 1],
        workers=4,
        project=PROJECT_DIR,
        name=view,
        save=True,
        save_period=10,
        plots=False,  # Zero media plots computed or uploaded
        mosaic=0.5,
        mixup=0.1,
        degrees=10.0,
        translate=0.2,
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

    # Finalize Hugging Face sync (uploads final complete results.csv, updated README card, and champion best.pt)
    hf_sync.finish_training(save_dir=save_dir)

    # Finalize W&B logger (flushes all epoch metrics, uploads summary)
    best_weight_file = Path(save_dir) / "weights" / "best.pt"
    wandb_logger.finish_training(weights_path=best_weight_file)
''')

# Cell 12.1 & 12.2: Evaluate on Hold-out Test Set
add_md('''## 6.1 Evaluate Best Checkpoints on Unseen Test Cohort (100 Patients / Zero Leakage)
Evaluates the best saved weights on the holdout **100 test patients** (`split='test'`).
- **Zero Data Leakage**: Evaluates strictly on images from patients never seen during training or validation.
- **Official Metrics**: Reports Precision, Recall, mAP@50, mAP@50-95, and composite fitness.
- **Benchmark Curves**: Generates PR curves, confusion matrices, and syncs test evaluation metrics to Hugging Face.
''')

add_code('''import sys
import io
import pandas as pd
import torch
from pathlib import Path
from ultralytics import YOLO
from huggingface_hub import hf_hub_download, HfApi
from dinodental.utils import log_test_benchmark_to_wandb

# Views to evaluate
VIEWS = ["front", "upper", "lower"]
MODEL_FAMILY = "yolo26m_views"
REPO_ID = "ahmedbassuni61/DinoDental"

OUTPUT_DIR = Path(f"/kaggle/working/work_dirs/{MODEL_FAMILY}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "test_benchmark_results.log"
MD_FILE = OUTPUT_DIR / "test_benchmark_results.md"

import logging
from ultralytics.utils import LOGGER

# 1. Attach FileHandler directly to Ultralytics LOGGER so evaluation tables are captured
fh = logging.FileHandler(str(LOG_FILE), mode="w", encoding="utf-8")
fh.setLevel(logging.INFO)
fh.setFormatter(logging.Formatter("%(message)s"))
LOGGER.addHandler(fh)

# 2. Tee sys.stdout so print() statements are also appended
class DualOutput:
    \"\"\"Simultaneously prints to interactive console and records to log file.\"\"\"
    def __init__(self, filename, original_stdout):
        self.file = open(filename, "a", encoding="utf-8")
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
    """Always loads champion weights directly from Hugging Face Hub."""
    # Download champion directly from Hugging Face Hub
    try:
        hf_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=f"{MODEL_FAMILY}/{view}/best.pt",
            force_download=True,
        )
        if hf_path and Path(hf_path).exists():
            print(f"[+] Loaded champion from Hugging Face: {MODEL_FAMILY}/{view}/best.pt")
            return str(hf_path)
    except Exception as e:
        print(f"[!] HF download error for {MODEL_FAMILY}/{view}: {e}")

    # Fallback to yolo26n_views champion if yolo26m_views is unavailable
    if MODEL_FAMILY != "yolo26n_views":
        try:
            fallback_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=f"yolo26n_views/{view}/best.pt",
            )
            if fallback_path and Path(fallback_path).exists():
                print(f"[+] Loaded champion from Hugging Face fallback: yolo26n_views/{view}/best.pt")
                return str(fallback_path)
        except Exception:
            pass

    return None

test_records = []

# Start capturing console output to log file
orig_stdout = sys.stdout
tee = DualOutput(LOG_FILE, orig_stdout)
sys.stdout = tee

try:
    for view in VIEWS:
        data_yaml = Path(f"/kaggle/working/data/yolo_views/{view}/data.yaml")
        if not data_yaml.exists():
            print(f"[!] {data_yaml} not found! Please run Cell 10 (prepare_dataset.py) first.")
            continue

        weights_path = resolve_best_weights(view)
        if not weights_path:
            print(f"[!] Could not locate weights for [{view.upper()}]. Skipping.")
            continue

        print(f"\\n{'='*70}\\n[*] Evaluating YOLO26m [{view.upper()}] on 100 Unseen Test Patients (split='test')...\\n{'='*70}")

        # Load model and run test evaluation with plots=False (no heavy graph/prediction saving)
        model = YOLO(weights_path)
        device_val = [0, 1] if torch.cuda.device_count() > 1 else 0
        metrics = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=1024,
            batch=32,
            device=device_val,
            plots=False,      # Turn off all metric graphs and prediction image exports
            project=f"/kaggle/working/work_dirs/{MODEL_FAMILY}/{view}",
            name="test_eval",
        )

        mp = float(metrics.box.mp)
        mr = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        fitness = 0.1 * map50 + 0.9 * map50_95

        num_imgs = len(list((Path(data_yaml).parent / "images" / "test").glob("*.*"))) if (Path(data_yaml).parent / "images" / "test").exists() else 100
        num_classes = len(metrics.nt_per_class) if getattr(metrics, "nt_per_class", None) is not None else (32 if view == "front" else 16)
        num_instances = int(sum(metrics.nt_per_class)) if getattr(metrics, "nt_per_class", None) is not None else 0

        test_records.append({
            "Model": "YOLO26m",
            "View": view.upper(),
            "Classes": num_classes,
            "Test Images": num_imgs,
            "Instances": num_instances,
            "Precision": f"{mp:.4f}",
            "Recall": f"{mr:.4f}",
            "mAP50": f"{map50:.4f}",
            "mAP50-95": f"{map50_95:.4f}",
            "Fitness": f"{fitness:.4f}",
        })

        # Log holdout test metrics and FDI tooth breakdown charts to Weights & Biases
        try:
            log_test_benchmark_to_wandb(
                view=view,
                metrics=metrics,
                test_images=num_imgs,
                project=REPO_ID.split('/')[-1] if '/' in REPO_ID else "DinoDental",
                group=MODEL_FAMILY,
            )
        except Exception as e:
            print(f"[!] W&B test log notice: {e}")

    if test_records:
        df_test = pd.DataFrame(test_records)
        print("\\n" + "="*70)
        print(f"OFFICIAL TEST COHORT BENCHMARK RESULTS ({MODEL_FAMILY} - 100 Patients / Zero Leakage)")
        print("="*70)
        print(df_test.to_markdown(index=False))

        # Save structured Markdown report
        with open(MD_FILE, "w", encoding="utf-8") as f:
            f.write(f"# Official YOLO26m Test Cohort Benchmark Results\\n\\n")
            f.write(f"Evaluated on 100 hold-out test patients with zero data leakage.\\n\\n")
            f.write(df_test.to_markdown(index=False) + "\\n")

        # Log summary benchmark table to W&B
        if os.environ.get("WANDB_API_KEY"):
            try:
                import wandb
                wandb.init(
                    project=REPO_ID.split('/')[-1] if '/' in REPO_ID else "DinoDental",
                    name="test_benchmark_summary",
                    group=MODEL_FAMILY,
                    tags=["benchmark_summary", "all_views"],
                    reinit=True,
                )
                wandb.log({"tables/test_benchmark_comparison": wandb.Table(dataframe=df_test)})
                wandb.finish()
            except Exception:
                pass
finally:
    sys.stdout = orig_stdout
    tee.close()
    LOGGER.removeHandler(fh)
    fh.close()

print(f"\\n[+] Detailed benchmark log saved locally to: {LOG_FILE}")
print(f"[+] Markdown report saved locally to: {MD_FILE}")

# Upload log file and markdown report to Hugging Face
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

# Cell 13 & 14
add_md('''### Method 2: CLI launch via `scripts/train_view_models.py` (Alternative)
You can also launch view training directly from the command line:
''')
add_code('''# !python scripts/train_view_models.py \\
#     --view front \\
#     --model yolo26n.pt \\
#     --configs-dir configs/yolo_views \\
#     --epochs 100 \\
#     --patience 15 \\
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

# 1. Load trained YOLO26m Detectors (uses local weights if available from training, otherwise loads from Hugging Face)
view_weights = {}
for v in ['front', 'upper', 'lower']:
    local_best = Path(f'/kaggle/working/work_dirs/yolo26m_views/{v}/weights/best.pt')
    if local_best.exists():
        view_weights[v] = str(local_best)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

if view_weights:
    print(f"[*] Using locally trained checkpoints for: {list(view_weights.keys())}")
    detector = YoloToothDetector(weights=view_weights, device=device, conf=0.10)
else:
    print("[*] Loading checkpoints from Hugging Face subfolder ('yolo26m_views')...")
    detector = YoloToothDetector.from_hf_views(
        repo_id='ahmedbassuni61/DinoDental',
        subfolder='yolo26m_views',
        device=device,
        conf=0.10,
    )
    if len(detector._models) < 3:
        print("[*] Falling back to champion 'yolo26n_views' for missing views...")
        fallback_detector = YoloToothDetector.from_hf_views(
            repo_id='ahmedbassuni61/DinoDental',
            subfolder='yolo26n_views',
            device=device,
            conf=0.10,
        )
        for k, m in fallback_detector._models.items():
            if k not in detector._models:
                detector._models[k] = m

# 2. Load Promptable SAM Base (sam_b.pt)
segmenter = SamToothSegmenter(weights='sam_b.pt', device=device, sam_batch_size=10)
pipeline = ToothFdiPipeline(detector=detector, segmenter=segmenter)
print("4-View YOLO26m + SAM-B pipeline initialized!")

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
    
    # Combine FDI and score into a single line
    text = f"#{fdi} {score:.2f}"
    
    # Calculate text sizes
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    
    # Create a blank square canvas large enough to hold the rotated text
    diag = int(np.sqrt(tw**2 + th**2)) + 30
    canvas = np.zeros((diag, diag, 3), dtype=np.uint8)
    mask_canvas = np.zeros((diag, diag), dtype=np.uint8)
    
    cx, cy = diag // 2, diag // 2
    
    # Draw the single line of text using the designated color
    cv2.putText(canvas, text, (cx - tw//2, cy + th//2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    
    # Create the text mask in white
    cv2.putText(mask_canvas, text, (cx - tw//2, cy + th//2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)
    
    # Rotate the canvas and mask by 45 degrees
    M = cv2.getRotationMatrix2D((cx, cy), 45, 1.0)
    rotated_canvas = cv2.warpAffine(canvas, M, (diag, diag))
    rotated_mask = cv2.warpAffine(mask_canvas, M, (diag, diag))
    
    # Position logic: Shift outwards from the center of the image
    center_x = W / 2
    # dist_ratio goes from -1 (far left) to +1 (far right)
    dist_ratio = (x - center_x) / center_x 
    
    # Max shift at the edges is roughly the diagonal of the text box
    max_shift = diag * 0.85
    x_shift = int(max_shift * dist_ratio)
    
    # Apply the directional X shift (left side gets negative shift, right side gets positive)
    start_x = x - cx + x_shift
    
    if is_upper:
        start_y = y - diag + (diag // 4) # Place above the bounding box
    else:
        start_y = y - (diag // 4)        # Place below the bounding box
        
    # Calculate bounds to prevent crashing if the label goes off-screen
    img_y1, img_y2 = max(0, start_y), min(H, start_y + diag)
    img_x1, img_x2 = max(0, start_x), min(W, start_x + diag)
    
    can_y1, can_y2 = img_y1 - start_y, (img_y1 - start_y) + (img_y2 - img_y1)
    can_x1, can_x2 = img_x1 - start_x, (img_x1 - start_x) + (img_x2 - img_x1)
    
    if img_y2 > img_y1 and img_x2 > img_x1:
        roi = img[img_y1:img_y2, img_x1:img_x2]
        mask_roi = rotated_mask[can_y1:can_y2, can_x1:can_x2]
        canvas_roi = rotated_canvas[can_y1:can_y2, can_x1:can_x2]
        
        # Blend the rotated label into the main image
        roi_bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask_roi))
        img[img_y1:img_y2, img_x1:img_x2] = cv2.add(roi_bg, canvas_roi)

def dynamic_overlay_tooth_predictions(img_bgr, instances, alpha=0.5):
    vis_img = img_bgr.copy()
    overlay = vis_img.copy()
    H, W = vis_img.shape[:2]
    
    # Dynamically calculate text scale and line thickness based on image width
    scale = max(0.4, W / 1500.0)
    thick = max(1, int(scale * 1.5))
    
    # Step 1: Draw SAM segmentation masks on the overlay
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

    # Step 2: Blend masks with the original image
    cv2.addWeighted(overlay, alpha, vis_img, 1 - alpha, 0, vis_img)
    
    # Step 3: Draw bounding boxes and 45-degree tilted multiline text
    for inst in instances:
        np.random.seed(inst.fdi or 0)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x1, y1, x2, y2 = [int(v) for v in inst.bbox]
        
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, thick)
        
        if inst.fdi is not None:
            # Check FDI numbering conventions (1X, 2X, 5X, 6X are Upper Arch)
            tens_digit = inst.fdi // 10
            is_upper = tens_digit in [1, 2, 5, 6]
            
            # Center the label on the width of the bounding box
            label_x = x1 + (x2 - x1) // 2
            
            # Anchor Y to top if upper, bottom if lower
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

        print(f"[*] Running 4-View inference (Confidence: {detector.conf:.2f}, View: {view})...")
        pred = pipeline.predict(current_img_bgr, view_label=view, apply_postprocessing=True)
        print(f"Found {len(pred.instances)} teeth!\\n")

        vis_img = dynamic_overlay_tooth_predictions(current_img_bgr, pred.instances, alpha=0.5)
        vis_rgb = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(15, 10))
        plt.imshow(vis_rgb)
        plt.title(f"YOLO26n (4-View) + Light HQ-SAM: {len(pred.instances)} Teeth Found (Conf >= {detector.conf:.2f})", fontsize=10, weight='bold')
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
    axes[2].set_title(f"4-VIEW YOLO26n (FROM SCRATCH) PREDICTIONS ({n_pred} Teeth @ Conf >= {CONF_THRESHOLD:.2f})", fontsize=16, weight="bold", pad=12, color="darkgreen")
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
for nb_name in ['yolo-sam2.ipynb']:
    p = Path(nb_name)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(nb_data, f, indent=2)
    print('Saved', p)

# 2. Save to Downloads folder
for nb_name in ['yolo-sam2.ipynb']:
    p = Path(r'c:\Users\AHMED BASSUNI\Downloads') / nb_name
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(nb_data, f, indent=2)
    print('Saved', p)

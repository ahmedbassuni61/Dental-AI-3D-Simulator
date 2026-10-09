# 5. Hugging Face Hub Integration & Interactive UI

## 5.1 Automated Hugging Face Hub Synchronization

To ensure training artifacts are preserved outside of transient cloud environments (e.g. Kaggle session resets), we built automated synchronization directly into the MMEngine training loop.

- **Target Repository**: [`ahmedbassuni61/DinoDental`](https://huggingface.co/ahmedbassuni61/DinoDental)
- **Authentication**: Authenticates securely using Kaggle Secrets (`Hugging_face`) or environment variables (`HF_TOKEN`), without hardcoding tokens in code.

### The Hook Execution Timing Challenge
In MMEngine, the built-in `CheckpointHook` saves weights at `VERY_LOW` priority ($90$). A naive hook running at default `NORMAL` ($50$) priority in `after_val_epoch` would attempt to upload files before `CheckpointHook` had flushed the `.pth` weights to disk.

### The Solution: `HuggingFaceUploadHook`
Implemented in [`detection/tools/train.py`](../detection/tools/train.py):
1. Sets `priority = 'LOWEST'` ($100$).
2. Scans `runner.work_dir` at the start of each epoch (`before_train_epoch`) for any newly written `best_*.pth` or `epoch_*.pth` files.
3. Performs a final upload sweep in `after_run` when training completes.
4. Namespaces models according to `work_dir`:
   - 9-class checkpoints $\rightarrow$ `alphadent_det_vits_lora/`
   - 4-class checkpoints $\rightarrow$ `alphadent_det_vits_lora_4cls/`

### Standalone Sync Tool: `tools/upload_to_hf.py`
For manual or bulk uploads from the terminal:
```bash
python tools/upload_to_hf.py /kaggle/working/work_dirs/alphadent_det_vits_lora_4cls
```

---

## 5.2 Universal Single-Image Prediction Engine (`detection/tools/predict.py`)

We built a modular, standalone inference tool in [`detection/tools/predict.py`](../detection/tools/predict.py) with the following features:

### 1. Dynamic Class Count & Palette Resolution
The engine inspects the model's metadata and RoI head at runtime:
- If `num_classes == 4`: Uses `['Abrasion', 'Filling', 'Crown', 'Caries']` and distinct 4-color palette.
- If `num_classes == 9`: Uses the full 9-class schema and palette.
- Automatically handles any config/checkpoint without code changes.

### 2. Auto-Resolving Hugging Face Checkpoints
If `--checkpoint` is passed as a Hugging Face tag (or if the local file is missing), `resolve_checkpoint()` queries the Hugging Face API, downloads the best checkpoint into cache, and loads it.

### 3. Matplotlib Subprocess Isolation
Subprocesses launched from Jupyter notebooks inherit `MPLBACKEND = 'module://matplotlib_inline.backend_inline'`. When MMDetection imports matplotlib, this triggers a backend crash. `predict.py` forces `os.environ['MPLBACKEND'] = 'Agg'` before importing dependencies, eliminating backend conflicts.

### 4. Robust Image Decoding (WebP, PNG, JPG)
Rather than relying on `cv2.imread()` (which fails on `.webp` when OpenCV is built without webp codecs), the engine decodes via `PIL.Image.open().convert('RGB')`.

---

## 5.3 Interactive Jupyter Notebook UI

We embedded an interactive widget inside [`dinodent.ipynb`](../dinodent.ipynb) allowing clinicians and researchers to test the model with zero command-line interaction:

```
┌────────────────────────────────────────────────────────┐
│  [📁 Upload Tooth]     [🔍 Run DinoDental (4-Class)]   │
└────────────────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────┬──────────────────────────────┐
│    Original Tooth Photo      │    DinoDental Predictions    │
│                              │  (Masks + Bounding Boxes)    │
│                              │                              │
│                              │     [Caries 88%]             │
│                              │     [Filling 94%]            │
└──────────────────────────────┴──────────────────────────────┘
```

### UI Implementation Code:
```python
import ipywidgets as widgets
from IPython.display import display, clear_output
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

uploader = widgets.FileUpload(accept='image/*', multiple=False, description='📁 Upload Tooth')
predict_btn = widgets.Button(description='🔍 Run DinoDental', button_style='success')
output_area = widgets.Output()

def on_predict_clicked(b):
    with output_area:
        clear_output()
        if not uploader.value:
            print("Please upload an image first!")
            return
        
        # Save uploaded bytes and run predict.py
        ...
        
predict_btn.on_click(on_predict_clicked)
display(widgets.HBox([uploader, predict_btn]))
display(output_area)
```

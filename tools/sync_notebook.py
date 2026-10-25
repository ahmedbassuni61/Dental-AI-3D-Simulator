import json
from pathlib import Path

def update_notebook(path_str):
    p = Path(path_str)
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Update Cell 2 (Secrets bridge)
    cell2_code = """import os, torch
from pathlib import Path

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device Count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
!nvidia-smi

# ==============================================================================
# 🔑 EXTRACT KAGGLE SECRETS & WRITE SECRETS BRIDGE FILE
# ==============================================================================
secrets = {}
try:
    from kaggle_secrets import UserSecretsClient
    usc = UserSecretsClient()
    for k in ["Hugging_face", "HUGGINGFACE_HUB_TOKEN", "HF_TOKEN", "WANDB_API_KEY", "wandb_api", "Github_key"]:
        try:
            val = usc.get_secret(k)
            if val:
                secrets[k] = val
        except Exception:
            pass
except Exception as e:
    print(f"[Notice] kaggle_secrets: {e}")

hf_token = secrets.get("Hugging_face") or secrets.get("HUGGINGFACE_HUB_TOKEN") or secrets.get("HF_TOKEN") or os.environ.get("HF_TOKEN")
wandb_key = secrets.get("WANDB_API_KEY") or secrets.get("wandb_api") or os.environ.get("WANDB_API_KEY")
github_key = secrets.get("Github_key") or os.environ.get("Github_key")

# Write /kaggle/working/secrets.env so both root & micromamba env can read it
env_file = Path("/kaggle/working/secrets.env")
lines = []
if hf_token:
    lines.extend([f'export HF_TOKEN="{hf_token}"', f'export HUGGING_FACE="{hf_token}"', f'export HUGGINGFACE_HUB_TOKEN="{hf_token}"'])
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HUGGING_FACE"] = hf_token
if wandb_key:
    lines.append(f'export WANDB_API_KEY="{wandb_key}"')
    os.environ["WANDB_API_KEY"] = wandb_key
if github_key:
    lines.append(f'export Github_key="{github_key}"')
    os.environ["Github_key"] = github_key

env_file.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
print(f"\\n🔐 Secrets Bridged to {env_file}:")
print(f"  • Hugging Face Token : {'CONNECTED ✅' if hf_token else 'NOT FOUND ⚠️'}")
print(f"  • W&B API Key        : {'CONNECTED ✅' if wandb_key else 'NOT FOUND ⚠️'}")
print(f"  • GitHub Key         : {'CONNECTED ✅' if github_key else 'PUBLIC'}")
"""
    nb["cells"][2]["source"] = [line + "\n" for line in cell2_code.strip().split("\n")]

    # Update Cell 10 (Fast test run cell with env secrets loading)
    cell10_code = """import os
from pathlib import Path

ENV_PYTHON = "/opt/conda/envs/dinodental/bin/python"
CONFIG_FILE = "DinoDental/detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"
WORK_DIR = "/kaggle/working/work_dirs/dinov3b_test_run"

# Load bridged secrets into environment for subprocess
sec_path = Path("/kaggle/working/secrets.env")
if sec_path.exists():
    for line in sec_path.read_text().splitlines():
        if "=" in line:
            clean_line = line.replace("export ", "").strip()
            k, v = clean_line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip("'\"")

# Ensure Conda Python has logged in to Hugging Face and W&B
hf_token = os.environ.get("HF_TOKEN")
wandb_key = os.environ.get("WANDB_API_KEY")
if hf_token:
    os.system(f"{ENV_PYTHON} -c \\\"from huggingface_hub import login; login('{hf_token}', add_to_git_credential=True)\\\")
if wandb_key:
    os.system(f"{ENV_PYTHON} -c \\\"import wandb; wandb.login(key='{wandb_key}')\\\"")

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["DINOV3_PATH"] = "/kaggle/working/dinov3"
os.environ["PYTHONPATH"] = f"/kaggle/working/DinoDental/detection:/kaggle/working/DinoDental:{os.environ.get('PYTHONPATH', '')}"

print("=" * 80)
print("⚡ LAUNCHING FAST 2-EPOCH TEST RUN (100 TRAIN IMAGES, 20 VAL IMAGES)")
print("=" * 80)

!{ENV_PYTHON} DinoDental/detection/tools/train.py {CONFIG_FILE} \\
    --work-dir {WORK_DIR} \\
    --cfg-options train_cfg.max_epochs=2 \\
                  param_scheduler.1.end=2 \\
                  train_dataloader.dataset.indices=100 \\
                  val_dataloader.dataset.indices=20
"""
    nb["cells"][10]["source"] = [line + "\n" for line in cell10_code.strip().split("\n")]

    # Update Cell 11: IMG_SCALE = (640, 640), num_workers=4, OptimWrapper, score_thr
    cell11_text = "".join(nb["cells"][11]["source"])
    cell11_text = cell11_text.replace("IMG_SCALE = (1024, 1024)", "IMG_SCALE = (640, 640)")
    cell11_text = cell11_text.replace("num_workers=2,", "num_workers=4,")
    cell11_text = cell11_text.replace("type='AmpOptimWrapper',\n    loss_scale='dynamic',", "type='OptimWrapper',")
    cell11_text = cell11_text.replace("score_thr=0.05,", "score_thr=0.01,")
    cell11_text = cell11_text.replace("filter_cfg=dict(filter_empty_gt=True, min_size=16),", "filter_cfg=dict(filter_empty_gt=False),")

    # Add secrets bridge inside Cell 11 before launch
    secrets_injection = """
# Load bridged secrets into environment for subprocess
sec_path = Path("/kaggle/working/secrets.env")
if sec_path.exists():
    for line in sec_path.read_text().splitlines():
        if "=" in line:
            clean_line = line.replace("export ", "").strip()
            k, v = clean_line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip("'\\\"")

hf_token = os.environ.get("HF_TOKEN")
wandb_key = os.environ.get("WANDB_API_KEY")
if hf_token:
    os.system(f"{ENV_PYTHON} -c \\\"from huggingface_hub import login; login('{hf_token}', add_to_git_credential=True)\\\")
if wandb_key:
    os.system(f"{ENV_PYTHON} -c \\\"import wandb; wandb.login(key='{wandb_key}')\\\"")
"""
    if "sec_path = Path(\"/kaggle/working/secrets.env\")" not in cell11_text:
        target_str = '# 🚀 Environment Exports & Launch Training\n# =============================================================================='
        cell11_text = cell11_text.replace(target_str, target_str + "\n" + secrets_injection)

    nb["cells"][11]["source"] = [line + "\n" for line in cell11_text.strip().split("\n")]

    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully updated: {p}")

update_notebook("notebooks/caries-zenodo-dinov3b.ipynb")
update_notebook("C:/Users/AHMED BASSUNI/Downloads/caries-zenodo-dinov3b.ipynb")

# MOHESR-HPC Quickstart Guide: Running `dino_caries`

This guide explains how to set up your environment, authenticate with your keys, download your Google Drive dataset directly, and train the **DINOv3-Base Caries Detector (`dino_caries`)** on the Egyptian **MOHESR-HPC** cluster (`hpclogin.mohesr.gov.eg`).

---

## 1. Cluster Specifications & Quotas

- **Host:** `hpclogin.mohesr.gov.eg` (manage2 node)
- **User:** `alexgp008`
- **GPU Accelerator:** NVIDIA A100-SXM4 (MIG `a100_1g.20gb` slice with **20 GB VRAM**).
- **Cluster Limits:** Max **5 CPU cores** (`--cpus-per-task=5`), max **32 GB RAM** (`--mem=32G`) per job.
- **Monthly Quota:** **200 GPU-hours** and **1000 CPU-hours**.
- **Home Storage Quota:** **30 GB total** (`/home/alexgp008`), ~**22.79 GB free**.

---

## 2. Step 1: Secure Credentials Configuration

On the HPC cluster, create a private credentials file at `~/.secrets.env`. This file is protected with `chmod 600` so other cluster users cannot view your keys:

```bash
cat << 'EOF' > ~/.secrets.env
# GitHub Personal Access Token
export GITHUB_KEY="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"
export Github_key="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"

# Hugging Face Hub Token
export HF_TOKEN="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"
export Hugging_face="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"

# Weights & Biases API Key
export WANDB_API_KEY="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"
EOF

chmod 600 ~/.secrets.env
source ~/.secrets.env
```

To automatically load these keys in future SSH sessions, append to `~/.bashrc`:
```bash
echo '[ -f "$HOME/.secrets.env" ] && source "$HOME/.secrets.env"' >> ~/.bashrc
```

---

## 3. Step 2: Clone DinoDental Repository

Using your authenticated `GITHUB_KEY`, clone the repository directly to your home directory:

```bash
source ~/.secrets.env
cd ~
git clone https://${GITHUB_KEY}@github.com/ahmedbassuni61/DinoDental.git
cd ~/DinoDental
```

---

## 4. Step 3: Install Conda Environment & DINOv3 Backbone

Run the automated HPC setup script. It wipes any broken environment, sets up **Python 3.11**, installs **PyTorch 2.1.2 (cu121)** with pre-compiled **MMCV 2.1.0** and **MMDetection 3.3.0**, configures **DINOv3**, and purges pip/conda caches to preserve your 30 GB quota:

```bash
cd ~/DinoDental
bash scripts/hpc/setup_hpc_env.sh
```

*(This also logs you into Hugging Face and Weights & Biases automatically using your keys).*

---

## 5. Step 4: Download & Sanitize Dataset (Google Drive)

Your dataset link: `https://drive.google.com/file/d/1xjeyZ-0mGcGnCuEsD3-4t-pGml0E6B7_/view?usp=drive_link`  
**File ID:** `1xjeyZ-0mGcGnCuEsD3-4t-pGml0E6B7_`

Run the automated dataset script to download it directly onto the HPC using `gdown`, extract it to `~/data/caries`, delete the temporary zip file (saving ~1.74 GB of quota), and run annotation sanitization:

```bash
cd ~/DinoDental
bash scripts/hpc/download_dataset.sh
```

What this does:
1. Downloads the zip directly into `~/data/caries.zip` using `gdown`.
2. Extracts files into `~/data/caries/`.
3. Deletes `caries.zip` immediately to save disk quota.
4. Runs `tools/sanitize_zenodo_annotations.py` to fix the `"ignore": "0"` string bug and produce unified single-class COCO JSONs in `~/data/caries_coco/`.

---

## 6. Step 5: Submit Slurm Training Job

Submit the job to Slurm:
```bash
cd ~/DinoDental
sbatch scripts/hpc/train_dino_caries.slurm
```

### Slurm Configuration (`scripts/hpc/train_dino_caries.slurm`):
```bash
#!/bin/bash
#SBATCH --job-name=dino_caries             # Job name
#SBATCH --gres=gpu:1                       # Request 1 A100 MIG 20GB slice
#SBATCH --cpus-per-task=5                  # Max allowed CPU cores per task
#SBATCH --mem=32G                          # Max allowed memory per task
#SBATCH --time=06:00:00                    # Walltime limit (HH:MM:SS)
#SBATCH --output=logs/caries_train_%j.out  # Standard output
#SBATCH --error=logs/caries_train_%j.err   # Standard error

set -e
mkdir -p logs work_dirs

source ~/.bashrc
conda activate "$HOME/envs/dinodental"
cd "$HOME/DinoDental"

# Load private API keys
[ -f "$HOME/.secrets.env" ] && source "$HOME/.secrets.env"
export HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"

# Telemetry via PyTorch (avoids blocked external CLI commands)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"

# HPC Environment Paths
export DINOV3_PATH="$HOME/dinov3"
export PRETRAINED_CKPT="$HOME/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
export DATASET_ROOT="$HOME/data/caries/Benchmarking Dataset"
export CLEAN_COCO="$HOME/data/caries_coco"
export PYTHONPATH="$HOME/DinoDental/detection:$HOME/DinoDental:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [ ! -d "$DATASET_ROOT" ] && [ -d "$HOME/data/caries" ]; then
    export DATASET_ROOT="$HOME/data/caries"
fi

python detection/tools/train.py \
    detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py \
    --work-dir work_dirs/dinov3b_caries_zenodo \
    --launcher none
```

---

## 7. Step 6: Monitor & Inspect

- **View running jobs:**
  ```bash
  squeue -u $USER
  ```
- **Stream output logs in real-time:**
  ```bash
  tail -f ~/DinoDental/logs/caries_train_*.out
  ```
- **Check remaining GPU & CPU hours:**
  ```bash
  myquota
  ```
- **Cancel a job (if needed):**
  ```bash
  scancel <job_id>
  ```

---

## 8. Step 7: Evaluate on Test Set & Sync to Hugging Face

After training completes, submit the evaluation job to compute mAP metrics, log to W&B, and sync `best.pt` to your Hugging Face repo (`ahmedbassuni61/DinoDental`):

```bash
cd ~/DinoDental
sbatch scripts/hpc/eval_dino_caries.slurm
```
*(Or run directly in terminal)*:
```bash
conda activate ~/envs/dinodental
cd ~/DinoDental
python tools/evaluate_zenodo_caries.py \
    --config detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py \
    --work-dir work_dirs/dinov3b_caries_zenodo \
    --sync-hf \
    --log-wandb
```

---

## 9. Storage Quota Safety Checklist

Your home directory quota is **30 GB** (currently **22.79 GB free**):
- **Conda Environment:** ~4.2 GB (`~/envs/dinodental`)
- **Dataset (Extracted):** ~1.74 GB (`~/data/caries`)
- **Sanitized COCO JSONs:** ~50 MB (`~/data/caries_coco`)
- **DINOv3 Code + Weights:** ~400 MB (`~/dinov3`, `~/ckpts`)
- **Checkpoints:** ~600 MB (`work_dirs/`)
- **Total Used:** ~**7.0 GB** *(leaves >15 GB safety margin)*

> [!TIP]
> Always keep your disk clean by running:
> ```bash
> conda clean -a -y && pip cache purge
> ```

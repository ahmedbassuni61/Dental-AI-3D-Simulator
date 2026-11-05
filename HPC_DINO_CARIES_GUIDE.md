# MOHESR-HPC Quickstart Guide: Running DINOv3 & DINOv2 Caries Training

This guide explains how to set up your environment, authenticate with your keys, download datasets and weights, and train both the **DINOv3-Base Caries Detector** and the **DINOv2-Base Caries Detector** on the Egyptian **MOHESR-HPC** cluster (`hpclogin.mohesr.gov.eg`). Both backbones coexist cleanly, log to the same **Weights & Biases** project (`DinoDental`), and sync to distinct subfolders in your **Hugging Face** repository (`ahmedbassuni61/DinoDental`).

---

## 1. Cluster Specifications & Quotas

- **Host:** `hpclogin.mohesr.gov.eg` (manage2 node)
- **User:** `alexgp008`
- **GPU Accelerator:** NVIDIA A100-SXM4 (MIG `a100_1g.20gb` slice with **20 GB VRAM**).
- **Cluster Limits:** Max **5 CPU cores** (`--cpus-per-task=5`), max **24–32 GB RAM** per job.
- **Monthly Quota:** **200 GPU-hours** and **1000 CPU-hours**.
- **Home Storage Quota:** **30 GB total** (`/home/alexgp008`).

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

## 3. Step 2: Clone or Pull DinoDental Repository

```bash
cd ~/DinoDental
git pull origin main
```

*(If cloning fresh)*:
```bash
source ~/.secrets.env
cd ~
git clone https://${GITHUB_KEY}@github.com/ahmedbassuni61/DinoDental.git
cd ~/DinoDental
```

---

## 4. Step 3: Setup Foundation Backbones

### Option A: Complete Environment Setup (If first time)
```bash
cd ~/DinoDental
bash scripts/hpc/setup_hpc_env.sh
```

### Option B: Quick DINOv2 Weights Download (If environment is already installed)
```bash
cd ~/DinoDental
bash scripts/hpc/download_dinov2.sh
```
*(This clones `facebookresearch/dinov2` to `~/dinov2` and downloads `dinov2_vitb14_pretrain.pth` to `~/ckpts`)*.

---

## 5. Step 4: Download & Sanitize Dataset (One-time)

If you have not already downloaded the Zenodo dataset:
```bash
cd ~/DinoDental
bash scripts/hpc/download_dataset.sh
```

---

## 6. Step 5: Submit Slurm Training Jobs

### 🦖 Training with DINOv2 Backbone (New!)
Submit the DINOv2-Base Faster R-CNN training job to Slurm:
```bash
cd ~/DinoDental
sbatch scripts/hpc/train_dinov2_caries.slurm
```
- **Job Name:** `dinov2_caries`
- **Backbone:** Meta DINOv2 ViT-Base 14 (`dinov2_vitb14`) + LoRA
- **Config:** `detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov2b_fasterrcnn.py`
- **Output Log:** `logs/caries_dinov2_train_<job_id>.out`
- **Error Log:** `logs/caries_dinov2_train_<job_id>.err`
- **Work Directory:** `work_dirs/dinov2b_caries_zenodo`
- **Hugging Face Hub:** `https://huggingface.co/ahmedbassuni61/DinoDental/tree/main/dinov2b_caries`
- **W&B Group:** `zenodo_caries` (Run prefix: `dinov2b_caries_...`)

### 🦖 Training with DINOv3 Backbone (Original)
Submit the DINOv3-Base Faster R-CNN training job to Slurm:
```bash
cd ~/DinoDental
sbatch scripts/hpc/train_dino_caries.slurm
```
- **Job Name:** `dino_caries`
- **Backbone:** Meta DINOv3 ViT-Base 16 (`dinov3_vitb16`) + LoRA
- **Config:** `detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py`
- **Output Log:** `logs/caries_train_<job_id>.out`
- **Error Log:** `logs/caries_train_<job_id>.err`
- **Work Directory:** `work_dirs/dinov3b_caries_zenodo`
- **Hugging Face Hub:** `https://huggingface.co/ahmedbassuni61/DinoDental/tree/main/dinov3b_caries`
- **W&B Group:** `zenodo_caries` (Run prefix: `dinov3b_caries_...`)

---

## 7. Step 6: Monitor Training

- **View running jobs:**
  ```bash
  squeue -u $USER
  ```
- **Stream DINOv2 logs in real-time:**
  ```bash
  tail -f ~/DinoDental/logs/caries_dinov2_train_*.out
  ```
- **Stream DINOv3 logs in real-time:**
  ```bash
  tail -f ~/DinoDental/logs/caries_train_*.out
  ```
- **Check cluster quota:**
  ```bash
  myquota
  ```
- **Cancel a job (if needed):**
  ```bash
  scancel <job_id>
  ```

---

## 8. Step 7: Benchmark Evaluation on Test Set

### Evaluate DINOv2:
```bash
cd ~/DinoDental
sbatch scripts/hpc/eval_dinov2_caries.slurm
```

### Evaluate DINOv3:
```bash
cd ~/DinoDental
sbatch scripts/hpc/eval_dino_caries.slurm
```

---

## 9. Storage Quota Safety Checklist

Your home directory quota is **30 GB**:
- **Conda Environment:** ~4.2 GB (`~/envs/dinodental`)
- **Dataset (Extracted):** ~1.74 GB (`~/data/caries`)
- **Sanitized COCO JSONs:** ~50 MB (`~/data/caries_coco`)
- **DINOv3 Code + Weights:** ~400 MB (`~/dinov3`, `~/ckpts`)
- **DINOv2 Code + Weights:** ~350 MB (`~/dinov2`, `~/ckpts`)
- **Checkpoints:** ~600 MB (`work_dirs/`)
- **Total Used:** ~**7.4 GB** *(leaves >14 GB safety margin)*

> [!TIP]
> Keep your disk clean by running:
> ```bash
> conda clean -a -y && pip cache purge
> ```

#!/bin/bash
#SBATCH --job-name=sam2_iop_ft
#SBATCH --partition=main
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/sam2_iop_ft_%j.out
#SBATCH --error=logs/sam2_iop_ft_%j.err

set -euo pipefail
mkdir -p logs runs/sam2_iop_t

if [ -f "/nfs/slurm/conda/etc/profile.d/conda.sh" ]; then
    source "/nfs/slurm/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    eval "$(conda shell.bash hook 2>/dev/null)" || true
fi

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

cd "$HOME/DinoDental"

# Parse optional KEY=VAL positional arguments so sbatch never needs --export
for kv in "$@"; do
    case "$kv" in
        CACHE_DIR=*) CACHE_DIR="${kv#*=}" ;;
        OUT_DIR=*) OUT_DIR="${kv#*=}" ;;
        BASE_WEIGHTS=*) BASE_WEIGHTS="${kv#*=}" ;;
        EPOCHS=*) EPOCHS="${kv#*=}" ;;
        PATIENCE=*) PATIENCE="${kv#*=}" ;;
        BATCH_SIZE=*) BATCH_SIZE="${kv#*=}" ;;
        GRAD_ACCUM=*) GRAD_ACCUM="${kv#*=}" ;;
        LR=*) LR="${kv#*=}" ;;
        ENCODER_MODE=*) ENCODER_MODE="${kv#*=}" ;;
        LORA_R=*) LORA_R="${kv#*=}" ;;
        LORA_ALPHA=*) LORA_ALPHA="${kv#*=}" ;;
        MAX_PATIENTS=*) MAX_PATIENTS="${kv#*=}" ;;
        MAX_TRAIN_SAMPLES=*) MAX_TRAIN_SAMPLES="${kv#*=}" ;;
        MAX_VAL_SAMPLES=*) MAX_VAL_SAMPLES="${kv#*=}" ;;
        WANDB_MODE=*) WANDB_MODE="${kv#*=}" ;;
        WANDB_PROJECT=*) WANDB_PROJECT="${kv#*=}" ;;
        WANDB_GROUP=*) WANDB_GROUP="${kv#*=}" ;;
        WANDB_NAME=*) WANDB_NAME="${kv#*=}" ;;
        REBUILD_CACHE=*) REBUILD_CACHE="${kv#*=}" ;;
    esac
done

CACHE_DIR="${CACHE_DIR:-/scratch/alexgp008/sam2_cache_1024}"
OUT_DIR="${OUT_DIR:-$HOME/DinoDental/runs/sam2_iop_t}"
BASE_WEIGHTS="${BASE_WEIGHTS:-$HOME/DinoDental/sam2.1_t.pt}"
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LR="${LR:-1e-4}"
ENCODER_MODE="${ENCODER_MODE:-lora}"
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16.0}"
MAX_PATIENTS="${MAX_PATIENTS:-}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-DinoDental}"
WANDB_GROUP="${WANDB_GROUP:-sam2_1_t_iop}"
WANDB_NAME="${WANDB_NAME:-sam2_1_t_iop_all5_lora_r8_ep30_es5}"
REBUILD_CACHE="${REBUILD_CACHE:-0}"

echo "================================================================================"
echo " SAM 2.1 Tiny Fine-Tuning on IOP-Compass | Node: $(hostname) | Job: ${SLURM_JOB_ID:-local}"
echo " Cache: $CACHE_DIR | Out: $OUT_DIR | Epochs: $EPOCHS | Patience: $PATIENCE | W&B: $WANDB_MODE ($WANDB_PROJECT/$WANDB_NAME)"
echo "================================================================================"

if [ "$REBUILD_CACHE" = "1" ] || [ ! -f "$CACHE_DIR/train_index.json" ] || [ ! -f "$CACHE_DIR/val_index.json" ]; then
    CACHE_CMD=(
        python tools/build_sam2_cache.py
        --raw-dir /scratch/alexgp008/IOP-Compass
        --yolo-views-dir /scratch/alexgp008/yolo_views
        --out-dir "$CACHE_DIR"
        --splits train val
        --train-views front upper lower left right
        --val-views upper lower front
        --imgsz 1024
        --workers 4
    )
    if [ -n "$MAX_PATIENTS" ]; then
        CACHE_CMD+=(--max-patients "$MAX_PATIENTS")
    fi
    if [ "$REBUILD_CACHE" = "1" ]; then
        CACHE_CMD+=(--overwrite)
    fi
    "${CACHE_CMD[@]}"
fi

TRAIN_CMD=(
    python tools/train_sam2_iop.py
    --cache-dir "$CACHE_DIR"
    --base-weights "$BASE_WEIGHTS"
    --out-dir "$OUT_DIR"
    --train-views front upper lower left right
    --val-views upper lower front
    --epochs "$EPOCHS"
    --patience "$PATIENCE"
    --warmup-epochs 1.0
    --batch-size "$BATCH_SIZE"
    --grad-accum "$GRAD_ACCUM"
    --lr "$LR"
    --encoder-mode "$ENCODER_MODE"
    --encoder-lr-scale 0.5
    --lora-r "$LORA_R"
    --lora-alpha "$LORA_ALPHA"
    --lora-dropout 0.05
    --imgsz 1024
    --mask-out-size 512
    --max-instances 16
    --box-jitter 0.10
    --hflip-prob 0.5
    --amp bf16
    --num-workers 4
    --device cuda
    --wandb
    --wandb-project "$WANDB_PROJECT"
    --wandb-group "$WANDB_GROUP"
    --wandb-name "$WANDB_NAME"
    --wandb-mode "$WANDB_MODE"
)

if [ -n "$MAX_TRAIN_SAMPLES" ]; then
    TRAIN_CMD+=(--max-train-samples "$MAX_TRAIN_SAMPLES")
fi
if [ -n "$MAX_VAL_SAMPLES" ]; then
    TRAIN_CMD+=(--max-val-samples "$MAX_VAL_SAMPLES")
fi

"${TRAIN_CMD[@]}"

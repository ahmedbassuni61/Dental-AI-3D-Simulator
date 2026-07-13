#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/tangkun/project/mmsegmentation"
PYTHON="/data/tangkun/anaconda3/envs/dinov3/bin/python"
CKPT="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-mmseg-dinov3}"

cd "$ROOT"

run_one() {
  local name="$1"
  local config="$2"
  local rank="$3"
  local work_dir="$4"

  mkdir -p "$work_dir"
  echo "[$(date '+%F %T')] START ${name} r=${rank}"
  "$PYTHON" tools/train.py "$config" \
    --cfg-options \
    model.backbone.pretrained="$CKPT" \
    model.backbone.init_cfg.checkpoint="$CKPT" \
    model.backbone.lora.r="$rank" \
    work_dir="$work_dir" \
    2>&1 | tee -a "$work_dir/train_stdout.log"
  echo "[$(date '+%F %T')] DONE ${name} r=${rank}"
}

run_one "Impacted" \
  "projects/dinov3/Impacted/dinov3_vitbImpacted_lora.py" \
  4 \
  "$ROOT/work_dirs/lora_official_vitb/Impacted_r4"

run_one "Impacted" \
  "projects/dinov3/Impacted/dinov3_vitbImpacted_lora.py" \
  16 \
  "$ROOT/work_dirs/lora_official_vitb/Impacted_r16"

run_one "Periodontitis" \
  "projects/dinov3/Periodontitis/dinov3_vitbPeriodontitis_lora.py" \
  4 \
  "$ROOT/work_dirs/lora_official_vitb/Periodontitis_r4"

run_one "Periodontitis" \
  "projects/dinov3/Periodontitis/dinov3_vitbPeriodontitis_lora.py" \
  16 \
  "$ROOT/work_dirs/lora_official_vitb/Periodontitis_r16"

run_one "DC1000" \
  "projects/dinov3/dc1000/dinov3_vitbCaries_lora.py" \
  4 \
  "$ROOT/work_dirs/lora_official_vitb/DC1000_r4"

run_one "DC1000" \
  "projects/dinov3/dc1000/dinov3_vitbCaries_lora.py" \
  16 \
  "$ROOT/work_dirs/lora_official_vitb/DC1000_r16"

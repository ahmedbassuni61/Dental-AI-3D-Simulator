#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/tangkun/project/mmsegmentation"
PYTHON="/data/tangkun/anaconda3/envs/dinov3/bin/python"
CKPT="/data/tangkun/project/DEIMv2/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-mmseg-dinov3}"

cd "$ROOT"

launch_one() {
  local gpu="$1"
  local name="$2"
  local config="$3"
  local rank="$4"
  local work_dir="$5"

  mkdir -p "$work_dir"
  {
    echo "[$(date '+%F %T')] START ${name} r=${rank} gpu=${gpu}"
    echo "config=${config}"
    echo "work_dir=${work_dir}"
    echo "checkpoint=${CKPT}"
  } > "$work_dir/launcher.log"

  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/train.py "$config" \
    --cfg-options \
    model.backbone.pretrained="$CKPT" \
    model.backbone.init_cfg.checkpoint="$CKPT" \
    model.backbone.lora.r="$rank" \
    work_dir="$work_dir" \
    > "$work_dir/train_stdout.log" 2>&1 &

  echo "$!" > "$work_dir/pid"
  echo "Launched ${name} r=${rank} on GPU ${gpu}, pid=$(cat "$work_dir/pid")"
}

launch_one 1 "Periodontitis" \
  "projects/dinov3/Periodontitis/dinov3_vitbPeriodontitis_lora.py" \
  4 \
  "$ROOT/work_dirs/lora_official_vitb/Periodontitis_r4"

launch_one 2 "Periodontitis" \
  "projects/dinov3/Periodontitis/dinov3_vitbPeriodontitis_lora.py" \
  16 \
  "$ROOT/work_dirs/lora_official_vitb/Periodontitis_r16"

launch_one 3 "DC1000" \
  "projects/dinov3/dc1000/dinov3_vitbCaries_lora.py" \
  4 \
  "$ROOT/work_dirs/lora_official_vitb/DC1000_r4"

launch_one 5 "DC1000" \
  "projects/dinov3/dc1000/dinov3_vitbCaries_lora.py" \
  16 \
  "$ROOT/work_dirs/lora_official_vitb/DC1000_r16"

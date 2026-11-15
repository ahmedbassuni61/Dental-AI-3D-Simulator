#!/bin/bash
#SBATCH --job-name=eval_1024_pp
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/eval_1024_pp_%j.out
#SBATCH --error=logs/eval_1024_pp_%j.err

set -e
mkdir -p logs runs/train_scratch runs/mobilesam_eval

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

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   NATIVE 1024 + POST-PROCESSING FULL 3-VIEW EVALUATION ON 100 TEST PATIENTS"
echo "   Node: $(hostname) | Job: ${SLURM_JOB_ID}"
echo "================================================================================="

echo ">>> [1/3] Updating YOLO26m Hold-out Test Metrics at Native 1024 (lower & front)..."
python -c "
import json
from pathlib import Path
from ultralytics import YOLO

for view, nc in [('lower', 16), ('front', 32), ('upper', 16)]:
    w = Path(f'runs/train_scratch/{view}/best.pt')
    d = Path(f'/scratch/alexgp008/yolo_views/{view}/data.yaml')
    if not w.exists() or not d.exists():
        print(f'[!] Missing checkpoint/data for {view}: {w}, {d}')
        continue
    print(f'\n--- YOLO-Only Hold-out Test Eval [{view.upper()}] at imgsz=1024 ---')
    m = YOLO(str(w)).val(data=str(d), split='test', imgsz=1024, batch=8, device=0, half=True, plots=False, verbose=True)
    rd = m.results_dict
    mp = float(rd.get('metrics/precision(B)', 0.0))
    mr = float(rd.get('metrics/recall(B)', 0.0))
    map50 = float(rd.get('metrics/mAP50(B)', 0.0))
    map50_95 = float(rd.get('metrics/mAP50-95(B)', 0.0))
    fitness = float(rd.get('fitness', 0.1 * map50 + 0.9 * map50_95))
    out = {
        'Model': 'YOLO26m', 'View': view.upper(), 'Classes': nc, 'Imgsz': 1024,
        'Precision': mp, 'Recall': mr, 'mAP50': map50, 'mAP50_95': map50_95, 'Fitness': fitness,
        'WisdomBoost': True, 'WisdomWeight': 2.5, 'FocalGamma': 1.5,
    }
    jf = Path(f'runs/train_scratch/{view}/yolo_test_metrics.json')
    jf.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'[+] Saved 1024 YOLO test metrics to {jf}: P={mp:.4f}, R={mr:.4f}, mAP50={map50:.4f}, mAP50-95={map50_95:.4f}')
"

echo ""
echo ">>> [2/3] Evaluating MobileSAM DSC at Native 1024: RAW vs. POST-PROCESSING vs. PAPER..."
python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --views lower front upper \
    --weights-dir runs/train_scratch \
    --imgsz 1024 \
    --compare-postproc \
    --device 0

echo ""
echo ">>> [3/3] Generating Consolidated Comparison Report..."
python tools/benchmarks/generate_final_comparison.py

echo "[+] Native 1024 + Post-Processing Evaluation Complete!"
